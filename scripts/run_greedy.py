#!/usr/bin/env python
"""Run Greedy baseline on TOP environment with optional W&B logging.

Usage:
  python scripts/run_greedy.py --config configs/greedy.yaml
"""

import sys
from pathlib import Path
import argparse
import yaml
import numpy as np
from datetime import datetime

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from martsim.env.top_env import make_env
from baselines.greedy import GreedyPatrolBaseline
from loggingx.csvlog import CsvLogger, write_dictlist


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Run Greedy baseline on TOP')
    parser.add_argument('--config', type=str, default='configs/greedy.yaml', help='Path to config YAML file')
    return parser.parse_args()


def build_env_config(env_cfg: dict, seed: int) -> dict:
    """Map user env config to simulator env config."""
    rows = env_cfg.get('rows', 6)
    cols = env_cfg.get('cols', 6)
    K = env_cfg.get('n_agents', env_cfg.get('K', 2))
    horizon_min = env_cfg.get('horizon_min', 120)
    lam_per_min = env_cfg.get('lam_per_min', 0.08)
    life_exp_mean = env_cfg.get('life_exp_mean', 10.0)
    window_min = env_cfg.get('window_min', 5)

    cfg = {
        'K': K,
        'rows': rows,
        'cols': cols,
        'horizon_min': horizon_min,
        'window_min': window_min,
        'poisson': {
            'lam_per_min': lam_per_min,
            'life_exp_mean': life_exp_mean
        },
        # default reward weights if not already in env
        'reward_weights': {
            'tickets': 1.0,
            'distance': -0.1,
            'conflict': -0.5,
            'fairness': -0.2,
        }
    }
    return cfg


def maybe_init_wandb(logging_cfg: dict, full_cfg: dict, out_dir: Path):
    """Initialize W&B if enabled; return (wb, run_url_or_none)."""
    use_wandb = bool(logging_cfg.get('use_wandb', False))
    if not use_wandb:
        return None, None
    try:
        import wandb
        entity = logging_cfg.get('wb_entity', None)
        project = logging_cfg.get('wb_project', 'marl-top-sim')
        name = logging_cfg.get('wb_run_name', 'greedy-demo')
        # append timestamp for uniqueness
        name = f"{name}-{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        wandb.init(
            entity=entity,
            project=project,
            name=name,
            config=full_cfg,
            dir=str(out_dir / 'wandb')
        )
        url = getattr(wandb.run, 'url', None)
        return wandb, url
    except Exception as e:
        print(f"Warning: W&B not initialized ({e}). Proceeding with CSV only.")
        return None, None


def main() -> None:
    args = parse_args()

    # Load config
    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg.get('seed', 42))
    env_cfg = cfg.get('env', {})
    policy_cfg = cfg.get('policy', {})
    logging_cfg = cfg.get('logging', {})

    out_dir = Path(logging_cfg.get('out_dir', 'outputs/greedy'))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'csv').mkdir(exist_ok=True)

    # Build env config and environment
    sim_env_cfg = build_env_config(env_cfg, seed)
    env = make_env(sim_env_cfg)

    # Create policy
    if policy_cfg.get('name', 'greedy') != 'greedy':
        raise ValueError("Only 'greedy' policy is supported in this script.")
    policy = GreedyPatrolBaseline()

    # Initialize logging
    metrics_logger = CsvLogger(out_dir / 'csv', 'metrics.csv')

    wb, wb_url = maybe_init_wandb(logging_cfg, cfg, out_dir)

    # Episode loop
    horizon_min = int(env_cfg.get('horizon_min', 120))
    rng = np.random.default_rng(seed)

    # Reset environment (ensures clean state)
    obs = env.reset(seed=seed)

    step_rows = []
    
    # Cumulative metrics for better visualization (reset at start of episode)
    cum_reward_total = 0.0
    cum_tickets = 0.0
    cum_travel_cost = 0.0

    for step in range(horizon_min):
        actions = policy.select_actions(obs, env)
        obs, rewards, terminated, truncated, infos = env.step(actions)

        # Aggregate step metrics across agents
        reward_total = float(sum(rewards.values()))
        tickets = 0.0
        travel_cost = 0.0
        fairness_val = None

        for aid in env.agents:
            info = infos.get(aid, {})
            rvec = info.get('R_vec', {}) if isinstance(info, dict) else {}
            tickets += float(rvec.get('tickets', 0.0))
            # distance is negative in our reward vector convention
            travel_cost += float(-rvec.get('distance', 0.0))
            if 'fairness' in rvec:
                fairness_val = float(rvec.get('fairness'))

        # Update cumulative metrics
        cum_reward_total += reward_total
        cum_tickets += tickets
        cum_travel_cost += travel_cost

        row = {
            'step': step,
            'reward_total': reward_total,  # per-step reward
            'solved_tickets': tickets,  # per-step tickets
            'travel_cost': travel_cost,  # per-step travel cost
            'cum_reward_total': cum_reward_total,  # cumulative reward
            'cum_tickets': cum_tickets,  # cumulative tickets
            'cum_travel_cost': cum_travel_cost,  # cumulative travel cost
        }
        if fairness_val is not None:
            row['fairness'] = fairness_val

        metrics_logger.log_row(row)
        step_rows.append(row)
        
        # Print progress every 20 steps
        if (step + 1) % 20 == 0 or step == 0:
            print(f"Step {step}: reward={reward_total:.2f}, tickets={tickets:.0f}, "
                  f"cum_reward={cum_reward_total:.2f}, cum_tickets={cum_tickets:.0f}")

        if wb is not None:
            try:
                wb.log(row, step=step)
            except Exception as e:
                print(f"Warning: W&B log failed at step {step}: {e}")

        if all(terminated.values()) or all(truncated.values()):
            break

    # Close CSV
    metrics_logger.close()

    # Save summary CSV
    summary_path = out_dir / 'csv' / 'summary.csv'
    write_dictlist(summary_path, step_rows)

    # Upload artifact
    if wb is not None:
        try:
            import wandb
            artifact = wandb.Artifact(name='greedy-summary', type='file')
            artifact.add_file(str(summary_path))
            wandb.log_artifact(artifact)
            wandb.finish()
        except Exception as e:
            print(f"Warning: W&B artifact upload failed: {e}")

    # Print final paths
    print(f"Local CSV: {summary_path}")
    if wb_url:
        print(f"WandB URL: {wb_url}")


if __name__ == '__main__':
    main()
