"""QMIX training script.

This module provides the main training loop for QMIX.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

import yaml
import argparse
import numpy as np
import torch
from typing import Dict, Any

from martsim.env.top_env import make_env
from agents.qmix.learner import QMIXLearner
from agents.qmix.buffer import ReplayBuffer
from utils.obs_encode import encode_obs_dict, flatten_obs
from loggingx.csvlog import CsvLogger
from loggingx.wb import init_wandb


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train QMIX on TOP environment')
    parser.add_argument('--config', type=str, required=True, help='Config YAML file')
    return parser.parse_args()


def train_qmix(config_path: str) -> None:
    """Main training loop for QMIX."""
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Set seeds
    seed = config.get('seed', 42)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    
    # Create environment
    env_config = config['env']
    env = make_env(env_config)
    
    # Encode observations to get dimensions
    dummy_obs = env.reset(seed=0)
    dummy_obs_vecs = encode_obs_dict(dummy_obs, env.agents, top_k=config.get('top_k', 6))
    
    obs_dims = {aid: obs.shape[0] for aid, obs in dummy_obs_vecs.items()}
    action_dim = env.N_out(env.agents[0])
    
    # Create global state (concatenate all observations)
    state_dim = sum(obs_dims.values())
    
    # Create learner
    learner = QMIXLearner(
        agent_ids=env.agents,
        obs_dims=obs_dims,
        action_dim=action_dim,
        state_dim=state_dim,
        hidden_dim=config.get('hidden_dim', 128),
        mixing_hidden_dim=config.get('mixing_hidden_dim', 64),
        lr=config.get('lr', 1e-3),
        gamma=config.get('gamma', 0.99),
        tau=config.get('tau', 0.01),
        device=config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
    )
    
    # Create replay buffer
    buffer = ReplayBuffer(
        capacity=config.get('buffer_size', 10000),
        obs_shapes={aid: (dim,) for aid, dim in obs_dims.items()},
        action_dim=action_dim,
        state_dim=state_dim
    )
    
    # Setup logging
    out_dir = Path(config.get('out_dir', 'outputs/qmix'))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'checkpoints').mkdir(exist_ok=True)
    (out_dir / 'csv').mkdir(exist_ok=True)
    
    csv_logger = CsvLogger(out_dir / 'csv', 'train_metrics.csv')
    
    wb = None
    if config.get('use_wandb', False):
        wb = init_wandb(config.get('wb_project', 'marl-top'), 
                       config.get('wb_run_name', 'qmix-train'),
                       config, str(out_dir))
    
    # Training parameters
    train_steps = config.get('train_steps', 50000)
    batch_size = config.get('batch_size', 32)
    update_every = config.get('update_every', 4)
    eval_every = config.get('eval_every', 1000)
    checkpoint_every = config.get('checkpoint_every', 5000)
    
    # Epsilon schedule
    epsilon_start = config.get('epsilon_start', 1.0)
    epsilon_end = config.get('epsilon_end', 0.05)
    epsilon_decay = config.get('epsilon_decay', 20000)
    
    # Training loop
    obs = env.reset(seed=seed)
    episode = 0
    episode_returns = {aid: 0.0 for aid in env.agents}
    step_count = 0
    
    print(f"Starting QMIX training for {train_steps} steps")
    
    while step_count < train_steps:
        # Compute epsilon
        epsilon = max(epsilon_end, epsilon_start - 
                     (epsilon_start - epsilon_end) * step_count / epsilon_decay)
        
        # Encode observations
        obs_vecs = encode_obs_dict(obs, env.agents, top_k=config.get('top_k', 6))
        
        # Get global state
        global_state = np.concatenate([obs_vecs[aid] for aid in env.agents])
        
        # Select actions
        actions = learner.act(obs_vecs, epsilon=epsilon)
        
        # Step environment
        next_obs, rewards, terminated, truncated, infos = env.step(actions)
        
        # Encode next observations
        next_obs_vecs = encode_obs_dict(next_obs, env.agents, top_k=config.get('top_k', 6))
        next_global_state = np.concatenate([next_obs_vecs[aid] for aid in env.agents])
        
        # Store in buffer
        buffer.store(obs_vecs, actions, rewards, next_obs_vecs,
                    {aid: terminated[aid] or truncated[aid] for aid in env.agents},
                    global_state, next_global_state)
        
        # Update metrics
        for aid in env.agents:
            episode_returns[aid] += rewards[aid]
        
        step_count += 1
        
        # Train
        if buffer.size >= batch_size and step_count % update_every == 0:
            batch = buffer.sample(batch_size)
            loss_dict = learner.update(batch)
            
            if wb:
                wb.log(loss_dict, step=step_count)
        
        # Evaluate
        if step_count % eval_every == 0:
            # Simple evaluation: run one episode deterministically
            eval_obs = env.reset(seed=seed + 1000 + episode)
            eval_returns = {aid: 0.0 for aid in env.agents}
            for _ in range(env_config.get('horizon_min', 60)):
                eval_obs_vecs = encode_obs_dict(eval_obs, env.agents, top_k=config.get('top_k', 6))
                eval_actions = learner.act(eval_obs_vecs, epsilon=0.0)  # Deterministic
                eval_obs, eval_rewards, eval_term, eval_trunc, _ = env.step(eval_actions)
                for aid in env.agents:
                    eval_returns[aid] += eval_rewards[aid]
                if all(eval_term.values()) or all(eval_trunc.values()):
                    break
            
            eval_metric = {
                'step': step_count,
                'episode': episode,
                'eval_return_sum': sum(eval_returns.values()),
                'epsilon': epsilon
            }
            eval_metric.update(loss_dict)
            
            csv_logger.log_row(eval_metric)
            if wb:
                wb.log(eval_metric, step=step_count)
            
            print(f"Step {step_count}: Eval return = {eval_metric['eval_return_sum']:.2f}, "
                  f"Loss = {loss_dict.get('qmix_loss', 0):.4f}")
        
        # Checkpoint
        if step_count % checkpoint_every == 0:
            learner.save(str(out_dir / 'checkpoints' / f'step_{step_count}'))
        
        # Episode termination
        obs = next_obs
        if all(terminated.values()) or all(truncated.values()):
            episode_metric = {
                'step': step_count,
                'episode': episode,
                'return_sum': sum(episode_returns.values()),
                'return_mean': np.mean(list(episode_returns.values()))
            }
            csv_logger.log_row(episode_metric)
            
            episode += 1
            episode_returns = {aid: 0.0 for aid in env.agents}
            obs = env.reset(seed=seed + episode)
    
    # Final checkpoint
    learner.save(str(out_dir / 'checkpoints' / 'final'))
    csv_logger.close()
    
    if wb:
        wb.finish()
    
    print(f"Training completed. Checkpoints saved to {out_dir / 'checkpoints'}")


if __name__ == '__main__':
    args = parse_args()
    train_qmix(args.config)

