"""MADDPG training script."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

import yaml
import argparse
import numpy as np
import torch
from typing import Dict, Any

from martsim.env.top_env import make_env
from agents.maddpg.learner import MADDPGLearner
from agents.maddpg.buffer import ReplayBuffer
from utils.obs_encode import encode_obs_dict
from loggingx.csvlog import CsvLogger
from loggingx.wb import init_wandb


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train MADDPG on TOP environment')
    parser.add_argument('--config', type=str, required=True, help='Config YAML file')
    return parser.parse_args()


def train_maddpg(config_path: str) -> None:
    """Main training loop for MADDPG."""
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
    
    # Encode observations
    dummy_obs = env.reset(seed=0)
    dummy_obs_vecs = encode_obs_dict(dummy_obs, env.agents, top_k=config.get('top_k', 6))
    
    obs_dims = {aid: obs.shape[0] for aid, obs in dummy_obs_vecs.items()}
    action_dim = env.N_out(env.agents[0])
    state_dim = sum(obs_dims.values())
    
    # Create learner
    learner = MADDPGLearner(
        agent_ids=env.agents,
        obs_dims=obs_dims,
        action_dim=action_dim,
        hidden_dim=config.get('hidden_dim', 128),
        lr_actor=config.get('lr_actor', 1e-3),
        lr_critic=config.get('lr_critic', 1e-3),
        gamma=config.get('gamma', 0.99),
        tau=config.get('tau', 0.01),
        device=config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'),
        use_gumbel_softmax=config.get('use_gumbel_softmax', True),
        gumbel_temperature=config.get('gumbel_temperature', 1.0)
    )
    
    # Create buffer
    buffer = ReplayBuffer(
        capacity=config.get('buffer_size', 10000),
        obs_shapes={aid: (dim,) for aid, dim in obs_dims.items()},
        action_dim=action_dim,
        state_dim=state_dim
    )
    
    # Setup logging
    out_dir = Path(config.get('out_dir', 'outputs/maddpg'))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'checkpoints').mkdir(exist_ok=True)
    (out_dir / 'csv').mkdir(exist_ok=True)
    
    csv_logger = CsvLogger(out_dir / 'csv', 'train_metrics.csv')
    wb = None
    if config.get('use_wandb', False):
        wb = init_wandb(config.get('wb_project', 'marl-top'),
                       config.get('wb_run_name', 'maddpg-train'),
                       config, str(out_dir))
    
    # Training parameters
    train_steps = config.get('train_steps', 50000)
    batch_size = config.get('batch_size', 32)
    update_every = config.get('update_every', 4)
    eval_every = config.get('eval_every', 1000)
    checkpoint_every = config.get('checkpoint_every', 5000)
    
    # Noise parameters
    noise_scale = config.get('noise_scale', 1.0)
    noise_decay = config.get('noise_decay', 20000)
    noise_end = config.get('noise_end', 0.1)
    
    # Training loop
    obs = env.reset(seed=seed)
    episode = 0
    episode_returns = {aid: 0.0 for aid in env.agents}
    step_count = 0
    
    print(f"Starting MADDPG training for {train_steps} steps")
    
    while step_count < train_steps:
        current_noise_scale = max(noise_end, noise_scale * (1 - step_count / noise_decay))
        
        # Encode observations
        obs_vecs = encode_obs_dict(obs, env.agents, top_k=config.get('top_k', 6))
        global_state = np.concatenate([obs_vecs[aid] for aid in env.agents])
        
        # Select actions
        actions = learner.act(obs_vecs, add_noise=(current_noise_scale > noise_end))
        
        # Step environment
        next_obs, rewards, terminated, truncated, infos = env.step(actions)
        next_obs_vecs = encode_obs_dict(next_obs, env.agents, top_k=config.get('top_k', 6))
        next_global_state = np.concatenate([next_obs_vecs[aid] for aid in env.agents])
        
        # Store in buffer
        buffer.store(obs_vecs, actions, rewards, next_obs_vecs,
                    {aid: terminated[aid] or truncated[aid] for aid in env.agents},
                    global_state, next_global_state)
        
        for aid in env.agents:
            episode_returns[aid] += rewards[aid]
        
        step_count += 1
        
        # Train
        if buffer.size >= batch_size and step_count % update_every == 0:
            batch = buffer.sample(batch_size)
            all_losses = {}
            for aid in env.agents:
                losses = learner.update(batch, aid)
                all_losses.update(losses)
            
            if wb:
                wb.log(all_losses, step=step_count)
        
        # Evaluate
        if step_count % eval_every == 0:
            eval_obs = env.reset(seed=seed + 1000 + episode)
            eval_returns = {aid: 0.0 for aid in env.agents}
            for _ in range(env_config.get('horizon_min', 60)):
                eval_obs_vecs = encode_obs_dict(eval_obs, env.agents, top_k=config.get('top_k', 6))
                eval_actions = learner.act(eval_obs_vecs, add_noise=False)
                eval_obs, eval_rewards, eval_term, eval_trunc, _ = env.step(eval_actions)
                for aid in env.agents:
                    eval_returns[aid] += eval_rewards[aid]
                if all(eval_term.values()) or all(eval_trunc.values()):
                    break
            
            eval_metric = {
                'step': step_count,
                'episode': episode,
                'eval_return_sum': sum(eval_returns.values()),
                'noise_scale': current_noise_scale
            }
            eval_metric.update(all_losses)
            
            csv_logger.log_row(eval_metric)
            if wb:
                wb.log(eval_metric, step=step_count)
            
            print(f"Step {step_count}: Eval return = {eval_metric['eval_return_sum']:.2f}")
        
        # Checkpoint
        if step_count % checkpoint_every == 0:
            learner.save(str(out_dir / 'checkpoints' / f'step_{step_count}'))
        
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
    
    learner.save(str(out_dir / 'checkpoints' / 'final'))
    csv_logger.close()
    if wb:
        wb.finish()
    
    print(f"Training completed. Checkpoints saved to {out_dir / 'checkpoints'}")


if __name__ == '__main__':
    args = parse_args()
    train_maddpg(args.config)

