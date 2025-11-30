# Architecture

This document describes the high-level architecture of the MARL TOP Simulator.

## System Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                         TOP Simulator                            │
└─────────────────────────────────────────────────────────────────┘

┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│   Graph      │────▶│  Violations  │────▶│   Environment│
│   Manager    │     │   Manager    │     │   (TOP Env)  │
└──────────────┘     └──────────────┘     └──────────────┘
       │                     │                     │
       │ NetworkX            │ Poisson Process     │ PettingZoo API
       │ Dijkstra            │ Exponential Life    │ reset()/step()
       │                     │                     │
       ▼                     ▼                     ▼
  ┌─────────────────────────────────────────────────┐
  │            State: (positions, violations)        │
  │        Action: choose edge | wait                │
  │  Reward Vector: [tickets, -dist, -conflict, Δf] │
  └─────────────────────────────────────────────────┘
                          │
          ┌───────────────┼───────────────┐
          ▼               ▼               ▼
  ┌─────────────┐ ┌─────────────┐ ┌─────────────┐
  │  Baseline   │ │   RL Agent  │ │   Custom    │
  │  (Greedy)   │ │   (PPO)     │ │   Policy    │
  └─────────────┘ └─────────────┘ └─────────────┘
          │               │               │
          └───────────────┼───────────────┘
                          ▼
                  ┌──────────────┐
                  │   Runner/    │
                  │  Evaluator   │
                  └──────────────┘
                          │
          ┌───────────────┼───────────────┐
          ▼               ▼               ▼
  ┌─────────────┐ ┌─────────────┐ ┌─────────────┐
  │  CSV Logger │ │ W&B Logger  │ │ Checkpoints │
  └─────────────┘ └─────────────┘ └─────────────┘
```

## Component Details

### 1. Graph Manager (`utils/graph.py`)

Manages the spatial topology of the environment:

- **Responsibilities:**
  - Build directed graphs (grids, custom topologies)
  - Compute shortest paths using Dijkstra's algorithm
  - Provide edge costs (distance, travel time)
  - Sample random connected nodes

- **Key Functions:**
  - `build_grid_graph(rows, cols, speed_m_per_min)`: Creates grid with travel times
  - `shortest_path_time(G, src, dst)`: Returns minimum travel time
  - `random_connected_nodes(G, k, rng)`: Samples k nodes from largest component

### 2. Violation Manager (`utils/synthetic.py`)

Generates and manages dynamic violation events:

- **Responsibilities:**
  - Generate violations via Poisson process
  - Track violation lifetimes (exponential distribution)
  - Remove expired violations
  - Aggregate violations into time windows

- **Key Functions:**
  - `poisson_violations(G, horizon, lam, life_mean, rng)`: Generates violations
  - `to_time_windows(violations, window_min)`: Aggregates by time window

- **Violation Model:**
  ```
  Arrival: Poisson(λ = lam_per_min)
  Location: Uniform(nodes in largest component)
  Lifetime: Exponential(μ = life_exp_mean)
  ```

### 3. TOP Environment (`martsim/env/top_env.py`)

PettingZoo-compatible multi-agent environment:

- **State:**
  - Officer positions: `{agent_id: (r, c)}`
  - Active violations: `{node: [Violation, ...]}`
  - Time: current simulation time in minutes

- **Observation (per agent):**
  ```python
  {
      "t": int,                    # Current time
      "node": (int, int),          # Current position
      "window_id": int,            # Current time window
      "local_candidates": [        # Top-K nearest violations
          {"node": (r,c), "eta_min": float, "survival_p": float},
          ...
      ],
      "fairness": [int, ...]       # Ticket counts per agent
  }
  ```

- **Action Space:**
  - `Discrete(N_out + 1)` where:
    - `0..N_out-1`: Move to outgoing neighbor
    - `N_out`: WAIT (stay at current node)

- **Reward Vector:**
  ```python
  R_vec = {
      "tickets": +1 if collected else 0,
      "distance": -distance_traveled_m,
      "conflict": -1 if conflict else 0,
      "fairness": Jain_after - Jain_before
  }
  
  # Scalar reward
  R = ω·R_vec = Σ_i ω_i * R_vec_i
  ```

- **Conflict Resolution:**
  - Multiple agents at same node within `delta_conflict_min`
  - First arrival gets ticket, others pay conflict penalty

### 4. Baselines (`martsim/baselines/`)

Reference policy implementations:

- **Greedy Baseline:**
  - Selects nearest violation by travel time
  - Uses `shortest_path_time()` for distance estimation
  - Tie-breaking: random selection with fixed RNG

- **Future:**
  - Random baseline
  - Heuristic baselines (ACO, genetic algorithms)

### 5. RL Agents (`agents/`)

Reinforcement learning implementations:

- **Independent PPO:**
  - One PPO learner per agent
  - Observation encoding via `utils/obs_encode.py`
  - Flattened observations → MLP policy
  - Separate experience buffers per agent

### 6. Evaluation Runner (`martsim/eval/runner.py`)

Orchestrates evaluation experiments:

- **Responsibilities:**
  - Initialize environment with config
  - Run episodes with policy
  - Collect per-episode metrics
  - Log to CSV and/or W&B

- **Workflow:**
  ```
  for episode in range(num_episodes):
      obs = env.reset(seed=seed+episode)
      for step in range(max_steps):
          actions = policy.act(obs)
          obs, rewards, done, trunc, info = env.step(actions)
          metrics.append({...})
      logger.log_row(episode_metrics)
  ```

### 7. Logging (`loggingx/`)

Extensible logging infrastructure:

- **CSV Logger:**
  - Auto-creates directories
  - Handles missing fields (fills with None)
  - Append-mode for incremental logging

- **W&B Wrapper:**
  - Graceful fallback if wandb not installed
  - `NullLogger` for no-op operations
  - Artifact logging for CSVs and checkpoints

## Episode Lifecycle

### 1. Initialization

```python
env = make_env(config)
obs = env.reset(seed=42)
```

- Graph is built
- Violations are generated via Poisson process
- Officers placed at random connected nodes
- Time set to t=0

### 2. Stepping

```python
for step in range(max_steps):
    actions = policy.select_actions(obs)
    obs, rewards, terminated, truncated, infos = env.step(actions)
```

**Each step:**
1. Process actions (move or wait)
2. Update officer positions
3. Check for ticket collection (with conflict resolution)
4. Compute reward vector per agent
5. Advance time by 1 minute
6. Generate new violations
7. Remove expired violations
8. Update observations

### 3. Termination

Episode ends when:
- `truncated`: Time reaches `horizon_min`
- `terminated`: Custom termination condition (if implemented)

### 4. Logging

```python
logger.log_row({
    "episode": ep,
    "steps": total_steps,
    "return_sum": Σ rewards,
    "return_mean": mean(rewards),
    "reward_tickets": Σ R_vec["tickets"],
    "reward_distance": Σ R_vec["distance"],
    "reward_conflict": Σ R_vec["conflict"],
    "reward_fairness": Σ R_vec["fairness"]
})
```

## Reward Semantics

The multi-objective reward vector captures different performance dimensions:

### Reward Vector Components

1. **Tickets (`R_tickets`)**:
   - `+1` for each violation collected
   - Measures effectiveness

2. **Distance (`R_distance`)**:
   - `-distance_traveled_m` per step
   - Encourages efficiency

3. **Conflict (`R_conflict`)**:
   - `-1` when multiple agents arrive simultaneously
   - Penalizes poor coordination

4. **Fairness (`R_fairness`)**:
   - `Jain_after - Jain_before`
   - Encourages equitable ticket distribution
   - Jain Index: `J = (Σx_i)² / (n·Σx_i²)` where x_i = tickets for agent i

### Scalar Aggregation

```
R_scalar = ω·R_vec = Σ_i ω_i * R_vec_i

where ω = [ω_tickets, ω_distance, ω_conflict, ω_fairness]
```

Default weights:
```yaml
reward_weights:
  tickets: 1.0
  distance: -0.1
  conflict: -0.5
  fairness: -0.2
```

## Observation Encoding

For neural network policies, observations are flattened:

```python
from utils.obs_encode import flatten_obs

# Raw observation (dict)
obs_dict = {
    "t": 15,
    "node": (2, 3),
    "window_id": 3,
    "local_candidates": [...],  # top-K candidates
    "fairness": [10, 12]
}

# Flattened (np.ndarray)
obs_vec = flatten_obs(obs_dict, top_k=6)
# Shape: (5 + 2*top_k,) = (17,)
# [t, node_r, node_c, window_id, fairness_sum, fairness_self,
#  eta_0, ..., eta_5, survival_0, ..., survival_5]
```

## Design Principles

1. **Modularity**: Each component has clear responsibilities
2. **Reproducibility**: Deterministic seeding throughout
3. **Extensibility**: Easy to add new graphs, policies, or metrics
4. **Observability**: Comprehensive logging and metrics
5. **Standards-Compliant**: PettingZoo API, pytest testing, type hints

