# Configuration Reference

This document provides a complete reference for configuring the TOP environment.

## Configuration File Structure

Configuration is specified via YAML files (typically `configs/default.yaml`). All parameters have sensible defaults.

## Complete Reference

### Basic Environment Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `K` | int | 2 | Number of officers (agents) |
| `rows` | int | 3 | Number of rows in grid |
| `cols` | int | 3 | Number of columns in grid |
| `speed_m_per_min` | float | 70.0 | Officer travel speed (meters per minute) |
| `horizon_min` | int | 60 | Episode length (minutes) |
| `window_min` | int | 5 | Time window size for violation aggregation |
| `delta_conflict_min` | float | 1.0 | Time threshold for conflict detection (minutes) |

### Reward Weights

The `reward_weights` section specifies the weight vector ω for aggregating the multi-objective reward:

```yaml
reward_weights:
  tickets: 1.0      # Weight for ticket collection
  distance: -0.1    # Weight for distance penalty  
  conflict: -0.5    # Weight for conflict penalty
  fairness: -0.2    # Weight for fairness adjustment
```

**Semantics:**
- `R_scalar = ω_tickets·R_tickets + ω_distance·R_distance + ω_conflict·R_conflict + ω_fairness·R_fairness`
- Positive weights reward the component, negative weights penalize it
- Typical ranges:
  - `tickets`: 0.5 to 2.0 (primary objective)
  - `distance`: -0.01 to -0.5 (efficiency penalty)
  - `conflict`: -0.1 to -1.0 (coordination penalty)
  - `fairness`: -0.5 to 0.5 (equity adjustment)

### Poisson Violation Generation

The `poisson` section configures the dynamic violation generation process:

```yaml
poisson:
  lam_per_min: 0.1    # Arrival rate (violations per minute)
  life_exp_mean: 10.0 # Mean violation lifetime (minutes)
```

**Parameters:**
- `lam_per_min`: Poisson arrival rate λ
  - Higher values → more violations
  - Typical range: 0.05 to 0.5 for small grids
- `life_exp_mean`: Mean of exponential lifetime distribution μ
  - Higher values → violations persist longer
  - Typical range: 5 to 20 minutes

**Expected Violations:**
- Total expected violations in episode: `λ × horizon_min`
- Example: λ=0.1, horizon=60 → ~6 violations expected

### Logging Configuration

```yaml
logging:
  wandb:
    project: "marl-top"      # W&B project name
    entity: null             # W&B entity (username/team)
    tags: ["top", "marl"]    # Tags for organization
  csv:
    output_dir: "results"    # CSV output directory
    filename: "summary.csv"  # CSV filename
```

### Random Seed

```yaml
seed: 42  # Random seed for reproducibility
```

Set to `null` or omit for non-deterministic behavior.

## Configuration Examples

### Small Test Environment

For fast testing and development:

```yaml
K: 2
rows: 3
cols: 3
speed_m_per_min: 70.0
horizon_min: 20
window_min: 5
delta_conflict_min: 1.0

reward_weights:
  tickets: 1.0
  distance: -0.1
  conflict: -0.5
  fairness: -0.2

poisson:
  lam_per_min: 0.15
  life_exp_mean: 8.0

seed: 42
```

### Medium Evaluation Environment

For baseline comparisons:

```yaml
K: 4
rows: 6
cols: 6
speed_m_per_min: 70.0
horizon_min: 60
window_min: 10
delta_conflict_min: 1.0

reward_weights:
  tickets: 1.0
  distance: -0.05
  conflict: -0.3
  fairness: -0.1

poisson:
  lam_per_min: 0.2
  life_exp_mean: 12.0

logging:
  wandb:
    project: "marl-top-eval"
    tags: ["medium", "baseline"]
  csv:
    output_dir: "outputs/medium"
    filename: "metrics.csv"

seed: 123
```

### Large-Scale Environment

For challenging scenarios:

```yaml
K: 8
rows: 10
cols: 10
speed_m_per_min: 80.0
horizon_min: 120
window_min: 15
delta_conflict_min: 1.5

reward_weights:
  tickets: 1.0
  distance: -0.02
  conflict: -0.8
  fairness: -0.3

poisson:
  lam_per_min: 0.3
  life_exp_mean: 15.0

logging:
  wandb:
    project: "marl-top-large"
    entity: "research-team"
  csv:
    output_dir: "outputs/large"

seed: 456
```

## Scaling Guidelines

### Grid Size

| Size | Nodes | Edges | Typical K | Use Case |
|------|-------|-------|-----------|----------|
| 3×3 | 9 | 24 | 2 | Unit tests, debugging |
| 6×6 | 36 | 120 | 2-4 | Development, baselines |
| 10×10 | 100 | 360 | 4-8 | Evaluation, benchmarks |
| 20×20 | 400 | 1560 | 8-16 | Large-scale experiments |

### Arrival Rate

Balance between violation density and episode length:

```
Expected active violations ≈ λ × μ
```

- For 3×3 grid: `λ=0.1, μ=10 → ~1 violation active`
- For 6×6 grid: `λ=0.2, μ=12 → ~2.4 violations active`
- For 10×10 grid: `λ=0.3, μ=15 → ~4.5 violations active`

**Rule of thumb**: `λ × μ ≈ 0.1 × nodes` for moderate difficulty

### Officer Count

| K | Grid Size | Coverage | Coordination Difficulty |
|---|-----------|----------|-------------------------|
| 2 | 3×3 | High | Low |
| 4 | 6×6 | Medium | Medium |
| 8 | 10×10 | Medium | High |
| 16 | 20×20 | Low | Very High |

## Common Gotchas

### 1. Horizon vs Window Size

- `horizon_min` must be divisible by `window_min` for clean aggregation
- If not divisible, last window may be incomplete

### 2. Arrival Rate Too High

- If `λ × horizon_min >> nodes`, violations will overflow
- Symptoms: Many expired violations, poor ticket collection rates
- Fix: Reduce `lam_per_min` or increase `life_exp_mean`

### 3. Conflict Threshold

- `delta_conflict_min` should be ≤ minimum travel time between nodes
- If too large, conflicts may not register properly
- Typical value: 1.0 minutes for most grid sizes

### 4. Reward Weight Balance

- Ensure `|ω_tickets| >> |ω_distance|` to prioritize ticket collection
- If distance weight too negative, agents may prefer waiting over moving
- Test with: `tickets / |distance| ≥ 10` as starting point

### 5. Agent IDs

- Agents are automatically named `officer_0`, `officer_1`, ..., `officer_{K-1}`
- Custom naming not currently supported

### 6. Fairness Calculation

- Jain index is only meaningful when K ≥ 2
- With K=1, fairness component should have weight 0
- Jain index: `J = (Σx_i)² / (K·Σx_i²)` where x_i = tickets for agent i

## Loading Configuration

### From YAML File

```python
import yaml

with open('configs/default.yaml', 'r') as f:
    config = yaml.safe_load(f)

from martsim.env.top_env import make_env
env = make_env(config)
```

### Programmatic Configuration

```python
config = {
    "K": 2,
    "rows": 3,
    "cols": 3,
    "horizon_min": 30,
    "window_min": 5,
    "delta_conflict_min": 1.0,
    "reward_weights": {
        "tickets": 1.0,
        "distance": -0.1,
        "conflict": -0.5,
        "fairness": -0.2
    },
    "poisson": {
        "lam_per_min": 0.1,
        "life_exp_mean": 10.0
    }
}

env = make_env(config)
```

### Override Specific Parameters

```python
import yaml

# Load base config
with open('configs/default.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Override specific fields
config['K'] = 4
config['horizon_min'] = 120
config['poisson']['lam_per_min'] = 0.3

env = make_env(config)
```

## Validation

The environment validates configuration on initialization and raises `ValueError` for invalid parameters:

- `K >= 1`
- `rows >= 2` and `cols >= 2`
- `horizon_min > 0`
- `window_min > 0` and `window_min <= horizon_min`
- `delta_conflict_min >= 0`
- All reward weights are finite

For best results, run a quick smoke test after changing configuration:

```bash
python -c "
import yaml
from martsim.env.top_env import make_env

with open('configs/my_config.yaml', 'r') as f:
    config = yaml.safe_load(f)

env = make_env(config)
obs = env.reset(seed=42)
print(f'✓ Configuration valid: {env.K} agents, {len(env.G.nodes())} nodes')
"
```

