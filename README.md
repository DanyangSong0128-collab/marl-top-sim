# MARL TOP Simulator

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests](https://img.shields.io/badge/tests-pytest-green.svg)](https://docs.pytest.org/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Linting: ruff](https://img.shields.io/badge/linting-ruff-red.svg)](https://github.com/charliermarsh/ruff)

**A multi-agent reinforcement learning simulator for the Traveling Officer Problem (TOP) with cooperative and competitive dynamics, multi-objective rewards, and comprehensive logging.**

## Table of Contents

- [Overview](#overview)
- [Quickstart](#quickstart)
- [Project Layout](#project-layout)
- [Configuration](#configuration)
- [Run Baselines & Evaluation](#run-baselines--evaluation)
- [Logging & Reproducibility](#logging--reproducibility)
- [Testing](#testing)
- [Ethics & Data](#ethics--data)
- [Roadmap](#roadmap)
- [Citation](#citation)
- [Contributing](#contributing)
- [License](#license)

## Overview

The MARL TOP Simulator provides a PettingZoo-compatible environment where multiple officers coordinate to respond to violations across a graph-based city. The simulator features:

- **Multi-Agent Coordination**: 2+ officers with independent policies or shared strategies
- **Graph-Based Topology**: NetworkX-powered grids or custom graphs with Dijkstra routing
- **Dynamic Events**: Poisson arrival processes with exponential violation lifetimes
- **Conflict Resolution**: First-arrival-wins mechanism with switching costs
- **Multi-Objective Rewards**: Vectorized rewards (tickets, distance, conflicts, fairness)
- **Comprehensive Logging**: CSV export and optional Weights & Biases integration
- **Baseline Algorithms**: Greedy patrol baseline for performance comparison

## Quickstart

### Requirements

- Python 3.10 or higher
- pip and venv

### Installation

```bash
# Clone repository
git clone <repository-url>
cd marl-top-sim

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### First Run

Create and run a minimal TOP environment:

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / "src"))

from martsim.env.top_env import make_env

# Create environment configuration
config = {
    "K": 2,  # 2 officers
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

# Create environment
env = make_env(config)

# Reset and take one step
observations = env.reset(seed=42)
print(f"Agents: {env.agents}")
print(f"Initial observation keys: {list(observations[env.agents[0]].keys())}")

# Take action (0 = wait for all agents)
actions = {agent_id: 0 for agent_id in env.agents}
obs, rewards, terminated, truncated, infos = env.step(actions)

print(f"Rewards: {rewards}")
print(f"Episode complete: {all(truncated.values())}")
```

## Project Layout

```
marl-top-sim/
├── configs/
│   └── default.yaml              # Default environment configuration
├── src/
│   ├── martsim/                  # Main package
│   │   ├── env/                  # Environment implementation
│   │   │   └── top_env.py        # PettingZoo-style TOP environment
│   │   ├── baselines/            # Baseline algorithms
│   │   │   └── greedy.py         # Greedy patrol baseline
│   │   └── eval/                 # Evaluation utilities
│   │       └── runner.py         # Evaluation runner
│   ├── agents/                   # RL agents (PPO, etc.)
│   │   └── ppo_multi.py          # Independent PPO learners
│   ├── utils/                    # Utility modules
│   │   ├── graph.py              # Graph operations (Dijkstra, etc.)
│   │   ├── synthetic.py          # Violation generation (Poisson)
│   │   └── obs_encode.py         # Observation encoding for RL
│   └── loggingx/                 # Logging utilities
│       ├── csvlog.py             # CSV logger
│       └── wb.py                 # Weights & Biases wrapper
├── tests/                        # Test suite (pytest)
│   ├── conftest.py               # Shared fixtures
│   ├── test_env_step_reset.py    # Environment API tests
│   ├── test_baselines.py         # Baseline tests
│   ├── test_logging.py           # Logging tests
│   └── test_utils*.py            # Utility tests
├── scripts/                      # Example scripts
│   └── run_greedy_smoke.py       # Quick greedy baseline demo
├── docs/                         # Documentation
│   ├── architecture.md           # System architecture
│   ├── config.md                 # Configuration reference
│   └── ethics.md                 # Ethics and data privacy
├── outputs/                      # Output directory (git-ignored)
│   ├── csv/                      # CSV logs
│   └── checkpoints/              # Model checkpoints
├── README.md                     # This file
├── CONTRIBUTING.md               # Contributing guidelines
├── CITATION.cff                  # Citation metadata
├── CHANGELOG.md                  # Version history
├── LICENSE                       # MIT license
├── requirements.txt              # Python dependencies
└── pyproject.toml                # Project metadata and tool configs
```

## Configuration

The simulator uses YAML configuration files to define environment parameters. Here's a minimal example:

```yaml
# Environment Parameters
K: 2                    # Number of officers
rows: 6                 # Grid rows
cols: 6                 # Grid columns
speed_m_per_min: 70.0   # Officer speed (meters/minute)
horizon_min: 60         # Episode length (minutes)
window_min: 5           # Time window size for aggregation
delta_conflict_min: 1.0 # Conflict detection threshold

# Reward weights (ω vector for scalar reward R = ω·r_vec)
reward_weights:
  tickets: 1.0          # Weight for collected tickets
  distance: -0.1        # Penalty per meter traveled
  conflict: -0.5        # Penalty for conflicts
  fairness: -0.2        # Fairness adjustment (Jain index)

# Poisson violation generation
poisson:
  lam_per_min: 0.1      # Arrival rate (violations/minute)
  life_exp_mean: 10.0   # Mean violation lifetime (minutes)

# Logging (optional)
logging:
  wandb:
    project: "marl-top"
    entity: null
  csv:
    output_dir: "results"
    filename: "summary.csv"

# Random seed for reproducibility
seed: 42
```

**Key Parameters:**

- `K`: Number of officers (agents)
- `horizon_min`: Maximum episode length in minutes
- `window_min`: Time window for violation aggregation
- `reward_weights`: Weight vector ω for multi-objective reward aggregation
- `poisson.lam_per_min`: Poisson arrival rate for violations
- `poisson.life_exp_mean`: Mean lifetime for violations (exponential distribution)

See [docs/config.md](docs/config.md) for complete reference.

## Run Baselines & Evaluation

> **Quick Start**: For environment verification, see [QUICK_ENV_TEST.md](QUICK_ENV_TEST.md)

### Greedy Baseline

Run the greedy baseline with evaluation:

```bash
# Quick smoke test (5 episodes)
python scripts/run_greedy_smoke.py

# Environment test (15 episodes with W&B logging)
python scripts/test_env_greedy.py

# Full evaluation with logging
python -c "
import sys
sys.path.insert(0, 'src')

from eval.runner import Evaluator

# Load config
import yaml
with open('configs/default.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Run evaluation
evaluator = Evaluator(
    env_cfg=config,
    seed=42,
    out_dir='outputs',
    use_wandb=False  # Set to True to enable W&B logging
)

metrics = evaluator.run(episodes=50, max_steps=200)

print(f'Completed {len(metrics)} episodes')
print(f'Mean return: {sum(m[\"return_mean\"] for m in metrics) / len(metrics):.2f}')
"
```

### Outputs

Results are saved to:
- `outputs/csv/summary.csv`: Per-episode metrics
- `outputs/wandb/`: Weights & Biases logs (if enabled)
- `outputs/checkpoints/`: Model checkpoints (for RL training)

## Logging & Reproducibility

### CSV Logging

Use the `CsvLogger` for automatic CSV export:

```python
from loggingx.csvlog import CsvLogger

logger = CsvLogger("outputs/csv", "metrics.csv")
logger.log_row({"episode": 1, "return": 42.5, "steps": 100})
logger.log_row({"episode": 2, "return": 45.2, "steps": 95})
logger.close()
```

### Weights & Biases

W&B logging is optional with graceful fallback:

```python
from loggingx.wb import init_wandb, log_artifact

# Initialize (returns NullLogger if wandb not installed)
wb = init_wandb("marl-top", "experiment-1", config_dict, "outputs")

# Log metrics
wb.log({"episode": 1, "return": 42.5}, step=1)

# Log artifacts
log_artifact("outputs/csv/summary.csv", "results")

wb.finish()
```

### Reproducibility

Set seeds for deterministic behavior:

```python
import numpy as np
import random

# Set seeds
seed = 42
np.random.seed(seed)
random.seed(seed)

# Environment will use seed on reset
observations = env.reset(seed=seed)
```

## Testing

Run the full test suite:

```bash
# All tests
python -m pytest -q

# Specific test files
python -m pytest tests/test_env_step_reset.py -v

# With coverage
python -m pytest --cov=martsim --cov-report=html

# Fast tests only
python -m pytest -q -m "not slow"
```

Test suite includes:
- Environment API tests (reset, step, termination)
- Baseline algorithm tests (greedy policy)
- Logging tests (CSV, W&B wrapper)
- Utility tests (graph operations, Poisson generation)
- Integration tests (end-to-end episodes)

## Ethics & Data

**This simulator uses only synthetic, anonymized data.** No personal information or real-world violation data is collected or processed.

Key principles:
- All violations are generated via Poisson processes
- No personally identifiable information (PII)
- GDPR-compliant by design (no data collection)
- Fairness metrics built-in (Jain index)

See [docs/ethics.md](docs/ethics.md) for detailed ethical guidelines and responsible AI practices.

## Roadmap

Future development priorities:

1. **Advanced MARL Algorithms**: Implement QMIX, MADDPG, and other state-of-the-art multi-agent RL methods
2. **Pareto Evaluation**: Multi-objective optimization analysis and Pareto frontier visualization
3. **Ablation Studies**: Systematic analysis of reward components, conflict mechanisms, and fairness metrics
4. **City-Scale Graphs**: Support for real city networks (OpenStreetMap integration)
5. **Benchmark Suite**: Standardized scenarios for algorithm comparison
6. **ACO/Meta-Heuristic Baselines**: Add Ant Colony Optimization and genetic algorithm baselines
7. **LLM-in-the-Loop**: Explore large language model integration for high-level planning

## Citation

If you use this simulator in your research, please cite:

```bibtex
@software{marl_top_sim_2024,
  title = {MA-RL TOP Simulator: Multi-Agent Reinforcement Learning for the Traveling Officer Problem},
  author = {MARL TOP Team},
  year = {2024},
  version = {0.1.0},
  url = {https://github.com/example/marl-top-sim}
}
```

See [CITATION.cff](CITATION.cff) for machine-readable citation metadata.

## Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for:
- Development environment setup
- Code style guidelines (Black, Ruff, MyPy)
- Testing requirements
- Pull request process

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

**Documentation**: [docs/](docs/) | **Issues**: [GitHub Issues](https://github.com/example/marl-top-sim/issues) | **Discussions**: [GitHub Discussions](https://github.com/example/marl-top-sim/discussions)