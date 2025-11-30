# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Planned
- Advanced MARL algorithms (QMIX, MADDPG)
- Pareto frontier visualization for multi-objective analysis
- OpenStreetMap integration for real city networks
- ACO and genetic algorithm baselines
- Benchmark suite with standardized scenarios

## [0.1.0] - 2024-10-28

### Added

#### Core Environment
- PettingZoo-compatible multi-agent TOP environment
- Graph-based topology with NetworkX integration
- Dijkstra shortest path routing
- Poisson arrival process for violations
- Exponential lifetime distribution for violations
- Multi-objective reward system (tickets, distance, conflicts, fairness)
- Jain's fairness index implementation
- Conflict resolution with first-arrival-wins mechanism
- Time window aggregation for violations

#### Baselines
- Greedy patrol baseline with nearest-violation selection
- Random seed support for reproducibility

#### RL Infrastructure
- Independent PPO implementation with stable-baselines3
- Observation encoding utilities for neural networks
- Experience buffer management
- Model checkpointing

#### Utilities
- Grid graph generation with configurable size and speed
- Random connected node sampling
- Violation generation and lifecycle management
- CSV logging with automatic directory creation
- Weights & Biases integration with graceful fallback
- Deterministic seeding utilities

#### Evaluation
- Evaluation runner with episode orchestration
- Per-episode metric collection
- CSV export for results
- Optional W&B logging

#### Testing
- Comprehensive pytest suite (42+ tests)
- Environment API tests (reset, step, termination)
- Baseline policy tests
- Logging utility tests
- Graph and violation generation tests
- Shared fixtures via conftest.py
- Deterministic test execution with fixed seeds

#### Documentation
- Complete README with quickstart and examples
- Architecture documentation with component diagrams
- Configuration reference with scaling guidelines
- Ethics and data privacy guidelines
- Contributing guidelines
- Citation metadata (CITATION.cff)
- MIT license

#### Configuration
- YAML-based configuration system
- Configurable environment parameters
- Reward weight customization
- Poisson process parameters
- Logging configuration

#### Code Quality
- Black code formatting
- Ruff linting
- Type hints throughout
- Google-style docstrings
- Pre-commit hooks
- MyPy type checking support

### Dependencies
- Python 3.10+ support
- gymnasium >= 0.29.0
- pettingzoo >= 1.24.0
- networkx >= 3.0
- numpy >= 1.24.0
- pandas >= 2.0.0
- pyyaml >= 6.0
- matplotlib >= 3.7.0
- scipy >= 1.10.0
- stable-baselines3 >= 2.3.2 (optional)
- torch >= 2.0.0 (optional)
- wandb >= 0.15.0 (optional)

### Project Structure
- Modular package organization under src/
- Separate directories for environment, agents, baselines, evaluation, and utilities
- Comprehensive test suite under tests/
- Configuration files under configs/
- Example scripts under scripts/
- Documentation under docs/

[Unreleased]: https://github.com/example/marl-top-sim/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/example/marl-top-sim/releases/tag/v0.1.0

