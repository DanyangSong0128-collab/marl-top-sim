# Contributing to MARL TOP Simulator

Thank you for considering contributing to the MARL TOP Simulator! This document provides guidelines for contributing code, documentation, and bug reports.

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Getting Started](#getting-started)
- [Development Environment](#development-environment)
- [Coding Standards](#coding-standards)
- [Testing](#testing)
- [Documentation](#documentation)
- [Pull Request Process](#pull-request-process)
- [Git Workflow](#git-workflow)

## Code of Conduct

This project adheres to a code of conduct that promotes a welcoming and inclusive environment:

- **Be Respectful**: Treat everyone with respect and professionalism
- **Be Constructive**: Provide constructive feedback and criticism
- **Be Collaborative**: Work together towards common goals
- **Be Inclusive**: Welcome contributors from all backgrounds

## Getting Started

### Prerequisites

- Python 3.10 or higher
- Git
- pip and venv

### Fork and Clone

```bash
# Fork the repository on GitHub, then clone your fork
git clone https://github.com/YOUR_USERNAME/marl-top-sim.git
cd marl-top-sim

# Add upstream remote
git remote add upstream https://github.com/example/marl-top-sim.git
```

## Development Environment

### Create Virtual Environment

```bash
# Create venv
python -m venv venv

# Activate (Linux/Mac)
source venv/bin/activate

# Activate (Windows)
venv\Scripts\activate
```

### Install Dependencies

```bash
# Install core dependencies
pip install -r requirements.txt

# Install development dependencies
pip install pytest pytest-cov black ruff mypy pre-commit

# Install pre-commit hooks
pre-commit install
```

### Verify Setup

```bash
# Run tests
python -m pytest -q

# Check code style
black --check src/ tests/
ruff check src/ tests/

# Type check (optional)
mypy src/
```

## Coding Standards

### Style Guide

We follow PEP 8 with some adjustments:

- **Line Length**: 88 characters (Black default)
- **Imports**: Sort with isort (automated by Ruff)
- **Quotes**: Double quotes preferred (Black enforces this)
- **Docstrings**: Google style

### Code Formatting

Use **Black** for automatic formatting:

```bash
# Format all files
black src/ tests/

# Check without modifying
black --check src/ tests/
```

### Linting

Use **Ruff** for linting:

```bash
# Run linter
ruff check src/ tests/

# Auto-fix issues
ruff check src/ tests/ --fix
```

### Type Hints

- **Required**: All public functions and methods must have type hints
- **Optional**: Private functions may omit type hints if obvious
- **Type Checking**: Run `mypy src/` before committing (optional but recommended)

Example:

```python
from typing import Dict, List, Optional

def calculate_reward(tickets: int, distance: float, 
                    weights: Optional[Dict[str, float]] = None) -> float:
    """Calculate scalar reward from components.
    
    Args:
        tickets: Number of tickets collected
        distance: Distance traveled in meters
        weights: Optional custom weights
        
    Returns:
        Scalar reward value
    """
    if weights is None:
        weights = {"tickets": 1.0, "distance": -0.1}
    return weights["tickets"] * tickets + weights["distance"] * distance
```

### Docstrings

Use **Google style** docstrings:

```python
def complex_function(param1: int, param2: str, param3: Optional[List[int]] = None) -> Dict[str, Any]:
    """Short one-line summary.
    
    More detailed explanation if needed. This can span
    multiple lines and provide context.
    
    Args:
        param1: Description of param1
        param2: Description of param2
        param3: Description of param3. Defaults to None.
        
    Returns:
        Dictionary containing:
            - key1: Description
            - key2: Description
            
    Raises:
        ValueError: When param1 is negative
        TypeError: When param2 is not a string
        
    Example:
        >>> result = complex_function(42, "test")
        >>> print(result["key1"])
        42
    """
    pass
```

## Testing

### Running Tests

```bash
# Run all tests
python -m pytest

# Run specific test file
python -m pytest tests/test_env_step_reset.py

# Run with coverage
python -m pytest --cov=martsim --cov-report=html

# Fast tests only (skip slow tests)
python -m pytest -m "not slow"

# Verbose output
python -m pytest -v
```

### Writing Tests

- **Location**: Tests go in `tests/` directory
- **Naming**: Test files must start with `test_`
- **Fixtures**: Use `conftest.py` for shared fixtures
- **Deterministic**: Use fixed seeds for reproducibility
- **Fast**: Keep tests under 15 seconds total runtime

Example test:

```python
import pytest
from martsim.env.top_env import make_env

def test_environment_reset():
    """Test that environment resets correctly."""
    config = {"K": 2, "rows": 3, "cols": 3, "horizon_min": 20}
    env = make_env(config)
    
    obs = env.reset(seed=42)
    
    assert len(obs) == 2
    assert "officer_0" in obs
    assert "officer_1" in obs
```

### Test Coverage

- Aim for >80% coverage
- All new features must include tests
- Bug fixes should include regression tests

## Documentation

### Code Documentation

- **Docstrings**: Required for all public functions/classes
- **Comments**: Use sparingly; code should be self-documenting
- **Type Hints**: Serve as inline documentation

### Project Documentation

Documentation files in `docs/`:

- `architecture.md`: System design and components
- `config.md`: Configuration reference
- `ethics.md`: Ethical guidelines

Update documentation when:
- Adding new features
- Changing APIs
- Updating configuration options

### README Updates

Update README.md when:
- Adding new commands or usage patterns
- Changing installation procedure
- Adding new dependencies

## Pull Request Process

### Before Submitting

1. **Update from upstream**:
   ```bash
   git fetch upstream
   git rebase upstream/main
   ```

2. **Run tests**:
   ```bash
   python -m pytest -q
   ```

3. **Check code style**:
   ```bash
   black --check src/ tests/
   ruff check src/ tests/
   ```

4. **Update documentation** if needed

5. **Add entry to CHANGELOG.md** under "Unreleased"

### PR Checklist

- [ ] Tests pass locally
- [ ] Code formatted with Black
- [ ] Linting passes (Ruff)
- [ ] Type hints added for new functions
- [ ] Docstrings added/updated
- [ ] Documentation updated if needed
- [ ] CHANGELOG.md updated
- [ ] Commits follow conventional commits format
- [ ] PR description explains changes clearly

### PR Description Template

```markdown
## Description
Brief description of changes

## Type of Change
- [ ] Bug fix (non-breaking change fixing an issue)
- [ ] New feature (non-breaking change adding functionality)
- [ ] Breaking change (fix or feature causing existing functionality to break)
- [ ] Documentation update

## Testing
Describe testing performed:
- [ ] Added new tests
- [ ] All existing tests pass
- [ ] Tested manually

## Checklist
- [ ] Code follows project style
- [ ] Documentation updated
- [ ] CHANGELOG.md updated
```

## Git Workflow

### Branch Naming

Use descriptive branch names:

```
feature/add-aco-baseline
fix/conflict-detection-bug
docs/improve-config-reference
test/add-fairness-tests
chore/update-dependencies
```

### Conventional Commits

Follow [Conventional Commits](https://www.conventionalcommits.org/):

```
<type>(<scope>): <description>

[optional body]

[optional footer]
```

**Types:**
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation changes
- `style`: Code style changes (formatting, etc.)
- `refactor`: Code refactoring
- `test`: Adding or updating tests
- `chore`: Maintenance tasks (dependencies, build, etc.)

**Examples:**

```bash
git commit -m "feat(env): add custom graph topology support"
git commit -m "fix(logging): resolve CSV fieldname mismatch"
git commit -m "docs(config): add scaling guidelines"
git commit -m "test(baselines): add greedy policy tests"
git commit -m "chore(deps): update networkx to 3.2"
```

### Keeping Fork Updated

```bash
# Fetch upstream changes
git fetch upstream

# Rebase your branch
git rebase upstream/main

# Force push to your fork (if needed after rebase)
git push origin your-branch-name --force-with-lease
```

## Pre-commit Hooks

We use pre-commit to run checks automatically:

```bash
# Install hooks
pre-commit install

# Run manually
pre-commit run --all-files

# Update hooks
pre-commit autoupdate
```

Hooks run:
- Black (formatting)
- Ruff (linting)
- Trailing whitespace removal
- YAML validation
- Debug statement check

## Questions?

- **GitHub Issues**: For bug reports and feature requests
- **GitHub Discussions**: For questions and general discussion
- **Email**: maintainer@example.com (if established)

## Recognition

Contributors are recognized in:
- CHANGELOG.md (per-release contributors)
- GitHub contributors page
- Project README (major contributors)

Thank you for contributing! 🎉

