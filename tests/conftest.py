"""Test configuration for F1 Strategy Optimizer."""

import pytest
import tempfile
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

@pytest.fixture
def temp_dir():
    """Create temporary directory for tests."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)

@pytest.fixture
def mock_config(temp_dir):
    """Create mock configuration for tests."""
    from src.f1_strategy_optimizer.config import Config, Environment

    config = Config(Environment.TESTING)
    config.data_dir = temp_dir / "data"
    config.models_dir = temp_dir / "models"
    config.results_dir = temp_dir / "results"
    config.cache_dir = temp_dir / "cache"

    # Create directories
    for directory in [config.data_dir, config.models_dir, config.results_dir, config.cache_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    return config
