"""
F1 Strategy Optimizer - A Reinforcement Learning approach to Formula 1 race strategy optimization.

This package provides tools for training AI agents to make optimal pit stop decisions,
tire strategies, and pace management in Formula 1 races using real telemetry data.
"""

__version__ = "1.0.0"
__author__ = "F1 Strategy Optimizer Team"
__email__ = "contact@f1optimizer.ai"
__license__ = "MIT"

import logging
import sys
from pathlib import Path

# Configure package-wide logging
def setup_logging(level=logging.INFO):
    """Setup package-wide logging configuration."""
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler('f1_optimizer.log')
        ]
    )

# Initialize logging
setup_logging()

# Add src directory to path for imports
src_path = Path(__file__).parent.parent.parent / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

# Import main components for easy access
from .config import config
from .f1_env import F1StrategyEnv
from .train_agent import F1AgentTrainer
from .model_comparison import ModelComparator

__all__ = [
    "config",
    "F1StrategyEnv",
    "F1AgentTrainer",
    "ModelComparator"
]