"""
Data utilities for F1 Strategy Optimizer.

This module provides data processing and utility functions for F1 race data.
"""

import logging
from typing import Dict, Any, Optional, List
import pandas as pd
import numpy as np

# Use relative imports to avoid circular dependencies
from .config import config
from .utils.logger import setup_logger

logger = setup_logger(__name__)


class F1DataManager:
    """Manager class for F1 data operations."""

    def __init__(self):
        """Initialize the F1 data manager."""
        self.config = config

    def load_session_data(self, year: int, circuit: str, session_type: str = "R") -> Optional[pd.DataFrame]:
        """
        Load session data using FastF1.

        Args:
            year: Race year
            circuit: Circuit name
            session_type: Session type ('FP1', 'FP2', 'FP3', 'Q', 'R')

        Returns:
            DataFrame with session data or None if failed
        """
        try:
            import fastf1
            from fastf1 import plotting

            # Enable cache
            fastf1.Cache.enable_cache(self.config.fastf1['cache_dir'])

            # Load session
            session = fastf1.get_session(year, circuit, session_type)
            session.load()

            logger.info(f"Loaded {year} {circuit} {session_type} session data")
            return session

        except Exception as e:
            logger.error(f"Failed to load session {year} {circuit} {session_type}: {e}")
            return None


# Convenience functions for backward compatibility
def get_circuit_characteristics(circuit_name: str, year: int = 2023) -> Dict[str, Any]:
    """Get circuit characteristics from config."""
    return config.circuits.get(circuit_name, {})

def get_tire_degradation_model(circuit_name: str, year: int = 2023) -> Dict[str, Any]:
    """Get tire degradation model from config."""
    return config.tire_models
