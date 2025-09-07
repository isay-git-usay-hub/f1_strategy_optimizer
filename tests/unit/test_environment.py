"""Test F1 environment functionality."""

import pytest
import numpy as np
from unittest.mock import Mock, patch

from src.f1_strategy_optimizer.f1_env import F1StrategyEnv

class TestF1StrategyEnv:
    """Test F1 strategy environment."""

    def test_environment_initialization(self):
        """Test environment initializes correctly."""
        env = F1StrategyEnv(circuit='silverstone')

        assert env.circuit == 'silverstone'
        assert env.action_space.nvec.tolist() == [2, 3, 11]
        assert env.observation_space.shape == (16,)

        env.close()

    def test_reset(self):
        """Test environment reset."""
        env = F1StrategyEnv(circuit='silverstone')

        obs, info = env.reset(seed=42)

        assert obs.shape == (16,)
        assert isinstance(info, dict)
        assert 'circuit' in info
        assert info['circuit'] == 'silverstone'

        env.close()

    def test_step(self):
        """Test environment step."""
        env = F1StrategyEnv(circuit='silverstone')
        env.reset(seed=42)

        action = np.array([0, 1, 5])  # No pit, medium tires, balanced pace
        obs, reward, terminated, truncated, info = env.step(action)

        assert obs.shape == (16,)
        assert isinstance(reward, (int, float))
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)

        env.close()

    def test_pit_stop(self):
        """Test pit stop execution."""
        env = F1StrategyEnv(circuit='silverstone')
        env.reset(seed=42)

        # Advance a few laps first
        for _ in range(10):
            action = np.array([0, 1, 5])  # No pit
            env.step(action)

        initial_pit_stops = env.total_pit_stops
        initial_tire_age = env.tire_age

        # Execute pit stop
        action = np.array([1, 0, 5])  # Pit, soft tires, balanced pace
        obs, reward, terminated, truncated, info = env.step(action)

        assert env.total_pit_stops > initial_pit_stops
        assert env.tire_age < initial_tire_age

        env.close()

    def test_race_completion(self):
        """Test race completion."""
        env = F1StrategyEnv(circuit='silverstone')
        env.reset(seed=42)

        # Fast forward to near end of race
        env.current_lap = env.total_laps - 1

        action = np.array([0, 1, 5])
        obs, reward, terminated, truncated, info = env.step(action)

        assert terminated is True
        assert env.race_finished is True

        env.close()

    def test_dnf_conditions(self):
        """Test DNF conditions."""
        env = F1StrategyEnv(circuit='silverstone')
        env.reset(seed=42)

        # Force fuel depletion
        env.fuel_load = 0
        env._update_race_dynamics()

        assert env.dnf is True

        env.close()
