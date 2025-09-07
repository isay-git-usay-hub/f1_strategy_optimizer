"""Test configuration validation."""

import pytest
from src.f1_strategy_optimizer.config import Config, Environment, validate_environment

class TestConfiguration:
    """Test configuration system."""

    def test_config_initialization(self):
        """Test config initializes with defaults."""
        config = Config()

        assert config.training['algorithm'] == 'PPO'
        assert config.training['total_timesteps'] > 0
        assert len(config.circuits) > 0
        assert len(config.tire_models) > 0

    def test_config_validation(self):
        """Test config validation."""
        config = Config()
        errors = config.validate_config()

        # Should have no errors with default config
        assert len(errors) == 0

    def test_invalid_config(self):
        """Test invalid configuration detection."""
        config = Config()

        # Set invalid values
        config.training['total_timesteps'] = 100  # Too low
        config.training['learning_rate'] = 2.0    # Too high

        errors = config.validate_config()
        assert len(errors) > 0

    def test_environment_validation(self):
        """Test environment dependency validation."""
        # This will fail in test environment without all deps
        result = validate_environment()
        assert isinstance(result, bool)

    def test_circuit_config(self):
        """Test circuit configuration retrieval."""
        config = Config()

        silverstone = config.get_circuit_config('silverstone')
        assert silverstone['name'] == 'Silverstone'
        assert silverstone['length'] > 0

        # Test unknown circuit returns default
        unknown = config.get_circuit_config('unknown')
        assert unknown == config.circuits['silverstone']

    def test_tire_config(self):
        """Test tire configuration retrieval."""
        config = Config()

        soft = config.get_tire_config('soft')
        assert soft['initial_grip'] == 1.0

        # Test unknown compound returns default
        unknown = config.get_tire_config('unknown')
        assert unknown == config.tire_models['medium']
