"""
Configuration management for F1 Strategy Optimizer.

This module contains all hyperparameters, paths, and settings for the F1 RL system.
"""

import os
import json
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
import yaml
import logging
from dataclasses import dataclass, asdict
from enum import Enum

logger = logging.getLogger(__name__)

class Environment(Enum):
    """Environment types."""
    DEVELOPMENT = "development"
    TESTING = "testing"
    STAGING = "staging"
    PRODUCTION = "production"

@dataclass
class DatabaseConfig:
    """Database configuration."""
    host: str = "localhost"
    port: int = 5432
    name: str = "f1_optimizer"
    user: str = "f1_user"
    password: str = ""
    pool_size: int = 10

@dataclass
class RedisConfig:
    """Redis cache configuration."""
    host: str = "localhost"
    port: int = 6379
    db: int = 0
    password: str = ""

@dataclass
class MonitoringConfig:
    """Monitoring and observability configuration."""
    enable_metrics: bool = True
    metrics_port: int = 8080
    enable_tracing: bool = True
    jaeger_endpoint: str = "http://localhost:14268"
    log_level: str = "INFO"

class Config:
    """Central configuration class for all F1 strategy optimization settings."""

    def __init__(self, environment: Environment = Environment.DEVELOPMENT):
        self.environment = environment

        # Base paths
        self.project_root = Path(__file__).parent.parent.parent
        self.data_dir = self.project_root / "data"
        self.models_dir = self.project_root / "models"
        self.results_dir = self.project_root / "results"
        self.cache_dir = self.data_dir / "cache"
        self.logs_dir = self.project_root / "logs"

        # Create directories if they don't exist
        for dir_path in [self.data_dir, self.models_dir, self.results_dir, 
                        self.cache_dir, self.logs_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)

        # Load environment-specific configuration
        self._load_environment_config()

        # Initialize all configuration sections
        self._init_training_config()
        self._init_environment_config()
        self._init_reward_config()
        self._init_circuit_config()
        self._init_tire_models()
        self._init_weather_config()
        self._init_fastf1_config()
        self._init_model_paths()
        self._init_simulation_config()
        self._init_baseline_config()
        self._init_visualization_config()
        self._init_metrics_config()
        self._init_api_config()

        # External service configurations
        self.database = DatabaseConfig()
        self.redis = RedisConfig()
        self.monitoring = MonitoringConfig()

    def _load_environment_config(self):
        """Load environment-specific configuration."""
        config_file = self.project_root / "config" / f"{self.environment.value}.yaml"
        if config_file.exists():
            with open(config_file, 'r') as f:
                env_config = yaml.safe_load(f)
                self._update_from_dict(env_config)

    def _init_training_config(self):
        """Initialize training configuration with enhanced algorithms."""
        self.training = {
            'algorithm': 'PPO',
            'total_timesteps': 5_000_000,  # Increased for better training
            'learning_rate': 3e-4,
            'n_steps': 2048,
            'batch_size': 64,
            'n_epochs': 10,
            'gamma': 0.995,  # Increased for longer term planning
            'gae_lambda': 0.95,
            'clip_range': 0.2,
            'ent_coef': 0.01,
            'vf_coef': 0.5,
            'max_grad_norm': 0.5,
            'policy': 'MlpPolicy',
            'device': 'auto',  # 'cpu', 'cuda', or 'auto'
            'verbose': 1,
            'seed': 42,
            'n_envs': 8,  # Increased number of parallel environments
            'eval_freq': 50_000,
            'n_eval_episodes': 20,
            'save_freq': 100_000,
            'early_stopping_patience': 10,
            'tensorboard_log': True,
            'checkpoint_callback': True,
            # Enhanced algorithm parameters
            'algorithms': ['PPO', 'A2C'],  # Only compatible algorithms
            'use_curriculum_learning': True,  # Progressive difficulty training
            'curriculum_stages': 3,  # Number of curriculum stages
        }

    def _init_environment_config(self):
        """Initialize environment configuration."""
        self.environment_config = {
            'max_laps': 70,
            'min_laps': 50,
            'grid_size': 20,
            'tire_compounds': ['soft', 'medium', 'hard'],
            'tire_compound_codes': {'soft': 0, 'medium': 1, 'hard': 2},
            'pace_modes': 11,  # 0-10 scale from conserve to attack
            'max_fuel_load': 110.0,  # kg
            'min_fuel_load': 0.0,
            'pit_stop_time_loss': 25.0,  # seconds
            'safety_car_probability': 0.15,  # Per race
            'weather_change_probability': 0.1,  # Per race
            'max_tire_wear': 1.0,
            'tire_failure_threshold': 0.95,
            'fuel_flow_rate': 1.6,  # kg per lap average
            'drs_zones': 2,  # Average per circuit
            'enable_multi_agent': False,
            'enable_realistic_physics': True,
            # Enhanced environment parameters
            'observation_dim': 18,  # Extended observation space
            'action_dim': 3,  # MultiDiscrete action space
            # New parameters for better training
            'optimal_pit_window': [20, 40],  # Optimal lap range for pit stops
            'tire_degradation_sensitivity': 1.2,  # Increased sensitivity for better strategy
        }

    def _init_reward_config(self):
        """Initialize reward function configuration."""
        self.rewards = {
            'position_improvement': 100.0,  # Increased significantly to prioritize position
            'lap_time_performance': 50.0,   # Increased for better lap time sensitivity
            'pit_timing_efficiency': 200.0, # Increased for better pit strategy
            'tire_management_score': 150.0, # Increased for efficient tire usage
            'fuel_efficiency': 50.0,
            'pit_penalty': -200.0,          # Increased penalty for bad pit decisions
            'safety_violations': -500.0,    # Increased penalty for DNF
            'finish_bonus': 500.0,          # Increased finish bonus
            'points_multiplier': 10.0,      # Increased F1 points system multiplier
            'consistency_bonus': 50.0,
            'strategic_bonus': 100.0,
            # Enhanced reward parameters for better performance
            'overtake_reward': 150.0,       # Increased reward for passing cars
            'defensive_reward': 25.0,       # Reward for maintaining position
            'tire_preservation_bonus': 100.0, # Increased bonus for efficient tire usage
            # New rewards for specific goals
            'podium_bonus': 1000.0,         # Strong bonus for podium finishes
            'points_finish_bonus': 300.0,   # Bonus for points finishes (top 10)
            'win_bonus': 2000.0,            # Large bonus for winning
            'excessive_pit_stop_penalty': 150.0, # Penalty for too many pit stops
        }

    def _init_circuit_config(self):
        """Initialize circuit configuration."""
        self.circuits = {
            'monaco': {
                'name': 'Monaco',
                'length': 3.337,  # km
                'laps': 78,
                'pit_time_loss': 28.0,
                'tire_wear_factor': 0.8,
                'fuel_consumption_factor': 0.9,
                'overtaking_difficulty': 0.9,
                'weather_variation': 0.1,
                'safety_car_probability': 0.3,
                'drs_zones': 1,
                'elevation_change': 42,  # meters
                'corner_count': 19,
            },
            'silverstone': {
                'name': 'Silverstone',
                'length': 5.891,
                'laps': 52,
                'pit_time_loss': 22.0,
                'tire_wear_factor': 1.2,
                'fuel_consumption_factor': 1.1,
                'overtaking_difficulty': 0.3,
                'weather_variation': 0.4,
                'safety_car_probability': 0.1,
                'drs_zones': 2,
                'elevation_change': 15,
                'corner_count': 18,
            },
            'spa': {
                'name': 'Spa-Francorchamps',
                'length': 7.004,
                'laps': 44,
                'pit_time_loss': 24.0,
                'tire_wear_factor': 0.7,
                'fuel_consumption_factor': 1.0,
                'overtaking_difficulty': 0.5,
                'weather_variation': 0.8,
                'safety_car_probability': 0.2,
                'drs_zones': 1,
                'elevation_change': 100,
                'corner_count': 20,
            },
            'monza': {
                'name': 'Monza',
                'length': 5.793,
                'laps': 53,
                'pit_time_loss': 23.0,
                'tire_wear_factor': 0.6,
                'fuel_consumption_factor': 0.9,
                'overtaking_difficulty': 0.4,
                'weather_variation': 0.3,
                'safety_car_probability': 0.15,
                'drs_zones': 3,
                'elevation_change': 8,
                'corner_count': 11,
            },
            'suzuka': {
                'name': 'Suzuka',
                'length': 5.807,
                'laps': 53,
                'pit_time_loss': 25.0,
                'tire_wear_factor': 1.1,
                'fuel_consumption_factor': 1.0,
                'overtaking_difficulty': 0.6,
                'weather_variation': 0.5,
                'safety_car_probability': 0.2,
                'drs_zones': 1,
                'elevation_change': 35,
                'corner_count': 18,
            },
            # Additional circuits would be defined here
        }

    def _init_tire_models(self):
        """Initialize tire degradation models."""
        self.tire_models = {
            'soft': {
                'degradation_rate': 0.03,
                'peak_performance': 0.98,
                'optimal_temperature': 95,
                'temperature_sensitivity': 0.02
            },
            'medium': {
                'degradation_rate': 0.02,
                'peak_performance': 0.95,
                'optimal_temperature': 90,
                'temperature_sensitivity': 0.015
            },
            'hard': {
                'degradation_rate': 0.01,
                'peak_performance': 0.92,
                'optimal_temperature': 85,
                'temperature_sensitivity': 0.01
            }
        }

    def _init_weather_config(self):
        """Initialize weather configuration."""
        self.weather = {
            'dry': {
                'grip_factor': 1.0,
                'degradation_factor': 1.0,
                'fuel_consumption_factor': 1.0
            },
            'wet': {
                'grip_factor': 0.7,
                'degradation_factor': 0.5,
                'fuel_consumption_factor': 0.9
            },
            'variable': {
                'grip_factor': 0.85,
                'degradation_factor': 0.75,
                'fuel_consumption_factor': 0.95
            }
        }

    def _init_fastf1_config(self):
        """Initialize FastF1 configuration."""
        self.fastf1 = {
            'cache_dir': str(self.cache_dir),
            'enable_cache': True,
            'api_key': os.environ.get('FASTF1_API_KEY', ''),
            'cache_expiry_days': 7
        }

    def _init_model_paths(self):
        """Initialize model paths."""
        self.model_paths = {
            'best_model': self.models_dir / "best_model.zip",
            'tensorboard_dir': self.logs_dir / "tensorboard",
            'checkpoints_dir': self.models_dir / "checkpoints"
        }

        # Create model paths
        self.model_paths['tensorboard_dir'].mkdir(exist_ok=True)
        self.model_paths['checkpoints_dir'].mkdir(exist_ok=True)

    def _init_simulation_config(self):
        """Initialize simulation configuration."""
        self.simulation = {
            'default_episodes': 100,
            'evaluation_episodes': 50,
            'detailed_analysis': True,
            'save_results': True,
            'compare_strategies': ['conservative', 'aggressive', 'balanced']
        }

    def _init_baseline_config(self):
        """Initialize baseline strategy configuration."""
        self.baseline_strategies = {
            'conservative': {
                'pit_stop_frequency': 'low',
                'tire_choice': 'hard',
                'pace_mode': 'conservative',
                'target_position': 'top_10'
            },
            'aggressive': {
                'pit_stop_frequency': 'high',
                'tire_choice': 'soft',
                'pace_mode': 'aggressive',
                'target_position': 'podium'
            },
            'balanced': {
                'pit_stop_frequency': 'medium',
                'tire_choice': 'medium',
                'pace_mode': 'neutral',
                'target_position': 'points'
            }
        }

    def _init_visualization_config(self):
        """Initialize visualization configuration."""
        self.visualization = {
            'plot_style': 'seaborn',
            'color_scheme': 'f1_theme',
            'default_figsize': (12, 8),
            'dpi': 100,
            'save_format': 'png',
            'interactive_plots': True
        }

    def _init_metrics_config(self):
        """Initialize metrics configuration."""
        self.metrics = {
            'track_performance': True,
            'log_frequency': 1000,
            'performance_window': 10000,
            'export_metrics': True,
            'metrics_format': 'json'
        }

    def _init_api_config(self):
        """Initialize API configuration."""
        self.api = {
            'host': '0.0.0.0',
            'port': int(os.environ.get('API_PORT', 8000)),
            'auth_required': os.environ.get('AUTH_REQUIRED', 'false').lower() == 'true',
            'cors_origins': ['*'],
            'rate_limit': 1000,  # requests per hour
            'jwt_secret': os.environ.get('JWT_SECRET', 'f1-strategy-secret'),
            'debug': self.environment == Environment.DEVELOPMENT
        }

    def _update_from_dict(self, config_dict: Dict[str, Any]):
        """Update configuration from dictionary."""
        for key, value in config_dict.items():
            if hasattr(self, key):
                if isinstance(getattr(self, key), dict):
                    getattr(self, key).update(value)
                else:
                    setattr(self, key, value)

    def save_config(self, path: Optional[str] = None):
        """Save current configuration to file."""
        if path is None:
            path = self.project_root / "config" / f"{self.environment.value}.yaml"
        
        # Convert to dictionary
        config_dict = {}
        for attr_name in dir(self):
            if not attr_name.startswith('_') and not callable(getattr(self, attr_name)):
                attr_value = getattr(self, attr_name)
                if isinstance(attr_value, (dict, list, str, int, float, bool)):
                    config_dict[attr_name] = attr_value
                elif hasattr(attr_value, '__dict__'):
                    config_dict[attr_name] = attr_value.__dict__
        
        # Save to file
        with open(path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False)
        
        logger.info(f"Configuration saved to {path}")

    def load_config(self, path: str):
        """Load configuration from file."""
        with open(path, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        self._update_from_dict(config_dict)
        logger.info(f"Configuration loaded from {path}")


# Global configuration instance
config = Config()

def validate_environment() -> bool:
    """Validate that the environment is properly configured."""
    try:
        # Check required dependencies
        import fastf1
        import stable_baselines3
        import gymnasium
        import torch
        
        # Check configuration
        if not config.models_dir.exists():
            config.models_dir.mkdir(parents=True)
            
        if not config.results_dir.exists():
            config.results_dir.mkdir(parents=True)
            
        logger.info("Environment validation passed")
        return True
    except Exception as e:
        logger.error(f"Environment validation failed: {e}")
        return False