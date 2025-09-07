"""
Comprehensive tests for model validation and performance benchmarking.
"""

import pytest
import numpy as np
import tempfile
import json
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.f1_strategy_optimizer.model_validation import ModelValidator, CrossValidation
from src.f1_strategy_optimizer.hyperparameter_tuning import HyperparameterOptimizer, AutoML
from src.f1_strategy_optimizer.f1_env import F1StrategyEnv


class TestModelValidator:
    """Test suite for ModelValidator class."""
    
    @pytest.fixture
    def mock_model(self):
        """Create a mock model for testing."""
        model = Mock()
        model.predict = Mock(return_value=([0, 1, 5], None))
        return model
    
    @pytest.fixture
    def validator(self, mock_model):
        """Create a validator instance with mock model."""
        with tempfile.NamedTemporaryFile(suffix='.zip', delete=False) as f:
            model_path = f.name
        
        validator = ModelValidator(model_path, "silverstone")
        validator.model = mock_model
        return validator
    
    def test_validator_initialization(self):
        """Test validator initialization."""
        validator = ModelValidator("test_model.zip", "monaco")
        assert validator.model_path == "test_model.zip"
        assert validator.circuit == "monaco"
        assert validator.model is None
        assert validator.validation_results == {}
    
    @patch('src.f1_strategy_optimizer.model_validation.PPO')
    def test_load_model_ppo(self, mock_ppo):
        """Test loading PPO model."""
        validator = ModelValidator("model_PPO_test.zip", "silverstone")
        mock_ppo.load.return_value = Mock()
        
        validator.load_model()
        
        mock_ppo.load.assert_called_once_with("model_PPO_test.zip")
        assert validator.model is not None
    
    @patch('src.f1_strategy_optimizer.model_validation.A2C')
    def test_load_model_a2c(self, mock_a2c):
        """Test loading A2C model."""
        validator = ModelValidator("model_a2c_test.zip", "silverstone")
        mock_a2c.load.return_value = Mock()
        
        validator.load_model()
        
        mock_a2c.load.assert_called_once_with("model_a2c_test.zip")
        assert validator.model is not None
    
    def test_load_model_unknown_type(self):
        """Test loading unknown model type raises error."""
        validator = ModelValidator("model_unknown.zip", "silverstone")
        
        with pytest.raises(ValueError, match="Could not determine model type"):
            validator.load_model()
    
    @patch('src.f1_strategy_optimizer.model_validation.F1StrategyEnv')
    def test_validate_model(self, mock_env_class, validator):
        """Test model validation process."""
        # Setup mock environment
        mock_env = Mock()
        mock_env.reset.return_value = (np.zeros(18), {})
        mock_env.step.return_value = (
            np.zeros(18),  # next_obs
            100.0,  # reward
            True,  # terminated
            False,  # truncated
            {'final_position': 5, 'current_lap': 50, 'tire_wear': 0.8}  # info
        )
        mock_env_class.return_value = mock_env
        
        # Run validation
        results = validator.validate_model(
            n_episodes=10,
            weather_conditions=['dry'],
            starting_positions=[10]
        )
        
        # Check results structure
        assert 'overall' in results
        assert 'by_weather' in results
        assert 'strategy_analysis' in results
        assert 'performance_metrics' in results
        
        # Check metrics calculation
        assert results['overall']['mean_reward'] == 100.0
        assert results['overall']['mean_position'] == 5.0
        assert results['by_weather']['dry']['mean_reward'] == 100.0
    
    def test_analyze_strategies(self, validator):
        """Test strategy analysis."""
        strategies = [
            [{'lap': 20, 'tire_choice': 0, 'tire_wear': 0.7}],
            [{'lap': 18, 'tire_choice': 1, 'tire_wear': 0.6}, 
             {'lap': 40, 'tire_choice': 2, 'tire_wear': 0.8}],
            []
        ]
        
        analysis = validator._analyze_strategies(strategies)
        
        assert analysis['avg_pit_stops'] == pytest.approx(1.0, rel=0.1)
        assert analysis['avg_pit_lap'] == pytest.approx(26.0, rel=0.1)
        assert 'tire_preference' in analysis
    
    def test_calculate_performance_metrics(self, validator):
        """Test performance metrics calculation."""
        rewards = [100, 200, -50, 300, 150]
        positions = [1, 3, 5, 1, 2]
        
        metrics = validator._calculate_performance_metrics(rewards, positions)
        
        assert 'sharpe_ratio' in metrics
        assert 'sortino_ratio' in metrics
        assert metrics['max_reward'] == 300
        assert metrics['min_reward'] == -50
        assert metrics['longest_win_streak'] == 1
    
    @patch('src.f1_strategy_optimizer.model_validation.F1StrategyEnv')
    def test_compare_with_baselines(self, mock_env_class, validator):
        """Test baseline comparison."""
        validator.validation_results = {
            'overall': {'mean_reward': 500.0}
        }
        
        mock_env = Mock()
        mock_env.reset.return_value = (np.zeros(18), {})
        mock_env.step.return_value = (
            np.zeros(18), 200.0, True, False,
            {'final_position': 8, 'current_lap': 50}
        )
        mock_env_class.return_value = mock_env
        
        results = validator.compare_with_baselines(['conservative_2stop'])
        
        assert 'model' in results
        assert 'baselines' in results
        assert 'conservative_2stop' in results['baselines']
        assert 'relative_performance' in results['baselines']['conservative_2stop']
    
    def test_generate_html_report(self, validator):
        """Test HTML report generation."""
        validator.validation_results = {
            'overall': {
                'mean_reward': 500.0,
                'mean_position': 5.0,
                'win_rate': 0.1
            },
            'by_weather': {
                'dry': {
                    'mean_reward': 600.0,
                    'mean_position': 4.0,
                    'win_rate': 0.15,
                    'podium_rate': 0.4,
                    'dnf_rate': 0.05
                }
            },
            'strategy_analysis': {
                'avg_pit_stops': 2.0,
                'tire_preference': {'soft': 0.3, 'medium': 0.5, 'hard': 0.2}
            },
            'performance_metrics': {
                'sharpe_ratio': 1.5,
                'max_reward': 1000.0
            }
        }
        
        html = validator._generate_html_report()
        
        assert 'F1 Strategy Model Validation Report' in html
        assert 'silverstone' in html
        assert '500' in html  # mean_reward
        assert 'Overall Performance' in html
        assert 'Performance by Weather Condition' in html
    
    def test_save_validation_results_json(self, validator):
        """Test saving validation results as JSON."""
        validator.validation_results = {'test': 'data'}
        
        with tempfile.TemporaryDirectory() as tmpdir:
            # Patch config.results_dir
            with patch('src.f1_strategy_optimizer.model_validation.config') as mock_config:
                mock_config.results_dir = Path(tmpdir)
                
                output_path = validator.save_validation_results(format='json')
                
                assert output_path.endswith('.json')
                assert Path(output_path).exists()
                
                with open(output_path, 'r') as f:
                    loaded = json.load(f)
                assert loaded == {'test': 'data'}
    
    def test_save_validation_results_invalid_format(self, validator):
        """Test saving with invalid format raises error."""
        validator.validation_results = {'test': 'data'}
        
        with pytest.raises(ValueError, match="Unsupported format"):
            validator.save_validation_results(format='invalid')


class TestCrossValidation:
    """Test suite for CrossValidation class."""
    
    @pytest.fixture
    def cross_validator(self):
        """Create a cross-validation instance."""
        return CrossValidation("silverstone", n_folds=3)
    
    def test_cross_validation_initialization(self):
        """Test cross-validation initialization."""
        cv = CrossValidation("monaco", n_folds=5)
        assert cv.circuit == "monaco"
        assert cv.n_folds == 5
        assert cv.fold_results == []
    
    @patch('src.f1_strategy_optimizer.model_validation.F1StrategyEnv')
    @patch('src.f1_strategy_optimizer.model_validation.PPO')
    def test_run_cross_validation(self, mock_ppo_class, mock_env_class, cross_validator):
        """Test running cross-validation."""
        # Setup mocks
        mock_env = Mock()
        mock_env.seed = Mock()
        mock_env.reset = Mock(return_value=(np.zeros(18), {}))
        mock_env.step = Mock(return_value=(
            np.zeros(18), 100.0, True, False,
            {'final_position': 5}
        ))
        mock_env.close = Mock()
        mock_env_class.return_value = mock_env
        
        mock_model = Mock()
        mock_model.learn = Mock()
        mock_model.predict = Mock(return_value=([0, 1, 5], None))
        mock_ppo_class.return_value = mock_model
        
        # Run cross-validation
        results = cross_validator.run_cross_validation(
            algorithm="PPO",
            training_timesteps=1000
        )
        
        # Check that models were trained for each fold
        assert mock_ppo_class.call_count == 3
        assert mock_model.learn.call_count == 3
        
        # Check results structure
        assert 'mean_metrics' in results
        assert 'std_metrics' in results
        assert 'fold_details' in results
        assert len(results['fold_details']) == 3
    
    def test_aggregate_fold_results(self, cross_validator):
        """Test aggregating results across folds."""
        cross_validator.fold_results = [
            {'overall': {'mean_reward': 100.0, 'win_rate': 0.1}},
            {'overall': {'mean_reward': 200.0, 'win_rate': 0.2}},
            {'overall': {'mean_reward': 150.0, 'win_rate': 0.15}}
        ]
        
        aggregated = cross_validator._aggregate_fold_results()
        
        assert aggregated['mean_metrics']['mean_reward'] == pytest.approx(150.0)
        assert aggregated['mean_metrics']['win_rate'] == pytest.approx(0.15)
        assert aggregated['std_metrics']['mean_reward'] > 0
        assert len(aggregated['fold_details']) == 3


class TestHyperparameterOptimizer:
    """Test suite for HyperparameterOptimizer class."""
    
    @pytest.fixture
    def optimizer(self):
        """Create an optimizer instance."""
        return HyperparameterOptimizer(
            circuit="silverstone",
            algorithm="PPO",
            n_trials=5,
            n_evaluations=2
        )
    
    def test_optimizer_initialization(self):
        """Test optimizer initialization."""
        opt = HyperparameterOptimizer(
            circuit="monaco",
            algorithm="A2C",
            n_trials=10
        )
        assert opt.circuit == "monaco"
        assert opt.algorithm == "A2C"
        assert opt.n_trials == 10
        assert opt.best_params is None
        assert opt.best_value == -float('inf')
    
    def test_get_hyperparameter_space_ppo(self, optimizer):
        """Test PPO hyperparameter space definition."""
        trial = Mock()
        trial.suggest_float = Mock(return_value=0.001)
        trial.suggest_categorical = Mock(return_value=128)
        trial.suggest_int = Mock(return_value=10)
        
        params = optimizer.get_hyperparameter_space(trial)
        
        assert 'learning_rate' in params
        assert 'n_steps' in params
        assert 'batch_size' in params
        assert 'n_epochs' in params
        assert 'gamma' in params
    
    def test_get_hyperparameter_space_invalid(self):
        """Test invalid algorithm raises error."""
        opt = HyperparameterOptimizer(
            circuit="silverstone",
            algorithm="INVALID"
        )
        trial = Mock()
        
        with pytest.raises(ValueError, match="Unsupported algorithm"):
            opt.get_hyperparameter_space(trial)
    
    @patch('src.f1_strategy_optimizer.hyperparameter_tuning.PPO')
    def test_create_model(self, mock_ppo_class, optimizer):
        """Test model creation with hyperparameters."""
        mock_env = Mock()
        hyperparameters = {
            'learning_rate': 0.001,
            'n_steps': 128,
            'batch_size': 64
        }
        
        model = optimizer.create_model(hyperparameters, mock_env)
        
        mock_ppo_class.assert_called_once()
        call_kwargs = mock_ppo_class.call_args[1]
        assert call_kwargs['learning_rate'] == 0.001
        assert call_kwargs['n_steps'] == 128
        assert call_kwargs['batch_size'] == 64


class TestAutoML:
    """Test suite for AutoML class."""
    
    @pytest.fixture
    def automl(self):
        """Create an AutoML instance."""
        return AutoML("silverstone")
    
    def test_automl_initialization(self):
        """Test AutoML initialization."""
        automl = AutoML("monaco")
        assert automl.circuit == "monaco"
        assert automl.algorithms == ["PPO", "A2C"]
        assert automl.results == {}
    
    @patch('src.f1_strategy_optimizer.hyperparameter_tuning.HyperparameterOptimizer')
    def test_run_automl(self, mock_optimizer_class, automl):
        """Test running AutoML."""
        # Setup mock optimizer
        mock_optimizer = Mock()
        mock_optimizer.optimize = Mock(return_value={'lr': 0.001})
        mock_optimizer.best_value = 500.0
        mock_optimizer_class.return_value = mock_optimizer
        
        # Run AutoML
        with patch.object(automl, 'save_automl_results'):
            best_config = automl.run_automl(n_trials_per_algorithm=10)
        
        # Check that optimization ran for each algorithm
        assert mock_optimizer_class.call_count == 2
        assert mock_optimizer.optimize.call_count == 2
        
        # Check best config structure
        assert 'algorithm' in best_config
        assert 'params' in best_config
        assert 'value' in best_config
        assert best_config['value'] == 500.0
    
    def test_save_automl_results(self, automl):
        """Test saving AutoML results."""
        automl.results = {
            'PPO': {'best_params': {'lr': 0.001}, 'best_value': 500},
            'A2C': {'best_params': {'lr': 0.002}, 'best_value': 400}
        }
        
        best_config = {
            'algorithm': 'PPO',
            'params': {'lr': 0.001},
            'value': 500
        }
        
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch('src.f1_strategy_optimizer.hyperparameter_tuning.config') as mock_config:
                mock_config.results_dir = Path(tmpdir)
                
                automl.save_automl_results(best_config)
                
                # Check that file was created
                files = list(Path(tmpdir).glob('automl_results_*.json'))
                assert len(files) == 1
                
                # Check content
                with open(files[0], 'r') as f:
                    saved = json.load(f)
                assert saved['circuit'] == 'silverstone'
                assert saved['best_config'] == best_config


class TestIntegration:
    """Integration tests for the complete validation pipeline."""
    
    @patch('src.f1_strategy_optimizer.model_validation.F1StrategyEnv')
    @patch('src.f1_strategy_optimizer.model_validation.PPO')
    def test_full_validation_pipeline(self, mock_ppo_class, mock_env_class):
        """Test complete validation pipeline."""
        # Setup mocks
        mock_env = Mock()
        mock_env.reset = Mock(return_value=(np.zeros(18), {}))
        mock_env.step = Mock(return_value=(
            np.zeros(18), 100.0, True, False,
            {'final_position': 5, 'current_lap': 50}
        ))
        mock_env.close = Mock()
        mock_env_class.return_value = mock_env
        
        mock_model = Mock()
        mock_model.predict = Mock(return_value=([0, 1, 5], None))
        mock_ppo_class.load.return_value = mock_model
        
        # Create validator
        validator = ModelValidator("model_PPO_test.zip", "silverstone")
        
        # Load model
        validator.load_model()
        
        # Run validation
        results = validator.validate_model(
            n_episodes=10,
            weather_conditions=['dry'],
            starting_positions=[10]
        )
        
        # Compare with baselines
        comparison = validator.compare_with_baselines(['conservative_2stop'])
        
        # Generate report
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch('src.f1_strategy_optimizer.model_validation.config') as mock_config:
                mock_config.results_dir = Path(tmpdir)
                
                report_path = validator.generate_validation_report()
                
                assert Path(report_path).exists()
                assert report_path.endswith('.html')
        
        # Check results
        assert results['overall']['mean_reward'] == 100.0
        assert 'conservative_2stop' in comparison['baselines']


# Performance tests
class TestPerformance:
    """Performance and load tests."""
    
    @pytest.mark.slow
    def test_validation_performance(self):
        """Test validation performance with realistic load."""
        # This test would be marked as slow and run separately
        pass
    
    @pytest.mark.slow
    def test_hyperparameter_optimization_performance(self):
        """Test hyperparameter optimization performance."""
        # This test would be marked as slow and run separately
        pass
