"""
Advanced Hyperparameter Tuning for F1 Strategy Optimizer.

This module provides sophisticated hyperparameter optimization using Optuna
with MLflow experiment tracking and advanced search strategies.
"""

import logging
from typing import Dict, Any, Optional, Tuple, List
import numpy as np
import optuna
from optuna.samplers import TPESampler, CmaEsSampler
from optuna.pruners import MedianPruner, HyperbandPruner
import mlflow
import mlflow.sklearn
from stable_baselines3 import PPO, A2C, SAC, TD3
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv
import json
from pathlib import Path
from datetime import datetime

from .f1_env import F1StrategyEnv
from .config import config
from .utils.logger import setup_logger

logger = setup_logger(__name__)


class HyperparameterOptimizer:
    """Advanced hyperparameter optimization with experiment tracking."""
    
    def __init__(self, 
                 circuit: str,
                 algorithm: str = "PPO",
                 n_trials: int = 100,
                 n_startup_trials: int = 10,
                 n_evaluations: int = 20,
                 tracking_uri: str = "sqlite:///mlflow.db"):
        """
        Initialize hyperparameter optimizer.
        
        Args:
            circuit: Circuit for training
            algorithm: RL algorithm to optimize
            n_trials: Number of optimization trials
            n_startup_trials: Number of random trials before optimization
            n_evaluations: Number of episodes for evaluation
            tracking_uri: MLflow tracking server URI
        """
        self.circuit = circuit
        self.algorithm = algorithm
        self.n_trials = n_trials
        self.n_startup_trials = n_startup_trials
        self.n_evaluations = n_evaluations
        
        # Setup MLflow
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(f"f1_optimizer_{algorithm}_{circuit}")
        
        # Best parameters storage
        self.best_params = None
        self.best_value = -float('inf')
        
    def get_hyperparameter_space(self, trial: optuna.Trial) -> Dict[str, Any]:
        """
        Define hyperparameter search space for each algorithm.
        
        Args:
            trial: Optuna trial object
            
        Returns:
            Dictionary of hyperparameters
        """
        if self.algorithm == "PPO":
            return {
                'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-2, log=True),
                'n_steps': trial.suggest_categorical('n_steps', [128, 256, 512, 1024, 2048]),
                'batch_size': trial.suggest_categorical('batch_size', [16, 32, 64, 128, 256]),
                'n_epochs': trial.suggest_int('n_epochs', 3, 30),
                'gamma': trial.suggest_float('gamma', 0.9, 0.999),
                'gae_lambda': trial.suggest_float('gae_lambda', 0.8, 0.99),
                'clip_range': trial.suggest_float('clip_range', 0.1, 0.4),
                'ent_coef': trial.suggest_float('ent_coef', 0.0, 0.1),
                'vf_coef': trial.suggest_float('vf_coef', 0.1, 1.0),
                'max_grad_norm': trial.suggest_float('max_grad_norm', 0.3, 1.0),
            }
        
        elif self.algorithm == "A2C":
            return {
                'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-2, log=True),
                'n_steps': trial.suggest_categorical('n_steps', [5, 10, 20, 40, 80]),
                'gamma': trial.suggest_float('gamma', 0.9, 0.999),
                'gae_lambda': trial.suggest_float('gae_lambda', 0.8, 0.99),
                'ent_coef': trial.suggest_float('ent_coef', 0.0, 0.1),
                'vf_coef': trial.suggest_float('vf_coef', 0.1, 1.0),
                'max_grad_norm': trial.suggest_float('max_grad_norm', 0.3, 1.0),
                'use_rms_prop': trial.suggest_categorical('use_rms_prop', [True, False]),
                'rms_prop_eps': trial.suggest_float('rms_prop_eps', 1e-6, 1e-4, log=True),
                'normalize_advantage': trial.suggest_categorical('normalize_advantage', [True, False]),
            }
        
        elif self.algorithm == "SAC":
            return {
                'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-2, log=True),
                'buffer_size': trial.suggest_categorical('buffer_size', [50000, 100000, 200000, 500000, 1000000]),
                'learning_starts': trial.suggest_int('learning_starts', 1000, 20000),
                'batch_size': trial.suggest_categorical('batch_size', [64, 128, 256, 512]),
                'tau': trial.suggest_float('tau', 0.001, 0.1),
                'gamma': trial.suggest_float('gamma', 0.9, 0.999),
                'ent_coef': trial.suggest_categorical('ent_coef', ['auto', 0.01, 0.05, 0.1, 0.2]),
                'target_entropy': trial.suggest_categorical('target_entropy', ['auto', -2, -1, 0]),
                'use_sde': trial.suggest_categorical('use_sde', [True, False]),
            }
        
        elif self.algorithm == "TD3":
            return {
                'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-2, log=True),
                'buffer_size': trial.suggest_categorical('buffer_size', [50000, 100000, 200000, 500000, 1000000]),
                'learning_starts': trial.suggest_int('learning_starts', 1000, 20000),
                'batch_size': trial.suggest_categorical('batch_size', [64, 128, 256, 512]),
                'tau': trial.suggest_float('tau', 0.001, 0.1),
                'gamma': trial.suggest_float('gamma', 0.9, 0.999),
                'policy_delay': trial.suggest_int('policy_delay', 1, 5),
                'target_policy_noise': trial.suggest_float('target_policy_noise', 0.05, 0.5),
                'target_noise_clip': trial.suggest_float('target_noise_clip', 0.1, 1.0),
            }
        
        else:
            raise ValueError(f"Unsupported algorithm: {self.algorithm}")
    
    def create_model(self, hyperparameters: Dict[str, Any], env) -> Any:
        """
        Create model with given hyperparameters.
        
        Args:
            hyperparameters: Model hyperparameters
            env: Training environment
            
        Returns:
            Initialized model
        """
        algorithm_class = {
            "PPO": PPO,
            "A2C": A2C,
            "SAC": SAC,
            "TD3": TD3
        }[self.algorithm]
        
        # Special handling for SAC/TD3 which need different policy
        if self.algorithm in ["SAC", "TD3"]:
            policy = "MlpPolicy"
        else:
            policy = "MlpPolicy"
        
        return algorithm_class(
            policy,
            env,
            verbose=0,
            tensorboard_log=str(config.model_paths['tensorboard_dir']),
            device='auto',
            seed=42,
            **hyperparameters
        )
    
    def objective(self, trial: optuna.Trial) -> float:
        """
        Objective function for hyperparameter optimization.
        
        Args:
            trial: Optuna trial
            
        Returns:
            Objective value (mean reward)
        """
        # Get hyperparameters
        hyperparameters = self.get_hyperparameter_space(trial)
        
        # Start MLflow run
        with mlflow.start_run(nested=True):
            # Log hyperparameters
            mlflow.log_params(hyperparameters)
            mlflow.log_param("circuit", self.circuit)
            mlflow.log_param("algorithm", self.algorithm)
            
            try:
                # Create environment
                env = DummyVecEnv([lambda: F1StrategyEnv(circuit=self.circuit) for _ in range(4)])
                eval_env = F1StrategyEnv(circuit=self.circuit)
                
                # Create model
                model = self.create_model(hyperparameters, env)
                
                # Train for a shorter period for optimization
                training_timesteps = 50000  # Reduced for faster optimization
                model.learn(total_timesteps=training_timesteps)
                
                # Evaluate model
                rewards = []
                positions = []
                for _ in range(self.n_evaluations):
                    obs, _ = eval_env.reset()
                    done = False
                    episode_reward = 0
                    
                    while not done:
                        action, _ = model.predict(obs, deterministic=True)
                        obs, reward, terminated, truncated, info = eval_env.step(action)
                        done = terminated or truncated
                        episode_reward += reward
                    
                    rewards.append(episode_reward)
                    positions.append(info.get('final_position', 20))
                
                mean_reward = np.mean(rewards)
                std_reward = np.std(rewards)
                mean_position = np.mean(positions)
                win_rate = sum(1 for p in positions if p == 1) / len(positions)
                podium_rate = sum(1 for p in positions if p <= 3) / len(positions)
                points_rate = sum(1 for p in positions if p <= 10) / len(positions)
                
                # Log metrics
                mlflow.log_metrics({
                    "mean_reward": mean_reward,
                    "std_reward": std_reward,
                    "mean_position": mean_position,
                    "win_rate": win_rate,
                    "podium_rate": podium_rate,
                    "points_rate": points_rate,
                })
                
                # Report intermediate value for pruning
                trial.report(mean_reward, training_timesteps)
                
                # Check if trial should be pruned
                if trial.should_prune():
                    raise optuna.TrialPruned()
                
                # Update best parameters if this is the best trial
                if mean_reward > self.best_value:
                    self.best_value = mean_reward
                    self.best_params = hyperparameters
                    
                    # Save best model
                    model_path = config.models_dir / f"best_{self.algorithm}_{self.circuit}.zip"
                    model.save(str(model_path))
                    mlflow.log_artifact(str(model_path))
                
                return mean_reward
                
            except Exception as e:
                logger.error(f"Trial failed: {e}")
                mlflow.log_metric("failed", 1)
                return -float('inf')
            
            finally:
                # Cleanup
                env.close()
                if 'eval_env' in locals():
                    eval_env.close()
    
    def optimize(self) -> Dict[str, Any]:
        """
        Run hyperparameter optimization.
        
        Returns:
            Best hyperparameters found
        """
        # Create study with advanced settings
        sampler = TPESampler(
            n_startup_trials=self.n_startup_trials,
            n_ei_candidates=24,
            seed=42
        )
        
        pruner = HyperbandPruner(
            min_resource=10000,
            max_resource=50000,
            reduction_factor=3
        )
        
        study = optuna.create_study(
            study_name=f"{self.algorithm}_{self.circuit}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            direction='maximize',
            sampler=sampler,
            pruner=pruner,
            storage=f"sqlite:///optuna_{self.circuit}.db",
            load_if_exists=True
        )
        
        # Add callbacks for progress tracking
        def callback(study, trial):
            logger.info(f"Trial {trial.number}: {trial.value}")
            if trial.number % 10 == 0:
                self.save_intermediate_results(study)
        
        # Run optimization
        study.optimize(
            self.objective,
            n_trials=self.n_trials,
            callbacks=[callback],
            n_jobs=1,  # Single job to avoid environment conflicts
            show_progress_bar=True
        )
        
        # Save results
        self.save_optimization_results(study)
        
        return study.best_params
    
    def save_intermediate_results(self, study: optuna.Study):
        """Save intermediate optimization results."""
        results = {
            "best_params": study.best_params,
            "best_value": study.best_value,
            "n_trials": len(study.trials),
            "circuit": self.circuit,
            "algorithm": self.algorithm,
        }
        
        results_path = config.results_dir / f"optuna_intermediate_{self.algorithm}_{self.circuit}.json"
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
    
    def save_optimization_results(self, study: optuna.Study):
        """
        Save optimization results and visualizations.
        
        Args:
            study: Completed Optuna study
        """
        # Save best parameters
        best_params_path = config.models_dir / f"best_params_{self.algorithm}_{self.circuit}.json"
        with open(best_params_path, 'w') as f:
            json.dump(study.best_params, f, indent=2)
        
        # Create visualization plots
        import optuna.visualization as vis
        import plotly.graph_objects as go
        
        # Optimization history
        fig_history = vis.plot_optimization_history(study)
        fig_history.write_html(str(config.results_dir / f"optimization_history_{self.algorithm}_{self.circuit}.html"))
        
        # Parameter importance
        try:
            fig_importance = vis.plot_param_importances(study)
            fig_importance.write_html(str(config.results_dir / f"param_importance_{self.algorithm}_{self.circuit}.html"))
        except:
            logger.warning("Could not generate parameter importance plot")
        
        # Parallel coordinate plot
        fig_parallel = vis.plot_parallel_coordinate(study)
        fig_parallel.write_html(str(config.results_dir / f"parallel_coordinate_{self.algorithm}_{self.circuit}.html"))
        
        # Save study summary
        summary = {
            "best_params": study.best_params,
            "best_value": study.best_value,
            "n_trials": len(study.trials),
            "n_pruned": len([t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]),
            "circuit": self.circuit,
            "algorithm": self.algorithm,
            "datetime": datetime.now().isoformat(),
        }
        
        summary_path = config.results_dir / f"optimization_summary_{self.algorithm}_{self.circuit}.json"
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        logger.info(f"Optimization completed. Best value: {study.best_value}")
        logger.info(f"Best parameters: {study.best_params}")


class AutoML:
    """Automated machine learning for F1 strategy optimization."""
    
    def __init__(self, circuit: str):
        """
        Initialize AutoML system.
        
        Args:
            circuit: Circuit for optimization
        """
        self.circuit = circuit
        self.algorithms = ["PPO", "A2C"]  # SAC and TD3 need continuous action space
        self.results = {}
        
    def run_automl(self, n_trials_per_algorithm: int = 50) -> Dict[str, Any]:
        """
        Run AutoML across multiple algorithms.
        
        Args:
            n_trials_per_algorithm: Number of trials per algorithm
            
        Returns:
            Best configuration found
        """
        logger.info(f"Starting AutoML for circuit: {self.circuit}")
        
        best_overall_value = -float('inf')
        best_overall_config = None
        
        for algorithm in self.algorithms:
            logger.info(f"Optimizing {algorithm}...")
            
            optimizer = HyperparameterOptimizer(
                circuit=self.circuit,
                algorithm=algorithm,
                n_trials=n_trials_per_algorithm
            )
            
            best_params = optimizer.optimize()
            
            self.results[algorithm] = {
                "best_params": best_params,
                "best_value": optimizer.best_value
            }
            
            if optimizer.best_value > best_overall_value:
                best_overall_value = optimizer.best_value
                best_overall_config = {
                    "algorithm": algorithm,
                    "params": best_params,
                    "value": optimizer.best_value
                }
        
        # Save AutoML results
        self.save_automl_results(best_overall_config)
        
        return best_overall_config
    
    def save_automl_results(self, best_config: Dict[str, Any]):
        """Save AutoML results."""
        results = {
            "circuit": self.circuit,
            "best_config": best_config,
            "algorithm_results": self.results,
            "datetime": datetime.now().isoformat()
        }
        
        results_path = config.results_dir / f"automl_results_{self.circuit}.json"
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"AutoML completed. Best algorithm: {best_config['algorithm']}")
        logger.info(f"Best value: {best_config['value']}")
