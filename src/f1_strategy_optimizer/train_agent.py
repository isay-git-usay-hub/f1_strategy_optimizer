"""
F1 Agent Trainer Module

This module provides the training functionality for F1 strategy optimization
using reinforcement learning algorithms.
"""

import logging
from typing import Tuple, Dict, Any, Optional
from pathlib import Path
import pickle
import numpy as np

from stable_baselines3 import PPO, A2C, SAC, TD3
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback, CallbackList

# Use relative imports to avoid circular dependencies
from .f1_env import F1StrategyEnv
from .utils.logger import setup_logger

logger = setup_logger(__name__)

# Import new ML modules
try:
    from .ml.advanced_rl_algorithms import (
        PPGAgent, IMPALAAgent, R2D2Agent, DreamerV3Agent,
        DecisionTransformerAgent, OfflineRLSuite
    )
    from .ml.multi_agent_rl import F1MultiAgentSystem
    from .ml.hierarchical_rl import HierarchicalF1Agent
    from .ml.transformer_models import F1RaceTransformer
    from .ml.graph_neural_networks import F1GraphNeuralNetwork
    from .ml.physics_informed_nn import PhysicsInformedF1Network, HybridPhysicsNeuralF1
    from .ml.explainable_ai import F1ExplainableAI
    from .ml.advanced_ensemble import F1AdvancedEnsemble, MixtureOfExperts
    ADVANCED_ML_AVAILABLE = True
except ImportError as e:
    logger.warning(f"Advanced ML modules not available: {e}")
    ADVANCED_ML_AVAILABLE = False


class F1AgentTrainer:
    """Trainer class for F1 strategy optimization agents."""

    def __init__(self, circuit: str, config_obj: Any):
        """
        Initialize the F1 agent trainer.

        Args:
            circuit: Circuit name for training
            config_obj: Configuration object
        """
        self.circuit = circuit
        self.config = config_obj
        self.env = None
        self.model = None
        self.progress_callback = None

    def set_progress_callback(self, callback):
        """
        Set a callback function to report training progress.
        
        Args:
            callback: Function that takes (progress_percent, message) as arguments
        """
        self.progress_callback = callback

    def _report_progress(self, progress: float, message: str = ""):
        """Report training progress through callback if set."""
        if self.progress_callback:
            try:
                self.progress_callback(progress, message)
            except Exception as e:
                logger.warning(f"Failed to report progress: {e}")

    def create_environment(self, n_envs: int = 1, use_subproc: bool = False) -> Any:
        """
        Create and configure the F1 strategy environment.

        Args:
            n_envs: Number of parallel environments
            use_subproc: Whether to use subprocess environments

        Returns:
            Configured F1 strategy environment
        """
        logger.info(f"Creating F1 environment for circuit: {self.circuit} with {n_envs} environments")
        
        if n_envs > 1:
            if use_subproc:
                # Create subprocess environments for better performance
                env = SubprocVecEnv([lambda: F1StrategyEnv(circuit=self.circuit) for _ in range(n_envs)])
            else:
                # Create dummy vectorized environments
                env = DummyVecEnv([lambda: F1StrategyEnv(circuit=self.circuit) for _ in range(n_envs)])
        else:
            # Single environment
            env = F1StrategyEnv(circuit=self.circuit)
            env = Monitor(env)
        
        return env

    def initialize_model(self, algorithm: str = "PPO", env=None, hyperparameters: Dict[str, Any] = None, use_advanced: bool = False) -> Any:
        """
        Initialize the RL model with enhanced configurations.

        Args:
            algorithm: RL algorithm to use ("PPO", "A2C", "SAC", "TD3")
            env: Environment to train on
            hyperparameters: Optional dictionary of hyperparameters to override defaults

        Returns:
            Initialized RL model
        """
        logger.info(f"Initializing {algorithm} model with enhanced configurations")
        
        # Check if we should use advanced ML modules
        if use_advanced and ADVANCED_ML_AVAILABLE:
            return self._initialize_advanced_model(algorithm, env, hyperparameters)
        
        # Get training parameters from config
        training_params = self.config.training.copy()
        
        # Override with user-provided hyperparameters if provided
        if hyperparameters:
            training_params.update(hyperparameters)
            logger.info(f"Using custom hyperparameters: {hyperparameters}")
        
        if algorithm == "PPO":
            # Enhanced PPO with better hyperparameters
            model = PPO(
                "MlpPolicy",
                env,
                verbose=1,
                learning_rate=training_params['learning_rate'],
                n_steps=training_params['n_steps'],
                batch_size=training_params['batch_size'],
                n_epochs=training_params['n_epochs'],
                gamma=training_params['gamma'],
                gae_lambda=training_params['gae_lambda'],
                clip_range=training_params['clip_range'],
                ent_coef=training_params['ent_coef'],
                vf_coef=training_params['vf_coef'],
                max_grad_norm=training_params['max_grad_norm'],
                tensorboard_log=str(self.config.model_paths['tensorboard_dir']),
                device=training_params['device'],
                seed=training_params['seed']
            )
        elif algorithm == "A2C":
            # Enhanced A2C with better hyperparameters
            model = A2C(
                "MlpPolicy",
                env,
                verbose=1,
                learning_rate=training_params['learning_rate'],
                n_steps=training_params['n_steps'],
                gamma=training_params['gamma'],
                gae_lambda=training_params['gae_lambda'],
                ent_coef=training_params['ent_coef'],
                vf_coef=training_params['vf_coef'],
                max_grad_norm=training_params['max_grad_norm'],
                tensorboard_log=str(self.config.model_paths['tensorboard_dir']),
                device=training_params['device'],
                seed=training_params['seed']
            )
        elif algorithm == "SAC":
            # Soft Actor-Critic for continuous action spaces (if needed)
            from stable_baselines3.sac import MlpPolicy as SACPolicy
            model = SAC(
                SACPolicy,
                env,
                verbose=1,
                learning_rate=training_params['learning_rate'],
                buffer_size=1000000,
                learning_starts=10000,
                batch_size=256,
                tau=0.005,
                gamma=training_params['gamma'],
                ent_coef="auto",
                tensorboard_log=str(self.config.model_paths['tensorboard_dir']),
                device=training_params['device'],
                seed=training_params['seed']
            )
        elif algorithm == "TD3":
            # Twin Delayed Deep Deterministic Policy Gradient
            from stable_baselines3.td3 import MlpPolicy as TD3Policy
            model = TD3(
                TD3Policy,
                env,
                verbose=1,
                learning_rate=training_params['learning_rate'],
                buffer_size=1000000,
                learning_starts=10000,
                batch_size=256,
                tau=0.005,
                gamma=training_params['gamma'],
                tensorboard_log=str(self.config.model_paths['tensorboard_dir']),
                device=training_params['device'],
                seed=training_params['seed']
            )
        else:
            raise ValueError(f"Unsupported algorithm: {algorithm}")
            
        return model
    
    def _initialize_advanced_model(self, algorithm: str, env, hyperparameters: Dict[str, Any] = None) -> Any:
        """
        Initialize advanced ML models from new modules.
        
        Args:
            algorithm: Advanced algorithm name
            env: Environment to train on
            hyperparameters: Optional hyperparameters
            
        Returns:
            Initialized advanced model
        """
        logger.info(f"Initializing advanced {algorithm} model")
        
        # Get state and action dimensions from environment
        if hasattr(env, 'observation_space'):
            obs_space = env.observation_space
            act_space = env.action_space
            state_dim = obs_space.shape[0]
            action_dim = act_space.n if hasattr(act_space, 'n') else act_space.shape[0]
        else:
            # Vectorized environment
            obs_space = env.observation_space
            act_space = env.action_space
            state_dim = obs_space.shape[0]
            action_dim = act_space.n if hasattr(act_space, 'n') else act_space.shape[0]
        
        # Initialize based on algorithm type
        if algorithm == "PPG":
            return PPGAgent(state_dim=state_dim, action_dim=action_dim)
        
        elif algorithm == "IMPALA":
            return IMPALAAgent(state_dim=state_dim, action_dim=action_dim)
        
        elif algorithm == "R2D2":
            return R2D2Agent(state_dim=state_dim, action_dim=action_dim)
        
        elif algorithm == "DreamerV3":
            return DreamerV3Agent(state_dim=state_dim, action_dim=action_dim)
        
        elif algorithm == "DecisionTransformer":
            return DecisionTransformerAgent(
                state_dim=state_dim,
                action_dim=action_dim,
                seq_length=100
            )
        
        elif algorithm == "MultiAgent":
            return F1MultiAgentSystem(
                num_agents=20,  # F1 grid size
                state_dim=state_dim,
                action_dim=action_dim,
                algorithm="qmix"
            )
        
        elif algorithm == "Hierarchical":
            return HierarchicalF1Agent(
                state_dim=state_dim,
                action_dim=action_dim,
                num_options=10
            )
        
        elif algorithm == "Transformer":
            return F1RaceTransformer(
                state_dim=state_dim,
                action_dim=action_dim,
                seq_length=100
            )
        
        elif algorithm == "GNN":
            return F1GraphNeuralNetwork(
                node_features=state_dim,
                edge_features=10,
                hidden_dim=256,
                action_dim=action_dim
            )
        
        elif algorithm == "PhysicsInformed":
            return PhysicsInformedF1Network(
                state_dim=state_dim,
                action_dim=action_dim,
                physics_weight=0.3
            )
        
        elif algorithm == "HybridPhysics":
            return HybridPhysicsNeuralF1(
                state_dim=state_dim,
                action_dim=action_dim
            )
        
        elif algorithm == "MixtureOfExperts":
            return MixtureOfExperts(
                input_dim=state_dim,
                output_dim=action_dim,
                num_experts=8
            )
        
        elif algorithm == "AdvancedEnsemble":
            from .ml.advanced_ensemble import EnsembleConfig
            return F1AdvancedEnsemble(
                input_dim=state_dim,
                output_dim=action_dim,
                config=EnsembleConfig()
            )
        
        else:
            # Fall back to standard algorithms
            logger.warning(f"Unknown advanced algorithm {algorithm}, falling back to PPO")
            return self.initialize_model("PPO", env, hyperparameters, use_advanced=False)

    def train(self, algorithm: str = "PPO", total_timesteps: Optional[int] = None, 
              hyperparameters: Dict[str, Any] = None, use_advanced: bool = False) -> Tuple[Any, Dict[str, Any]]:
        """
        Train the F1 strategy agent with enhanced features.

        Args:
            algorithm: RL algorithm to use
            total_timesteps: Number of training timesteps (uses config default if None)
            hyperparameters: Optional dictionary of hyperparameters to override defaults

        Returns:
            Tuple of (trained_model, training_stats)
        """
        logger.info(f"Starting enhanced training with {algorithm} for {self.circuit}")
        
        # Report initial progress
        self._report_progress(0, "Initializing training environment")
        
        # Use config value if not specified
        if total_timesteps is None:
            total_timesteps = self.config.training['total_timesteps']
            
        # Create environment with multiple parallel instances for better training
        n_envs = self.config.training.get('n_envs', 4)
        self.env = self.create_environment(n_envs=n_envs, use_subproc=True)
        
        # Initialize model with optional hyperparameters
        self.model = self.initialize_model(algorithm, self.env, hyperparameters, use_advanced)
        
        # Set up evaluation callback with a directory path instead of file path
        eval_env = self.create_environment(n_envs=1)  # Single env for evaluation
        eval_callback = EvalCallback(
            eval_env,
            best_model_save_path=str(self.config.model_paths['best_model'].parent / "best_model_checkpoints"),
            log_path=str(self.config.logs_dir),
            eval_freq=self.config.training['eval_freq'],
            deterministic=True,
            render=False,
            verbose=1
        )
        
        # Report progress before training starts
        self._report_progress(10, "Starting model training")
        
        # Custom callback to report progress during training
        class ProgressCallback(BaseCallback):
            def __init__(self, trainer, total_timesteps, verbose=0):
                super(ProgressCallback, self).__init__(verbose)
                self.trainer = trainer
                self.total_timesteps = total_timesteps
                self.last_reported = 0
                
            def _on_training_start(self) -> None:
                # This method is called at the beginning of training
                pass
                
            def _on_step(self) -> bool:
                # This method is called at each step of training
                try:
                    current_step = self.num_timesteps
                    progress = min(90, 10 + (current_step / self.total_timesteps) * 80)  # 10-90% during training
                    if progress - self.last_reported >= 5:  # Report every 5% progress
                        self.trainer._report_progress(progress, f"Training progress: {current_step}/{self.total_timesteps} timesteps")
                        self.last_reported = progress
                except Exception as e:
                    logger.debug(f"Failed to report training progress: {e}")
                return True  # Return True to continue training
        
        # Combine callbacks
        progress_callback = ProgressCallback(self, total_timesteps)
        callback_list = CallbackList([eval_callback, progress_callback])
        
        # Train the model
        logger.info(f"Training for {total_timesteps} timesteps with {n_envs} parallel environments")
        self._report_progress(15, f"Training for {total_timesteps} timesteps with {n_envs} parallel environments")
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=callback_list,
            tb_log_name=f"{algorithm}_{self.circuit}"
        )
        
        # Report progress after training
        self._report_progress(95, "Training completed, evaluating model performance")
        
        # Evaluate model performance
        performance_metrics = self.evaluate_model_performance(self.model, episodes=50)
        
        # Collect training statistics
        training_stats = {
            "algorithm": algorithm,
            "circuit": self.circuit,
            "total_timesteps": total_timesteps,
            "learning_rate": self.config.training['learning_rate'],
            "gamma": self.config.training['gamma'],
            "n_envs": n_envs,
            "performance_metrics": performance_metrics
        }
        
        # Add hyperparameters to training stats if provided
        if hyperparameters:
            training_stats["hyperparameters"] = hyperparameters
        
        # Report final progress
        self._report_progress(100, "Training completed successfully")
        logger.info("Training completed successfully")
        return self.model, training_stats

    def save_model(self, model: Any, path: str, training_stats: Dict[str, Any] = None) -> None:
        """
        Save the trained model and training statistics.

        Args:
            model: Trained model to save
            path: Path to save the model
            training_stats: Training statistics to save
        """
        import os
        import stat
        
        # Ensure the directory exists
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
            
            # On Windows, ensure we have write permissions
            if os.name == 'nt':  # Windows
                try:
                    # Try to ensure write permissions
                    os.chmod(directory, stat.S_IWRITE | stat.S_IREAD | stat.S_IEXEC)
                except Exception as e:
                    logger.warning(f"Could not modify permissions for {directory}: {e}")
        
        try:
            # Save model
            model.save(path)
            logger.info(f"Model saved to: {path}")
        except PermissionError as e:
            logger.error(f"Permission denied when saving model to: {path}")
            logger.error("Attempting to save with modified approach")
            
            # Try a different approach for Windows
            try:
                # Make sure the file is not read-only
                if os.path.exists(path):
                    os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
                
                model.save(path)
                logger.info(f"Model successfully saved to: {path}")
            except Exception as e2:
                logger.error(f"Still failed to save model to {path}: {e2}")
                raise e  # Re-raise the original permission error
        except Exception as e:
            logger.error(f"Failed to save model to: {path} - {e}")
            raise

        # Save training statistics if provided
        if training_stats:
            try:
                stats_path = Path(path).with_suffix('.stats.pkl')
                # Ensure the directory exists for stats file too
                stats_directory = os.path.dirname(str(stats_path))
                if stats_directory:
                    os.makedirs(stats_directory, exist_ok=True)
                
                with open(stats_path, 'wb') as f:
                    pickle.dump(training_stats, f)
                logger.info(f"Training statistics saved to: {stats_path}")
            except PermissionError as e:
                logger.error(f"Permission denied when saving training statistics to: {stats_path}")
                raise e  # Re-raise the permission error
            except Exception as e:
                logger.error(f"Failed to save training statistics to: {stats_path} - {e}")
                raise

    def evaluate_model_performance(self, model: Any, episodes: int = 50) -> Dict[str, float]:
        """
        Evaluate model performance on a set of episodes.
        
        Args:
            model: Trained model to evaluate
            episodes: Number of episodes to evaluate on
            
        Returns:
            Dictionary of performance metrics
        """
        logger.info(f"Evaluating model performance over {episodes} episodes")
        
        # Create evaluation environment
        env = self.create_environment(n_envs=1)
        
        # Run episodes
        episode_rewards = []
        episode_lengths = []
        positions = []
        pit_stops = []
        tire_strategies = []
        
        for episode in range(episodes):
            if hasattr(env, 'reset'):
                # Single environment
                obs, _ = env.reset()
            else:
                # Vectorized environment
                obs = env.reset()
                
            total_reward = 0
            step_count = 0
            
            done = False
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                if hasattr(env, 'step'):
                    # Single environment
                    obs, reward, terminated, truncated, info = env.step(action)
                    done = terminated or truncated
                else:
                    # Vectorized environment
                    obs, reward, done, info = env.step(action)
                    info = info[0] if isinstance(info, list) else info
                    
                total_reward += reward[0] if isinstance(reward, np.ndarray) else reward
                step_count += 1
                
            episode_rewards.append(total_reward)
            episode_lengths.append(step_count)
            positions.append(info.get('position', 1))
            pit_stops.append(info.get('pit_stops', 0))
            tire_strategies.append(len(info.get('tire_strategy', [])))
            
            if (episode + 1) % 10 == 0:
                logger.info(f"Evaluation episode {episode + 1}/{episodes} - "
                           f"Reward: {total_reward:.2f}, Length: {step_count}, "
                           f"Position: P{info.get('position', 1)}")
        
        # Calculate statistics
        performance_metrics = {
            "mean_reward": float(np.mean(episode_rewards)),
            "std_reward": float(np.std(episode_rewards)),
            "min_reward": float(np.min(episode_rewards)),
            "max_reward": float(np.max(episode_rewards)),
            "mean_length": float(np.mean(episode_lengths)),
            "std_length": float(np.std(episode_lengths)),
            "mean_position": float(np.mean(positions)),
            "best_position": float(np.min(positions)),
            "win_rate": float(np.sum(np.array(positions) == 1) / episodes),
            "podium_rate": float(np.sum(np.array(positions) <= 3) / episodes),
            "mean_pit_stops": float(np.mean(pit_stops)),
            "mean_tire_changes": float(np.mean(tire_strategies))
        }
        
        logger.info(f"Evaluation completed - Mean Reward: {performance_metrics['mean_reward']:.2f}, "
                   f"Win Rate: {performance_metrics['win_rate']:.2%}")
        return performance_metrics