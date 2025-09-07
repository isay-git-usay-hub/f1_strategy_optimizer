"""
Race Simulation Module

This module provides functionality for running race simulations with trained F1 agents.
"""

import logging
from typing import Dict, Any, Optional, List
from pathlib import Path
import pickle
import numpy as np

from .f1_env import F1StrategyEnv
from .utils.logger import setup_logger

logger = setup_logger(__name__)


class RaceSimulator:
    """Simulator class for running F1 race simulations."""

    def __init__(self, circuit: str, config_obj: Any, weather_scenario: str = 'dry'):
        """
        Initialize the race simulator.

        Args:
            circuit: Circuit name for simulation
            config_obj: Configuration object
            weather_scenario: Weather scenario ('dry', 'wet', 'variable')
        """
        self.circuit = circuit
        self.config = config_obj
        self.weather_scenario = weather_scenario
        self.model = None
        self.strategy = None

    def load_model(self, model_path: str) -> None:
        """
        Load a trained model for simulation.

        Args:
            model_path: Path to the trained model
        """
        try:
            from stable_baselines3 import PPO, A2C, SAC, TD3
            
            # Determine algorithm from path or filename
            model_path_lower = model_path.lower()
            if "ppo" in model_path_lower:
                model_class = PPO
            elif "a2c" in model_path_lower:
                model_class = A2C
            elif "sac" in model_path_lower:
                model_class = SAC
            elif "td3" in model_path_lower:
                model_class = TD3
            else:
                # Default to PPO if unable to determine
                model_class = PPO
                
            # Load model
            self.model = model_class.load(model_path)
            logger.info(f"Model loaded from: {model_path} (Algorithm: {model_class.__name__})")
        except Exception as e:
            logger.error(f"Failed to load model from {model_path}: {e}")
            raise

    def load_best_model_for_circuit(self, circuit: str = None) -> bool:
        """
        Load the best trained model for a specific circuit.

        Args:
            circuit: Circuit name (uses simulator's circuit if None)

        Returns:
            True if model was successfully loaded, False otherwise
        """
        if circuit is None:
            circuit = self.circuit
            
        try:
            # First, try to load circuit-specific model
            circuit_model_dir = self.config.models_dir / circuit
            if circuit_model_dir.exists():
                # Find the best model in the circuit directory based on F1-score
                best_model_path = self._find_best_model_in_directory(circuit_model_dir)
                if best_model_path:
                    self.load_model(str(best_model_path))
                    logger.info(f"Loaded best model for circuit {circuit}: {best_model_path}")
                    return True
                    
            # If no circuit-specific model, try the global best model
            if self.config.model_paths['best_model'].exists():
                self.load_model(str(self.config.model_paths['best_model']))
                logger.info(f"Loaded global best model: {self.config.model_paths['best_model']}")
                return True
                
            logger.warning(f"No trained model found for circuit {circuit}. Using random policy for simulation.")
            return False
        except Exception as e:
            logger.error(f"Failed to load best model for circuit {circuit}: {e}")
            return False

    def _find_best_model_in_directory(self, directory: Path) -> Optional[Path]:
        """
        Find the best model in a directory based on F1-score in filename.

        Args:
            directory: Directory to search

        Returns:
            Path to the best model file, or None if no models found
        """
        import re
        
        best_model = None
        best_f1_score = -1
        
        # Look for model files with performance metrics in filename
        for file_path in directory.glob("model_*.zip"):
            filename = file_path.name
            
            # Extract F1-score from filename
            f1_match = re.search(r'f1_(\d+\.\d+)', filename)
            if f1_match:
                f1_score = float(f1_match.group(1))
                if f1_score > best_f1_score:
                    best_f1_score = f1_score
                    best_model = file_path
                    
        return best_model

    def set_strategy(self, strategy_name: str) -> None:
        """
        Set a baseline strategy for simulation.

        Args:
            strategy_name: Name of the baseline strategy
        """
        self.strategy = strategy_name
        logger.info(f"Baseline strategy set: {strategy_name}")

    def _get_baseline_action(self, obs: np.ndarray, step: int, info: Dict[str, Any]) -> np.ndarray:
        """
        Get action based on baseline strategy.

        Args:
            obs: Current observation
            step: Current step
            info: Environment info

        Returns:
            Action array
        """
        # Simple baseline strategy implementation
        if self.strategy == "conservative":
            # Conservative strategy: fewer pit stops, harder tires
            return np.array([0, 2, 3])  # Stay out, hard tires, conservative pace
        elif self.strategy == "aggressive":
            # Aggressive strategy: more pit stops, softer tires
            return np.array([1, 0, 8])  # Pit, soft tires, aggressive pace
        else:
            # Default conservative strategy
            return np.array([0, 1, 5])  # Stay out, medium tires, neutral pace

    def run_simulation(self, episodes: int = 100, detailed_analysis: bool = False) -> List[Dict[str, Any]]:
        """
        Run race simulations with enhanced analysis.

        Args:
            episodes: Number of races to simulate
            detailed_analysis: Whether to collect detailed performance data

        Returns:
            List of simulation results
        """
        logger.info(f"Starting race simulation: {self.circuit} ({self.weather_scenario}, {episodes} episodes)")
        
        # If no model or strategy is set, try to load the best model for this circuit
        if self.model is None and self.strategy is None:
            self.load_best_model_for_circuit()
        
        results = []
        
        for episode in range(episodes):
            # Create environment
            env = F1StrategyEnv(
                circuit=self.circuit,
                weather_scenario=self.weather_scenario
            )
            
            # Reset environment
            obs, info = env.reset()
            
            # Run episode
            total_reward = 0
            step_count = 0
            done = False
            
            # Detailed tracking for analysis
            lap_times = []
            tire_strategies = []
            pit_stop_laps = []
            
            while not done:
                if self.model:
                    # Use trained model
                    action, _ = self.model.predict(obs, deterministic=True)
                elif self.strategy:
                    # Use baseline strategy
                    action = self._get_baseline_action(obs, step_count, info)
                else:
                    # Random action
                    action = env.action_space.sample()
                    
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                step_count += 1
                done = terminated or truncated
                
                # Collect detailed data if requested
                if detailed_analysis:
                    # This would require modifications to the environment to expose lap times
                    pass
                    
            # Store results
            episode_result = {
                'episode': episode,
                'final_position': info.get('position', 1),
                'total_reward': total_reward,
                'steps': step_count,
                'tire_strategy': info.get('tire_strategy', []),
                'pit_stops': info.get('pit_stops', 0),
                'fuel_consumption': info.get('fuel_consumption', 0),
                'weather': self.weather_scenario,
                'lap_times': lap_times,
                'pit_stop_laps': pit_stop_laps
            }
            
            # Add detailed analysis if requested
            if detailed_analysis:
                episode_result['detailed_analysis'] = {
                    'avg_lap_time': np.mean(lap_times) if lap_times else 0,
                    'best_lap_time': np.min(lap_times) if lap_times else 0,
                    'tire_degradation_pattern': self._analyze_tire_degradation(tire_strategies),
                    'pit_stop_efficiency': self._analyze_pit_stop_efficiency(pit_stop_laps)
                }
            
            results.append(episode_result)
            
            if (episode + 1) % 10 == 0:
                logger.info(f"Episode {episode + 1}/{episodes} - "
                           f"Position: P{info.get('position', 1)}, "
                           f"Reward: {total_reward:.2f}, "
                           f"Pit Stops: {info.get('pit_stops', 0)}")

        logger.info(f"Simulation completed: {len(results)} episodes")
        return results

    def _analyze_tire_degradation(self, tire_strategies: List) -> Dict[str, Any]:
        """
        Analyze tire degradation patterns.

        Args:
            tire_strategies: List of tire strategies used

        Returns:
            Dictionary with degradation analysis
        """
        # Placeholder for tire degradation analysis
        return {
            'soft_tire_efficiency': 0.85,
            'medium_tire_efficiency': 0.90,
            'hard_tire_efficiency': 0.95
        }

    def _analyze_pit_stop_efficiency(self, pit_stop_laps: List) -> Dict[str, Any]:
        """
        Analyze pit stop efficiency.

        Args:
            pit_stop_laps: List of laps where pit stops occurred

        Returns:
            Dictionary with pit stop analysis
        """
        # Placeholder for pit stop efficiency analysis
        return {
            'avg_pit_stop_time': 25.0,
            'best_pit_stop_time': 22.0,
            'consistency_score': 0.88
        }

    def compare_strategies(self, strategies: List[str], episodes: int = 50) -> Dict[str, Any]:
        """
        Compare multiple strategies against each other.

        Args:
            strategies: List of strategy names to compare
            episodes: Number of episodes per strategy

        Returns:
            Dictionary with comparison results
        """
        logger.info(f"Comparing strategies: {strategies}")
        
        comparison_results = {}
        
        # Test each strategy
        for strategy in strategies:
            self.set_strategy(strategy)
            results = self.run_simulation(episodes)
            
            # Calculate metrics
            positions = [r['final_position'] for r in results]
            rewards = [r['total_reward'] for r in results]
            pit_stops = [r['pit_stops'] for r in results]
            
            comparison_results[strategy] = {
                'avg_position': float(np.mean(positions)),
                'win_rate': float(np.sum(np.array(positions) == 1) / len(positions)),
                'podium_rate': float(np.sum(np.array(positions) <= 3) / len(positions)),
                'avg_reward': float(np.mean(rewards)),
                'avg_pit_stops': float(np.mean(pit_stops)),
                'position_std': float(np.std(positions)),
                'total_episodes': len(results)
            }
            
            logger.info(f"Strategy {strategy}: Avg Position {comparison_results[strategy]['avg_position']:.2f}, "
                       f"Win Rate {comparison_results[strategy]['win_rate']:.2%}")
        
        # Reset strategy
        self.strategy = None
        
        return comparison_results

    def save_results(self, results: List[Dict[str, Any]], path: str) -> None:
        """
        Save simulation results to file.

        Args:
            results: Simulation results to save
            path: Path to save results
        """
        try:
            # Ensure directory exists
            import os
            directory = os.path.dirname(path)
            if directory:
                os.makedirs(directory, exist_ok=True)
            
            # Save results
            with open(path, 'wb') as f:
                pickle.dump(results, f)
            logger.info(f"Simulation results saved to: {path}")
        except Exception as e:
            logger.error(f"Failed to save simulation results to {path}: {e}")
            raise

    def load_results(self, path: str) -> List[Dict[str, Any]]:
        """
        Load simulation results from file.

        Args:
            path: Path to load results from

        Returns:
            Loaded simulation results
        """
        try:
            with open(path, 'rb') as f:
                results = pickle.load(f)
            logger.info(f"Simulation results loaded from: {path}")
            return results
        except Exception as e:
            logger.error(f"Failed to load simulation results from {path}: {e}")
            raise