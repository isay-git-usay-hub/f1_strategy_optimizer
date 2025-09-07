#!/usr/bin/env python3
"""
F1 Strategy Optimizer - Main Entry Point

This script provides a command-line interface for training, simulating, and evaluating
F1 race strategy optimization using reinforcement learning.

Usage:
    python main.py --mode train --circuit silverstone
    python main.py --mode simulate --circuit monaco --weather wet
    python main.py --mode evaluate --episodes 100
    python main.py --mode visualize --results results/latest_results.pkl
"""

import argparse
import sys
import logging
import signal
import os
from pathlib import Path
from typing import Dict, Any, Optional
import warnings
import traceback

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.f1_strategy_optimizer.config import config, validate_environment
from src.f1_strategy_optimizer.f1_env import F1StrategyEnv
from src.f1_strategy_optimizer.utils.logger import setup_logger

# Set up enhanced logging
logger = setup_logger(__name__)

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore', category=UserWarning)

class F1StrategyOptimizer:
    """Main orchestrator class for F1 strategy optimization."""

    def __init__(self):
        """Initialize the F1 strategy optimizer."""
        self.config = config
        self.supported_circuits = [
            'silverstone', 'monaco', 'spa', 'monza', 'suzuka',
            'bahrain', 'australia', 'imola', 'miami', 'spain',
            'canada', 'austria', 'hungary', 'belgium', 'netherlands',
            'italy', 'singapore', 'japan', 'qatar', 'usa', 'mexico',
            'brazil', 'abu_dhabi'
        ]

        # Setup signal handlers for graceful shutdown
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

        # Validate environment setup
        if not validate_environment():
            logger.error("Environment validation failed. Please install required dependencies.")
            sys.exit(1)

        logger.info("F1 Strategy Optimizer initialized successfully")

    def _signal_handler(self, signum, frame):
        """Handle shutdown signals gracefully."""
        logger.info(f"Received signal {signum}. Shutting down gracefully...")
        sys.exit(0)

    def train_agent(self, circuit: str, episodes: int = None, 
                   save_path: str = None, progress_callback=None, 
                   algorithm: str = "PPO", use_advanced: bool = False) -> None:
        """
        Train a new RL agent for F1 strategy optimization.

        Args:
            circuit: Circuit name for training
            episodes: Number of training episodes (uses config default if None)
            save_path: Path to save the trained model
            progress_callback: Optional callback function for progress updates
        """
        try:
            logger.info(f"Starting agent training on circuit: {circuit}")

            # Import training module
            from src.f1_strategy_optimizer.train_agent import F1AgentTrainer

            # Initialize trainer
            trainer = F1AgentTrainer(
                circuit=circuit,
                config_obj=self.config
            )
            
            # Set progress callback if provided
            if progress_callback:
                trainer.set_progress_callback(progress_callback)

            # Set training parameters
            if episodes:
                self.config.training['total_timesteps'] = episodes * 50  # Rough conversion

            # Train the agent
            model, training_stats = trainer.train(
                algorithm=algorithm,
                use_advanced=use_advanced
            )

            # Extract performance metrics
            performance_metrics = training_stats.get("performance_metrics", {})
            mean_reward = performance_metrics.get("mean_reward", 0)
            win_rate = performance_metrics.get("win_rate", 0)
            
            # Convert metrics to percentages for filename
            accuracy_pct = round(abs(mean_reward) / 1000, 2)  # Simplified accuracy calculation
            f1_score = round(win_rate, 2)  # Using win rate as F1-score proxy
            
            # Save model in circuit-specific directory with performance metrics in filename
            if save_path is None:
                # Create circuit-specific directory
                circuit_dir = self.config.models_dir / circuit
                circuit_dir.mkdir(exist_ok=True)
                
                # Create filename with performance metrics
                import datetime
                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"model_{circuit}_acc_{accuracy_pct:.2f}_f1_{f1_score:.2f}_{timestamp}.zip"
                save_path = str(circuit_dir / filename)
            else:
                save_path = save_path
            
            # Ensure directory exists
            import os
            directory = os.path.dirname(save_path)
            if directory:
                os.makedirs(directory, exist_ok=True)
            
            trainer.save_model(model, save_path, training_stats)

            logger.info(f"Training completed successfully. Model saved to: {save_path}")

        except ImportError as e:
            logger.error(f"Training module import failed: {e}")
            raise
        except Exception as e:
            logger.error(f"Training failed: {e}")
            logger.debug(traceback.format_exc())
            raise

    def simulate_races(self, circuit: str, weather: str = 'dry',
                      episodes: int = 100, model_path: str = None) -> None:
        """
        Run race simulations with trained agent.

        Args:
            circuit: Circuit name for simulation
            weather: Weather scenario ('dry', 'wet', 'variable')
            episodes: Number of races to simulate
            model_path: Path to trained model
        """
        try:
            logger.info(f"Starting race simulation: {circuit} ({weather}, {episodes} episodes)")

            # Import simulation module
            from src.f1_strategy_optimizer.simulate import RaceSimulator

            # Initialize simulator
            simulator = RaceSimulator(
                circuit=circuit,
                weather_scenario=weather,
                config_obj=self.config
            )

            # Load trained model if available
            if model_path and Path(model_path).exists():
                simulator.load_model(model_path)
                logger.info(f"Loaded model from: {model_path}")
            else:
                # Try to load the best model for this circuit
                if not simulator.load_best_model_for_circuit(circuit):
                    logger.warning("No trained model found. Using random policy for simulation.")

            # Run simulations
            results = simulator.run_simulation(episodes)

            # Save results
            results_path = self.config.results_dir / f"simulation_{circuit}_{weather}_{episodes}.pkl"
            simulator.save_results(results, results_path)

            logger.info(f"Simulation completed. Results saved to: {results_path}")

        except ImportError as e:
            logger.error(f"Simulation module import failed: {e}")
            raise
        except Exception as e:
            logger.error(f"Simulation failed: {e}")
            logger.debug(traceback.format_exc())
            raise

    def evaluate_performance(self, circuit: str = None, episodes: int = 100) -> None:
        """
        Evaluate trained agent against baseline strategies.

        Args:
            circuit: Circuit for evaluation (if None, uses multiple circuits)
        """
        try:
            logger.info(f"Starting performance evaluation")

            # Import evaluation module
            from src.f1_strategy_optimizer.simulate import RaceSimulator

            # If no specific circuit provided, evaluate on multiple circuits
            circuits_to_evaluate = [circuit] if circuit else self.supported_circuits[:5]  # Limit to 5 for demo

            evaluation_results = {}

            for eval_circuit in circuits_to_evaluate:
                logger.info(f"Evaluating on circuit: {eval_circuit}")

                # Initialize simulator
                simulator = RaceSimulator(
                    circuit=eval_circuit,
                    config_obj=self.config
                )

                # Try to load the best model for this circuit
                if not simulator.load_best_model_for_circuit(eval_circuit):
                    logger.warning(f"No trained model found for {eval_circuit}. Skipping evaluation.")
                    continue

                # Run evaluation
                results = simulator.run_simulation(episodes)

                # Calculate performance metrics
                positions = [r['final_position'] for r in results]
                rewards = [r['total_reward'] for r in results]
                pit_stops = [r['pit_stops'] for r in results]

                avg_position = sum(positions) / len(positions)
                avg_reward = sum(rewards) / len(rewards)
                avg_pit_stops = sum(pit_stops) / len(pit_stops)
                win_rate = sum(1 for p in positions if p == 1) / len(positions)
                podium_rate = sum(1 for p in positions if p <= 3) / len(positions)

                evaluation_results[eval_circuit] = {
                    'avg_position': avg_position,
                    'avg_reward': avg_reward,
                    'avg_pit_stops': avg_pit_stops,
                    'win_rate': win_rate,
                    'podium_rate': podium_rate,
                    'total_episodes': len(results)
                }

                logger.info(f"Evaluation results for {eval_circuit}:")
                logger.info(f"  Average Position: {avg_position:.2f}")
                logger.info(f"  Win Rate: {win_rate:.2%}")
                logger.info(f"  Podium Rate: {podium_rate:.2%}")

            # Save evaluation results
            eval_results_path = self.config.results_dir / f"evaluation_results.pkl"
            import pickle
            with open(eval_results_path, 'wb') as f:
                pickle.dump(evaluation_results, f)

            logger.info(f"Evaluation completed. Results saved to: {eval_results_path}")

        except ImportError as e:
            logger.error(f"Evaluation module import failed: {e}")
            raise
        except Exception as e:
            logger.error(f"Evaluation failed: {e}")
            logger.debug(traceback.format_exc())
            raise

def main():
    """Main entry point for the F1 Strategy Optimizer."""
    parser = argparse.ArgumentParser(description="F1 Strategy Optimizer")
    parser.add_argument("--mode", choices=["train", "simulate", "evaluate", "visualize", "health-check", "test"],
                        required=True, help="Operation mode")
    parser.add_argument("--circuit", default="silverstone", help="Circuit name")
    parser.add_argument("--weather", default="dry", choices=["dry", "wet", "variable"],
                        help="Weather scenario for simulation")
    parser.add_argument("--episodes", type=int, default=100,
                        help="Number of episodes for simulation/evaluation")
    parser.add_argument("--model-path", help="Path to trained model")
    parser.add_argument("--results", help="Path to results file for visualization")
    parser.add_argument("--algorithm", default="PPO", 
                        choices=["PPO", "A2C", "SAC", "TD3", "PPG", "IMPALA", "R2D2", 
                                "DreamerV3", "DecisionTransformer", "MultiAgent", 
                                "Hierarchical", "Transformer", "GNN", "PhysicsInformed",
                                "HybridPhysics", "MixtureOfExperts", "AdvancedEnsemble"],
                        help="RL algorithm for training")
    parser.add_argument("--use-advanced", action="store_true",
                        help="Use advanced ML modules if available")

    args = parser.parse_args()

    # Initialize the optimizer
    optimizer = F1StrategyOptimizer()

    try:
        if args.mode == "health-check":
            logger.info("Health check passed")
            sys.exit(0)

        elif args.mode == "test":
            logger.info("Running tests...")
            # Run a quick test simulation
            optimizer.simulate_races(args.circuit, args.weather, min(args.episodes, 10))
            logger.info("Test completed successfully")
            sys.exit(0)

        elif args.mode == "train":
            optimizer.train_agent(
                args.circuit, 
                args.episodes,
                algorithm=args.algorithm,
                use_advanced=args.use_advanced
            )

        elif args.mode == "simulate":
            optimizer.simulate_races(args.circuit, args.weather, args.episodes, args.model_path)

        elif args.mode == "evaluate":
            optimizer.evaluate_performance(args.circuit, args.episodes)

        elif args.mode == "visualize":
            if not args.results:
                logger.error("Results file path required for visualization mode")
                sys.exit(1)
            # Visualization would be implemented here
            logger.info(f"Visualization functionality would load results from: {args.results}")

        else:
            logger.error(f"Unknown mode: {args.mode}")
            sys.exit(1)

    except Exception as e:
        logger.error(f"Application error: {e}")
        logger.debug(traceback.format_exc())
        sys.exit(1)

if __name__ == "__main__":
    main()