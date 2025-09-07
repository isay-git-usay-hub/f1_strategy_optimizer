"""
Model Validation and Performance Benchmarking Module.

This module provides comprehensive model validation, performance benchmarking,
and statistical analysis for F1 strategy optimization models.
"""

import logging
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
import json
from datetime import datetime
from stable_baselines3 import PPO, A2C, SAC, TD3
from stable_baselines3.common.evaluation import evaluate_policy
import mlflow

from .f1_env import F1StrategyEnv
from .config import config
from .utils.logger import setup_logger

logger = setup_logger(__name__)


class ModelValidator:
    """Comprehensive model validation and benchmarking."""
    
    def __init__(self, model_path: str, circuit: str):
        """
        Initialize model validator.
        
        Args:
            model_path: Path to trained model
            circuit: Circuit for validation
        """
        self.model_path = model_path
        self.circuit = circuit
        self.model = None
        self.validation_results = {}
        
    def load_model(self):
        """Load the model for validation."""
        # Determine algorithm from model path
        if "PPO" in self.model_path or "ppo" in self.model_path:
            self.model = PPO.load(self.model_path)
        elif "A2C" in self.model_path or "a2c" in self.model_path:
            self.model = A2C.load(self.model_path)
        elif "SAC" in self.model_path or "sac" in self.model_path:
            self.model = SAC.load(self.model_path)
        elif "TD3" in self.model_path or "td3" in self.model_path:
            self.model = TD3.load(self.model_path)
        else:
            raise ValueError(f"Could not determine model type from path: {self.model_path}")
            
        logger.info(f"Model loaded from {self.model_path}")
    
    def validate_model(self, n_episodes: int = 100, 
                       weather_conditions: List[str] = ['dry', 'wet', 'variable'],
                       starting_positions: List[int] = [1, 5, 10, 15, 20]) -> Dict[str, Any]:
        """
        Comprehensive model validation across different conditions.
        
        Args:
            n_episodes: Number of validation episodes per condition
            weather_conditions: Weather conditions to test
            starting_positions: Starting grid positions to test
            
        Returns:
            Validation results dictionary
        """
        if self.model is None:
            self.load_model()
        
        results = {
            'overall': {},
            'by_weather': {},
            'by_position': {},
            'strategy_analysis': {},
            'performance_metrics': {}
        }
        
        all_rewards = []
        all_positions = []
        all_strategies = []
        
        # Test across different conditions
        for weather in weather_conditions:
            weather_rewards = []
            weather_positions = []
            weather_strategies = []
            
            for start_pos in starting_positions:
                logger.info(f"Validating: Weather={weather}, Start={start_pos}")
                
                for episode in range(n_episodes // (len(weather_conditions) * len(starting_positions))):
                    env = F1StrategyEnv(
                        circuit=self.circuit,
                        weather_scenario=weather,
                        starting_position=start_pos
                    )
                    
                    obs, _ = env.reset()
                    done = False
                    episode_reward = 0
                    episode_strategy = []
                    
                    while not done:
                        action, _ = self.model.predict(obs, deterministic=True)
                        obs, reward, terminated, truncated, info = env.step(action)
                        done = terminated or truncated
                        episode_reward += reward
                        
                        # Track strategy decisions
                        if action[0] == 1:  # Pit stop
                            episode_strategy.append({
                                'lap': info.get('current_lap', 0),
                                'tire_choice': action[1],
                                'tire_wear': info.get('tire_wear', 0)
                            })
                    
                    weather_rewards.append(episode_reward)
                    weather_positions.append(info.get('final_position', 20))
                    weather_strategies.append(episode_strategy)
                    
                    all_rewards.append(episode_reward)
                    all_positions.append(info.get('final_position', 20))
                    all_strategies.append(episode_strategy)
                    
                    env.close()
            
            # Store weather-specific results
            results['by_weather'][weather] = {
                'mean_reward': np.mean(weather_rewards),
                'std_reward': np.std(weather_rewards),
                'mean_position': np.mean(weather_positions),
                'win_rate': sum(1 for p in weather_positions if p == 1) / len(weather_positions),
                'podium_rate': sum(1 for p in weather_positions if p <= 3) / len(weather_positions),
                'points_rate': sum(1 for p in weather_positions if p <= 10) / len(weather_positions),
                'dnf_rate': sum(1 for p in weather_positions if p > 20) / len(weather_positions)
            }
        
        # Calculate overall metrics
        results['overall'] = {
            'mean_reward': np.mean(all_rewards),
            'std_reward': np.std(all_rewards),
            'median_reward': np.median(all_rewards),
            'q25_reward': np.percentile(all_rewards, 25),
            'q75_reward': np.percentile(all_rewards, 75),
            'mean_position': np.mean(all_positions),
            'std_position': np.std(all_positions),
            'win_rate': sum(1 for p in all_positions if p == 1) / len(all_positions),
            'podium_rate': sum(1 for p in all_positions if p <= 3) / len(all_positions),
            'points_rate': sum(1 for p in all_positions if p <= 10) / len(all_positions),
            'consistency_score': 1 - (np.std(all_positions) / np.mean(all_positions))
        }
        
        # Analyze strategy patterns
        results['strategy_analysis'] = self._analyze_strategies(all_strategies)
        
        # Calculate advanced performance metrics
        results['performance_metrics'] = self._calculate_performance_metrics(
            all_rewards, all_positions
        )
        
        self.validation_results = results
        return results
    
    def _analyze_strategies(self, strategies: List[List[Dict]]) -> Dict[str, Any]:
        """Analyze pit stop strategies."""
        if not strategies:
            return {}
        
        pit_stops_per_race = [len(s) for s in strategies]
        all_pit_laps = []
        tire_choices = []
        
        for strategy in strategies:
            for stop in strategy:
                all_pit_laps.append(stop['lap'])
                tire_choices.append(stop['tire_choice'])
        
        if not all_pit_laps:
            return {
                'avg_pit_stops': 0,
                'most_common_stops': 0
            }
        
        return {
            'avg_pit_stops': np.mean(pit_stops_per_race),
            'std_pit_stops': np.std(pit_stops_per_race),
            'most_common_stops': stats.mode(pit_stops_per_race)[0][0] if pit_stops_per_race else 0,
            'avg_pit_lap': np.mean(all_pit_laps) if all_pit_laps else 0,
            'tire_preference': {
                'soft': tire_choices.count(0) / len(tire_choices) if tire_choices else 0,
                'medium': tire_choices.count(1) / len(tire_choices) if tire_choices else 0,
                'hard': tire_choices.count(2) / len(tire_choices) if tire_choices else 0
            }
        }
    
    def _calculate_performance_metrics(self, rewards: List[float], 
                                      positions: List[int]) -> Dict[str, float]:
        """Calculate advanced performance metrics."""
        # Sharpe ratio (risk-adjusted returns)
        if len(rewards) > 1 and np.std(rewards) > 0:
            sharpe_ratio = (np.mean(rewards) - 0) / np.std(rewards)
        else:
            sharpe_ratio = 0
        
        # Sortino ratio (downside risk)
        negative_rewards = [r for r in rewards if r < 0]
        if negative_rewards and len(negative_rewards) > 1:
            downside_std = np.std(negative_rewards)
            sortino_ratio = (np.mean(rewards) - 0) / downside_std if downside_std > 0 else 0
        else:
            sortino_ratio = sharpe_ratio
        
        # Win consistency
        wins = [1 if p == 1 else 0 for p in positions]
        win_streaks = []
        current_streak = 0
        for win in wins:
            if win:
                current_streak += 1
            else:
                if current_streak > 0:
                    win_streaks.append(current_streak)
                current_streak = 0
        if current_streak > 0:
            win_streaks.append(current_streak)
        
        return {
            'sharpe_ratio': sharpe_ratio,
            'sortino_ratio': sortino_ratio,
            'max_reward': max(rewards) if rewards else 0,
            'min_reward': min(rewards) if rewards else 0,
            'reward_range': max(rewards) - min(rewards) if rewards else 0,
            'position_improvement_rate': sum(1 for i, p in enumerate(positions) 
                                            if p < (10 if i < len(positions)/2 else 15)) / len(positions),
            'longest_win_streak': max(win_streaks) if win_streaks else 0,
            'average_win_streak': np.mean(win_streaks) if win_streaks else 0
        }
    
    def compare_with_baselines(self, baseline_strategies: List[str] = None) -> Dict[str, Any]:
        """
        Compare model performance with baseline strategies.
        
        Args:
            baseline_strategies: List of baseline strategy names
            
        Returns:
            Comparison results
        """
        if baseline_strategies is None:
            baseline_strategies = ['conservative_2stop', 'aggressive_3stop', 'weather_reactive']
        
        comparison_results = {
            'model': self.validation_results.get('overall', {}),
            'baselines': {}
        }
        
        for strategy_name in baseline_strategies:
            baseline_results = self._run_baseline_strategy(strategy_name)
            comparison_results['baselines'][strategy_name] = baseline_results
        
        # Calculate relative performance
        model_score = comparison_results['model'].get('mean_reward', 0)
        for strategy_name, results in comparison_results['baselines'].items():
            baseline_score = results.get('mean_reward', 0)
            results['relative_performance'] = (
                (model_score - baseline_score) / abs(baseline_score) * 100 
                if baseline_score != 0 else 0
            )
        
        return comparison_results
    
    def _run_baseline_strategy(self, strategy_name: str, n_episodes: int = 20) -> Dict[str, float]:
        """Run baseline strategy for comparison."""
        rewards = []
        positions = []
        
        for _ in range(n_episodes):
            env = F1StrategyEnv(circuit=self.circuit)
            obs, _ = env.reset()
            done = False
            episode_reward = 0
            lap = 0
            
            while not done:
                # Simple baseline strategies
                if strategy_name == 'conservative_2stop':
                    # 2-stop strategy on laps 15 and 35
                    pit = 1 if lap in [15, 35] else 0
                    tire = 2  # Always hard
                    pace = 5  # Medium pace
                
                elif strategy_name == 'aggressive_3stop':
                    # 3-stop strategy on laps 12, 24, 36
                    pit = 1 if lap in [12, 24, 36] else 0
                    tire = 0  # Always soft
                    pace = 8  # Fast pace
                
                elif strategy_name == 'weather_reactive':
                    # React to weather conditions
                    weather = obs[9]  # Weather condition from observation
                    if weather > 0.5:  # Wet
                        pit = 1 if lap in [20, 40] else 0
                        tire = 2  # Hard for wet
                        pace = 3  # Slow pace
                    else:
                        pit = 1 if lap in [18, 36] else 0
                        tire = 1  # Medium
                        pace = 6  # Medium-fast pace
                
                else:
                    # Default strategy
                    pit = 0
                    tire = 1
                    pace = 5
                
                action = [pit, tire, pace]
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                episode_reward += reward
                lap = info.get('current_lap', lap + 1)
            
            rewards.append(episode_reward)
            positions.append(info.get('final_position', 20))
            env.close()
        
        return {
            'mean_reward': np.mean(rewards),
            'std_reward': np.std(rewards),
            'mean_position': np.mean(positions),
            'win_rate': sum(1 for p in positions if p == 1) / len(positions),
            'podium_rate': sum(1 for p in positions if p <= 3) / len(positions),
            'points_rate': sum(1 for p in positions if p <= 10) / len(positions)
        }
    
    def generate_validation_report(self, output_path: Optional[str] = None) -> str:
        """
        Generate comprehensive validation report.
        
        Args:
            output_path: Path to save report
            
        Returns:
            Path to generated report
        """
        if not self.validation_results:
            raise ValueError("No validation results available. Run validate_model first.")
        
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = config.results_dir / f"validation_report_{self.circuit}_{timestamp}.html"
        
        # Create HTML report
        html_content = self._generate_html_report()
        
        with open(output_path, 'w') as f:
            f.write(html_content)
        
        logger.info(f"Validation report saved to {output_path}")
        return str(output_path)
    
    def _generate_html_report(self) -> str:
        """Generate HTML validation report."""
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>F1 Model Validation Report - {self.circuit}</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                h1 {{ color: #E10600; }}
                h2 {{ color: #333; border-bottom: 2px solid #E10600; padding-bottom: 5px; }}
                table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
                th, td {{ border: 1px solid #ddd; padding: 12px; text-align: left; }}
                th {{ background-color: #f2f2f2; }}
                .metric {{ font-size: 24px; font-weight: bold; color: #E10600; }}
                .good {{ color: green; }}
                .bad {{ color: red; }}
                .chart {{ margin: 20px 0; }}
            </style>
        </head>
        <body>
            <h1>🏎️ F1 Strategy Model Validation Report</h1>
            <p><strong>Circuit:</strong> {self.circuit}</p>
            <p><strong>Model:</strong> {self.model_path}</p>
            <p><strong>Generated:</strong> {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>
            
            <h2>Overall Performance</h2>
            <table>
                <tr>
                    <th>Metric</th>
                    <th>Value</th>
                </tr>
        """
        
        for key, value in self.validation_results.get('overall', {}).items():
            if isinstance(value, float):
                value = f"{value:.4f}"
            html += f"""
                <tr>
                    <td>{key.replace('_', ' ').title()}</td>
                    <td>{value}</td>
                </tr>
            """
        
        html += """
            </table>
            
            <h2>Performance by Weather Condition</h2>
            <table>
                <tr>
                    <th>Weather</th>
                    <th>Mean Reward</th>
                    <th>Mean Position</th>
                    <th>Win Rate</th>
                    <th>Podium Rate</th>
                    <th>DNF Rate</th>
                </tr>
        """
        
        for weather, metrics in self.validation_results.get('by_weather', {}).items():
            html += f"""
                <tr>
                    <td>{weather.title()}</td>
                    <td>{metrics.get('mean_reward', 0):.2f}</td>
                    <td>{metrics.get('mean_position', 0):.2f}</td>
                    <td>{metrics.get('win_rate', 0):.2%}</td>
                    <td>{metrics.get('podium_rate', 0):.2%}</td>
                    <td>{metrics.get('dnf_rate', 0):.2%}</td>
                </tr>
            """
        
        html += """
            </table>
            
            <h2>Strategy Analysis</h2>
            <table>
                <tr>
                    <th>Metric</th>
                    <th>Value</th>
                </tr>
        """
        
        for key, value in self.validation_results.get('strategy_analysis', {}).items():
            if isinstance(value, dict):
                value = ', '.join([f"{k}: {v:.2%}" for k, v in value.items()])
            elif isinstance(value, float):
                value = f"{value:.2f}"
            html += f"""
                <tr>
                    <td>{key.replace('_', ' ').title()}</td>
                    <td>{value}</td>
                </tr>
            """
        
        html += """
            </table>
            
            <h2>Advanced Performance Metrics</h2>
            <table>
                <tr>
                    <th>Metric</th>
                    <th>Value</th>
                </tr>
        """
        
        for key, value in self.validation_results.get('performance_metrics', {}).items():
            if isinstance(value, float):
                value = f"{value:.4f}"
            html += f"""
                <tr>
                    <td>{key.replace('_', ' ').title()}</td>
                    <td>{value}</td>
                </tr>
            """
        
        html += """
            </table>
        </body>
        </html>
        """
        
        return html
    
    def save_validation_results(self, format: str = 'json') -> str:
        """
        Save validation results to file.
        
        Args:
            format: Output format ('json' or 'csv')
            
        Returns:
            Path to saved file
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        if format == 'json':
            output_path = config.results_dir / f"validation_results_{self.circuit}_{timestamp}.json"
            with open(output_path, 'w') as f:
                json.dump(self.validation_results, f, indent=2, default=str)
        
        elif format == 'csv':
            output_path = config.results_dir / f"validation_results_{self.circuit}_{timestamp}.csv"
            df = pd.DataFrame([self.validation_results['overall']])
            df.to_csv(output_path, index=False)
        
        else:
            raise ValueError(f"Unsupported format: {format}")
        
        logger.info(f"Validation results saved to {output_path}")
        return str(output_path)


class CrossValidation:
    """Cross-validation for robust model evaluation."""
    
    def __init__(self, circuit: str, n_folds: int = 5):
        """
        Initialize cross-validation.
        
        Args:
            circuit: Circuit for validation
            n_folds: Number of cross-validation folds
        """
        self.circuit = circuit
        self.n_folds = n_folds
        self.fold_results = []
        
    def run_cross_validation(self, algorithm: str = "PPO", 
                            training_timesteps: int = 100000) -> Dict[str, Any]:
        """
        Run k-fold cross-validation.
        
        Args:
            algorithm: RL algorithm to use
            training_timesteps: Training timesteps per fold
            
        Returns:
            Cross-validation results
        """
        logger.info(f"Starting {self.n_folds}-fold cross-validation for {algorithm} on {self.circuit}")
        
        for fold in range(self.n_folds):
            logger.info(f"Training fold {fold + 1}/{self.n_folds}")
            
            # Create environment with different seeds for each fold
            env = F1StrategyEnv(circuit=self.circuit)
            env.seed(42 + fold)
            
            # Train model
            if algorithm == "PPO":
                model = PPO("MlpPolicy", env, verbose=0, seed=42 + fold)
            elif algorithm == "A2C":
                model = A2C("MlpPolicy", env, verbose=0, seed=42 + fold)
            else:
                raise ValueError(f"Unsupported algorithm: {algorithm}")
            
            model.learn(total_timesteps=training_timesteps)
            
            # Validate on different conditions
            validator = ModelValidator(None, self.circuit)
            validator.model = model
            
            fold_results = validator.validate_model(n_episodes=20)
            self.fold_results.append(fold_results)
            
            env.close()
        
        # Aggregate results
        aggregated_results = self._aggregate_fold_results()
        
        return aggregated_results
    
    def _aggregate_fold_results(self) -> Dict[str, Any]:
        """Aggregate results across folds."""
        aggregated = {
            'mean_metrics': {},
            'std_metrics': {},
            'fold_details': self.fold_results
        }
        
        # Calculate mean and std for each metric
        all_metrics = {}
        for fold_result in self.fold_results:
            for key, value in fold_result.get('overall', {}).items():
                if isinstance(value, (int, float)):
                    if key not in all_metrics:
                        all_metrics[key] = []
                    all_metrics[key].append(value)
        
        for key, values in all_metrics.items():
            aggregated['mean_metrics'][key] = np.mean(values)
            aggregated['std_metrics'][key] = np.std(values)
        
        return aggregated
