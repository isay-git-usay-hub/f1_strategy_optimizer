"""
Advanced Features Module.

This module provides advanced capabilities including multi-agent simulation,
weather prediction, explainable AI, and transfer learning for the F1 Strategy Optimizer.
"""

import logging
from typing import Dict, List, Any, Optional, Tuple, Callable
import numpy as np
import pandas as pd
from pathlib import Path
import json
from datetime import datetime, timedelta
import pickle
from dataclasses import dataclass, asdict
from collections import defaultdict

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import shap
import lime
import lime.lime_tabular

from stable_baselines3 import PPO, A2C
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback

from .f1_env import F1StrategyEnv
from .config import config
from .utils.logger import setup_logger

logger = setup_logger(__name__)


@dataclass
class AgentProfile:
    """Profile for multi-agent simulation."""
    agent_id: str
    name: str
    team: str
    skill_level: float  # 0.0 to 1.0
    aggression: float  # 0.0 to 1.0
    consistency: float  # 0.0 to 1.0
    strategy_preference: str  # 'aggressive', 'conservative', 'balanced'
    model_path: Optional[str] = None
    
    def to_dict(self):
        """Convert to dictionary."""
        return asdict(self)


class MultiAgentSimulation:
    """Multi-agent racing simulation for full grid."""
    
    def __init__(self, circuit: str, n_agents: int = 20):
        """
        Initialize multi-agent simulation.
        
        Args:
            circuit: Circuit for simulation
            n_agents: Number of agents (drivers)
        """
        self.circuit = circuit
        self.n_agents = n_agents
        self.agents = []
        self.environments = []
        self.results = []
        
    def create_agent_profiles(self) -> List[AgentProfile]:
        """
        Create diverse agent profiles for realistic simulation.
        
        Returns:
            List of agent profiles
        """
        teams = ['Mercedes', 'Red Bull', 'Ferrari', 'McLaren', 'Alpine',
                'AlphaTauri', 'Aston Martin', 'Williams', 'Alfa Romeo', 'Haas']
        
        profiles = []
        for i in range(self.n_agents):
            team_idx = i // 2
            team = teams[team_idx] if team_idx < len(teams) else 'Generic'
            
            # Create diverse skill distribution
            if i < 6:  # Top teams
                skill = np.random.uniform(0.85, 1.0)
                consistency = np.random.uniform(0.8, 0.95)
            elif i < 14:  # Midfield
                skill = np.random.uniform(0.7, 0.85)
                consistency = np.random.uniform(0.65, 0.85)
            else:  # Backmarkers
                skill = np.random.uniform(0.6, 0.75)
                consistency = np.random.uniform(0.5, 0.7)
            
            profile = AgentProfile(
                agent_id=f"agent_{i:02d}",
                name=f"Driver {i+1}",
                team=team,
                skill_level=skill,
                aggression=np.random.uniform(0.3, 0.9),
                consistency=consistency,
                strategy_preference=np.random.choice(['aggressive', 'conservative', 'balanced'])
            )
            
            profiles.append(profile)
        
        return profiles
    
    def initialize_agents(self, profiles: Optional[List[AgentProfile]] = None):
        """
        Initialize agents with their models.
        
        Args:
            profiles: Agent profiles (if None, creates default profiles)
        """
        if profiles is None:
            profiles = self.create_agent_profiles()
        
        self.agents = []
        for i, profile in enumerate(profiles):
            # Create environment for each agent
            env = F1StrategyEnv(
                circuit=self.circuit,
                starting_position=i + 1
            )
            
            # Load or create model based on profile
            if profile.model_path and Path(profile.model_path).exists():
                model = PPO.load(profile.model_path)
            else:
                # Create model with skill-adjusted parameters
                model = self._create_agent_model(env, profile)
            
            self.agents.append({
                'profile': profile,
                'env': env,
                'model': model,
                'position': i + 1,
                'lap_times': [],
                'pit_stops': []
            })
    
    def _create_agent_model(self, env, profile: AgentProfile):
        """
        Create agent model based on profile.
        
        Args:
            env: Agent's environment
            profile: Agent profile
            
        Returns:
            Trained or configured model
        """
        # Adjust hyperparameters based on agent profile
        learning_rate = 3e-4 * profile.skill_level
        
        if profile.strategy_preference == 'aggressive':
            ent_coef = 0.02  # Higher exploration
            clip_range = 0.3
        elif profile.strategy_preference == 'conservative':
            ent_coef = 0.005  # Lower exploration
            clip_range = 0.1
        else:  # balanced
            ent_coef = 0.01
            clip_range = 0.2
        
        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=learning_rate,
            ent_coef=ent_coef,
            clip_range=clip_range,
            verbose=0
        )
        
        # Quick training based on skill level
        training_steps = int(10000 * profile.skill_level)
        model.learn(total_timesteps=training_steps)
        
        return model
    
    def simulate_race(self, n_laps: Optional[int] = None) -> Dict[str, Any]:
        """
        Simulate a full race with all agents.
        
        Args:
            n_laps: Number of laps (if None, uses circuit default)
            
        Returns:
            Race results
        """
        if not self.agents:
            self.initialize_agents()
        
        # Reset all environments
        observations = []
        for agent in self.agents:
            obs, _ = agent['env'].reset()
            observations.append(obs)
        
        # Race simulation
        race_completed = [False] * self.n_agents
        lap_count = [0] * self.n_agents
        
        max_laps = n_laps or config.circuits[self.circuit]['laps']
        
        while not all(race_completed):
            # Each agent makes decisions
            for i, agent in enumerate(self.agents):
                if race_completed[i]:
                    continue
                
                # Get action from model
                action, _ = agent['model'].predict(observations[i], deterministic=True)
                
                # Add noise based on consistency
                if np.random.random() > agent['profile'].consistency:
                    # Introduce error
                    action = self._introduce_error(action, agent['profile'])
                
                # Step environment
                obs, reward, terminated, truncated, info = agent['env'].step(action)
                observations[i] = obs
                
                # Track progress
                current_lap = info.get('current_lap', 0)
                if current_lap > lap_count[i]:
                    lap_count[i] = current_lap
                    agent['lap_times'].append(info.get('lap_time', 0))
                
                # Check if pit stop
                if action[0] == 1:  # Pit decision
                    agent['pit_stops'].append({
                        'lap': current_lap,
                        'tire_choice': action[1]
                    })
                
                # Check completion
                if terminated or truncated or lap_count[i] >= max_laps:
                    race_completed[i] = True
                    agent['final_position'] = info.get('final_position', i + 1)
        
        # Calculate final positions based on race time
        self._calculate_final_positions()
        
        # Compile results
        results = {
            'circuit': self.circuit,
            'n_laps': max_laps,
            'n_agents': self.n_agents,
            'timestamp': datetime.now().isoformat(),
            'classification': self._get_classification(),
            'fastest_lap': self._get_fastest_lap(),
            'strategy_analysis': self._analyze_strategies()
        }
        
        self.results.append(results)
        return results
    
    def _introduce_error(self, action, profile: AgentProfile):
        """Introduce error based on agent profile."""
        # Modify action based on skill and consistency
        error_factor = (1 - profile.consistency) * (1 - profile.skill_level)
        
        if np.random.random() < error_factor:
            # Random error in decision
            action = list(action)
            if np.random.random() < 0.3:  # Wrong pit decision
                action[0] = 1 - action[0]
            if np.random.random() < 0.2:  # Wrong tire choice
                action[1] = np.random.randint(0, 3)
            # Pace error
            action[2] = np.clip(action[2] + np.random.randint(-2, 3), 0, 10)
            
        return action
    
    def _calculate_final_positions(self):
        """Calculate final positions based on race performance."""
        # Sort agents by total race time
        race_times = []
        for agent in self.agents:
            total_time = sum(agent['lap_times'])
            # Add pit stop time
            pit_time = len(agent['pit_stops']) * config.environment_config['pit_stop_time_loss']
            race_times.append(total_time + pit_time)
        
        # Assign positions
        sorted_indices = np.argsort(race_times)
        for position, idx in enumerate(sorted_indices):
            self.agents[idx]['final_position'] = position + 1
    
    def _get_classification(self) -> List[Dict[str, Any]]:
        """Get final race classification."""
        classification = []
        
        for agent in sorted(self.agents, key=lambda x: x['final_position']):
            classification.append({
                'position': agent['final_position'],
                'driver': agent['profile'].name,
                'team': agent['profile'].team,
                'total_time': sum(agent['lap_times']),
                'pit_stops': len(agent['pit_stops']),
                'fastest_lap': min(agent['lap_times']) if agent['lap_times'] else None
            })
        
        return classification
    
    def _get_fastest_lap(self) -> Dict[str, Any]:
        """Get fastest lap information."""
        fastest_time = float('inf')
        fastest_driver = None
        
        for agent in self.agents:
            if agent['lap_times']:
                lap_time = min(agent['lap_times'])
                if lap_time < fastest_time:
                    fastest_time = lap_time
                    fastest_driver = agent
        
        if fastest_driver:
            return {
                'driver': fastest_driver['profile'].name,
                'team': fastest_driver['profile'].team,
                'time': fastest_time
            }
        
        return {}
    
    def _analyze_strategies(self) -> Dict[str, Any]:
        """Analyze strategies used by agents."""
        strategies = defaultdict(list)
        
        for agent in self.agents:
            n_stops = len(agent['pit_stops'])
            strategies[f"{n_stops}_stop"].append(agent['profile'].name)
        
        return {
            'strategy_distribution': {k: len(v) for k, v in strategies.items()},
            'most_common': max(strategies.items(), key=lambda x: len(x[1]))[0] if strategies else None
        }


class WeatherPredictor:
    """Weather prediction system for dynamic strategy adaptation."""
    
    def __init__(self):
        """Initialize weather predictor."""
        self.model = None
        self.feature_columns = None
        self.scaler = None
        
    def train_predictor(self, historical_data: pd.DataFrame):
        """
        Train weather prediction model.
        
        Args:
            historical_data: Historical weather data
        """
        # Prepare features
        features = [
            'air_temp', 'track_temp', 'humidity', 'pressure',
            'wind_speed', 'wind_direction', 'hour', 'month'
        ]
        
        # Add time-based features
        historical_data['hour'] = pd.to_datetime(historical_data['timestamp']).dt.hour
        historical_data['month'] = pd.to_datetime(historical_data['timestamp']).dt.month
        
        # Create target (rain probability in next hour)
        historical_data['rain_next_hour'] = historical_data['rain'].shift(-1).fillna(0)
        
        # Prepare data
        X = historical_data[features]
        y = historical_data['rain_next_hour']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Train model
        self.model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=42
        )
        self.model.fit(X_train, y_train)
        
        # Evaluate
        score = self.model.score(X_test, y_test)
        logger.info(f"Weather predictor trained with R² score: {score:.3f}")
        
        self.feature_columns = features
    
    def predict_weather(self, current_conditions: Dict[str, float], 
                       horizon_hours: int = 2) -> List[Dict[str, float]]:
        """
        Predict future weather conditions.
        
        Args:
            current_conditions: Current weather conditions
            horizon_hours: Prediction horizon in hours
            
        Returns:
            List of predicted weather conditions
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train_predictor first.")
        
        predictions = []
        conditions = current_conditions.copy()
        
        for hour in range(horizon_hours):
            # Prepare features
            features = pd.DataFrame([conditions])[self.feature_columns]
            
            # Predict rain probability
            rain_prob = self.model.predict(features)[0]
            
            # Update conditions with predictions
            conditions['rain_probability'] = rain_prob
            conditions['rain'] = rain_prob > 0.5
            
            # Simple evolution of other conditions
            conditions['air_temp'] += np.random.normal(0, 0.5)
            conditions['track_temp'] = conditions['air_temp'] + np.random.uniform(5, 15)
            conditions['humidity'] = np.clip(
                conditions['humidity'] + np.random.normal(0, 2), 0, 100
            )
            
            predictions.append(conditions.copy())
            
            # Update hour for next prediction
            conditions['hour'] = (conditions['hour'] + 1) % 24
        
        return predictions
    
    def generate_weather_scenarios(self, base_conditions: Dict[str, float],
                                  n_scenarios: int = 10) -> List[List[Dict[str, float]]]:
        """
        Generate multiple weather scenarios for strategy planning.
        
        Args:
            base_conditions: Base weather conditions
            n_scenarios: Number of scenarios to generate
            
        Returns:
            List of weather scenarios
        """
        scenarios = []
        
        for _ in range(n_scenarios):
            # Add random variations to base conditions
            varied_conditions = base_conditions.copy()
            varied_conditions['humidity'] += np.random.uniform(-10, 10)
            varied_conditions['pressure'] += np.random.uniform(-10, 10)
            varied_conditions['wind_speed'] += np.random.uniform(-5, 5)
            
            # Generate scenario
            scenario = self.predict_weather(varied_conditions, horizon_hours=3)
            scenarios.append(scenario)
        
        return scenarios


class ExplainableAI:
    """Explainable AI module for understanding model decisions."""
    
    def __init__(self, model, environment: F1StrategyEnv):
        """
        Initialize explainable AI module.
        
        Args:
            model: Trained RL model
            environment: F1 environment
        """
        self.model = model
        self.environment = environment
        self.shap_explainer = None
        self.lime_explainer = None
        
    def setup_explainers(self, background_samples: int = 100):
        """
        Setup SHAP and LIME explainers.
        
        Args:
            background_samples: Number of background samples for SHAP
        """
        # Generate background data
        background_data = []
        for _ in range(background_samples):
            obs, _ = self.environment.reset()
            background_data.append(obs)
        
        background_data = np.array(background_data)
        
        # Setup SHAP explainer
        def model_predict(data):
            """Wrapper for model prediction."""
            predictions = []
            for obs in data:
                action, _ = self.model.predict(obs, deterministic=True)
                predictions.append(action[0])  # Return pit decision
            return np.array(predictions)
        
        self.shap_explainer = shap.KernelExplainer(model_predict, background_data)
        
        # Setup LIME explainer
        feature_names = [
            'current_lap', 'total_laps', 'tire_compound', 'tire_age',
            'tire_wear', 'fuel_load', 'track_position', 'gap_to_leader',
            'gap_to_next', 'weather_condition', 'safety_car', 'track_temp',
            'pit_window', 'opponent_pit_prob', 'sector_delta', 'drs_available',
            'current_lap_time', 'best_lap_time'
        ]
        
        self.lime_explainer = lime.lime_tabular.LimeTabularExplainer(
            background_data,
            feature_names=feature_names,
            class_names=['Stay Out', 'Pit'],
            mode='classification'
        )
    
    def explain_decision(self, observation: np.ndarray) -> Dict[str, Any]:
        """
        Explain a single decision.
        
        Args:
            observation: Current observation
            
        Returns:
            Explanation dictionary
        """
        if self.shap_explainer is None:
            self.setup_explainers()
        
        # Get model prediction
        action, _ = self.model.predict(observation, deterministic=True)
        
        # SHAP explanation
        shap_values = self.shap_explainer.shap_values(observation.reshape(1, -1))
        
        # LIME explanation
        lime_exp = self.lime_explainer.explain_instance(
            observation,
            lambda x: self.model.predict(x, deterministic=True)[0],
            num_features=10
        )
        
        # Compile explanation
        explanation = {
            'action': {
                'pit_decision': 'Pit' if action[0] == 1 else 'Stay Out',
                'tire_choice': ['Soft', 'Medium', 'Hard'][action[1]],
                'pace_mode': action[2]
            },
            'shap_values': shap_values[0].tolist() if len(shap_values.shape) > 1 else shap_values.tolist(),
            'feature_importance': self._get_feature_importance(shap_values),
            'lime_explanation': lime_exp.as_list(),
            'decision_confidence': self._calculate_confidence(observation)
        }
        
        return explanation
    
    def _get_feature_importance(self, shap_values) -> List[Tuple[str, float]]:
        """Get feature importance from SHAP values."""
        feature_names = [
            'current_lap', 'total_laps', 'tire_compound', 'tire_age',
            'tire_wear', 'fuel_load', 'track_position', 'gap_to_leader',
            'gap_to_next', 'weather_condition', 'safety_car', 'track_temp',
            'pit_window', 'opponent_pit_prob', 'sector_delta', 'drs_available',
            'current_lap_time', 'best_lap_time'
        ]
        
        # Handle different shapes of shap_values
        if len(shap_values.shape) > 1:
            importance = np.abs(shap_values[0])
        else:
            importance = np.abs(shap_values)
        
        feature_importance = list(zip(feature_names, importance))
        feature_importance.sort(key=lambda x: x[1], reverse=True)
        
        return feature_importance[:10]  # Top 10 features
    
    def _calculate_confidence(self, observation: np.ndarray) -> float:
        """Calculate decision confidence."""
        # Use model's value function as proxy for confidence
        try:
            value = self.model.policy.predict_values(
                torch.FloatTensor(observation).unsqueeze(0)
            )[0].item()
            
            # Normalize to 0-1 range
            confidence = 1 / (1 + np.exp(-value / 1000))
            return confidence
        except:
            return 0.5  # Default confidence
    
    def generate_strategy_report(self, race_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Generate comprehensive strategy explanation report.
        
        Args:
            race_data: List of observations and actions from a race
            
        Returns:
            Strategy report
        """
        report = {
            'total_decisions': len(race_data),
            'pit_stops': [],
            'critical_decisions': [],
            'strategy_summary': {}
        }
        
        for i, data in enumerate(race_data):
            obs = data['observation']
            action = data['action']
            
            # Check for pit stops
            if action[0] == 1:
                explanation = self.explain_decision(obs)
                report['pit_stops'].append({
                    'lap': obs[0],  # current_lap
                    'explanation': explanation,
                    'top_factors': explanation['feature_importance'][:3]
                })
            
            # Identify critical decisions
            if i > 0:
                prev_obs = race_data[i-1]['observation']
                if abs(obs[7] - prev_obs[7]) < 1.0:  # Gap to leader changed significantly
                    report['critical_decisions'].append({
                        'lap': obs[0],
                        'situation': 'Close racing',
                        'decision': explanation['action']
                    })
        
        # Strategy summary
        report['strategy_summary'] = {
            'total_pit_stops': len(report['pit_stops']),
            'aggressive_moves': sum(1 for d in race_data if d['action'][2] > 8),
            'conservative_moves': sum(1 for d in race_data if d['action'][2] < 3)
        }
        
        return report


class TransferLearning:
    """Transfer learning capabilities for cross-circuit adaptation."""
    
    def __init__(self):
        """Initialize transfer learning module."""
        self.source_models = {}
        self.adaptation_history = []
        
    def store_source_model(self, circuit: str, model_path: str, 
                          performance_metrics: Dict[str, float]):
        """
        Store a source model for transfer learning.
        
        Args:
            circuit: Source circuit
            model_path: Path to model file
            performance_metrics: Model performance metrics
        """
        self.source_models[circuit] = {
            'path': model_path,
            'metrics': performance_metrics,
            'timestamp': datetime.now().isoformat()
        }
    
    def adapt_model(self, source_circuit: str, target_circuit: str,
                    fine_tune_episodes: int = 1000) -> Any:
        """
        Adapt model from source to target circuit.
        
        Args:
            source_circuit: Source circuit
            target_circuit: Target circuit
            fine_tune_episodes: Episodes for fine-tuning
            
        Returns:
            Adapted model
        """
        if source_circuit not in self.source_models:
            raise ValueError(f"No source model for circuit: {source_circuit}")
        
        # Load source model
        source_path = self.source_models[source_circuit]['path']
        model = PPO.load(source_path)
        
        # Create target environment
        target_env = F1StrategyEnv(circuit=target_circuit)
        
        # Freeze lower layers (keep feature extraction)
        self._freeze_layers(model, freeze_ratio=0.5)
        
        # Fine-tune on target circuit
        model.set_env(target_env)
        model.learn(
            total_timesteps=fine_tune_episodes * 50,  # Approximate steps
            reset_num_timesteps=False
        )
        
        # Unfreeze all layers
        self._unfreeze_layers(model)
        
        # Record adaptation
        self.adaptation_history.append({
            'source': source_circuit,
            'target': target_circuit,
            'fine_tune_episodes': fine_tune_episodes,
            'timestamp': datetime.now().isoformat()
        })
        
        return model
    
    def _freeze_layers(self, model, freeze_ratio: float = 0.5):
        """Freeze lower layers of the model."""
        try:
            # Get policy network
            policy_net = model.policy.mlp_extractor
            
            # Freeze specified ratio of layers
            total_layers = len(list(policy_net.parameters()))
            freeze_count = int(total_layers * freeze_ratio)
            
            for i, param in enumerate(policy_net.parameters()):
                if i < freeze_count:
                    param.requires_grad = False
        except:
            logger.warning("Could not freeze layers")
    
    def _unfreeze_layers(self, model):
        """Unfreeze all layers of the model."""
        try:
            for param in model.policy.parameters():
                param.requires_grad = True
        except:
            logger.warning("Could not unfreeze layers")
    
    def cross_circuit_ensemble(self, circuits: List[str], 
                              target_circuit: str) -> Any:
        """
        Create ensemble model from multiple circuits.
        
        Args:
            circuits: List of source circuits
            target_circuit: Target circuit for ensemble
            
        Returns:
            Ensemble model
        """
        models = []
        weights = []
        
        for circuit in circuits:
            if circuit in self.source_models:
                # Load model
                model = PPO.load(self.source_models[circuit]['path'])
                models.append(model)
                
                # Calculate weight based on circuit similarity
                similarity = self._calculate_circuit_similarity(circuit, target_circuit)
                weights.append(similarity)
        
        # Normalize weights
        weights = np.array(weights) / np.sum(weights)
        
        # Create ensemble wrapper
        class EnsembleModel:
            def __init__(self, models, weights):
                self.models = models
                self.weights = weights
            
            def predict(self, observation, deterministic=True):
                """Weighted ensemble prediction."""
                actions = []
                for model, weight in zip(self.models, self.weights):
                    action, _ = model.predict(observation, deterministic=deterministic)
                    actions.append(action * weight)
                
                # Weighted average
                ensemble_action = np.sum(actions, axis=0)
                
                # Discretize for categorical actions
                ensemble_action[0] = int(ensemble_action[0] > 0.5)  # Pit decision
                ensemble_action[1] = int(np.round(ensemble_action[1]))  # Tire choice
                ensemble_action[2] = int(np.round(ensemble_action[2]))  # Pace
                
                return ensemble_action, None
        
        return EnsembleModel(models, weights)
    
    def _calculate_circuit_similarity(self, circuit1: str, circuit2: str) -> float:
        """Calculate similarity between circuits."""
        c1 = config.circuits.get(circuit1, {})
        c2 = config.circuits.get(circuit2, {})
        
        if not c1 or not c2:
            return 0.5  # Default similarity
        
        # Compare circuit characteristics
        features = ['length', 'laps', 'pit_time_loss', 'overtaking_difficulty']
        
        similarity = 0
        for feature in features:
            if feature in c1 and feature in c2:
                # Normalize difference
                diff = abs(c1[feature] - c2[feature])
                max_val = max(c1[feature], c2[feature])
                if max_val > 0:
                    similarity += 1 - (diff / max_val)
        
        return similarity / len(features)
