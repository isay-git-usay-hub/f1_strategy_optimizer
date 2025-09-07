"""
F1 Strategy Optimization Gymnasium Environment.

This module implements a custom Gymnasium environment for training RL agents
to make optimal F1 race strategy decisions including pit stops, tire choices,
and pace management.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, List, Tuple, Any, Optional
import logging
from .config import config
from .data_utils import F1DataManager, get_circuit_characteristics, get_tire_degradation_model

# Set up logging
logger = logging.getLogger(__name__)

class F1StrategyEnv(gym.Env):
    """
    Custom Gymnasium environment for F1 race strategy optimization.

    State Space (18 dimensions):
    - current_lap (0-70)
    - total_laps (race distance)
    - tire_compound (0=soft, 1=medium, 2=hard)
    - tire_age (laps on current tires)
    - tire_wear (0.0-1.0 degradation level)
    - fuel_load (kg remaining)
    - track_position (1-20 grid position)
    - gap_to_leader (seconds)
    - gap_to_next (seconds behind car ahead)
    - weather_condition (0=dry, 1=wet)
    - safety_car_active (boolean)
    - track_temperature (celsius)
    - pit_window_optimal (boolean)
    - opponent_pit_probability (0-1)
    - sector_times_delta (performance vs optimal)
    - drs_available (boolean)
    - lap_time_current (seconds)
    - lap_time_best (seconds)

    Action Space:
    - MultiDiscrete: [2, 3, 11] for [pit_decision, tire_choice, pace_mode]
    - pit_decision: 0=stay_out, 1=pit
    - tire_choice: 0=soft, 1=medium, 2=hard
    - pace_mode: 0-10 scale from conserve to attack
    """

    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': 30}

    def __init__(self, circuit: str = 'silverstone', weather_scenario: str = 'dry',
                 starting_position: int = 10, random_events: bool = True,
                 render_mode: Optional[str] = None):
        """Initialize the F1 strategy environment."""
        super().__init__()

        self.circuit = circuit
        self.weather_scenario = weather_scenario
        self.starting_position = starting_position
        self.random_events = random_events
        self.render_mode = render_mode

        # Load circuit and tire data
        self.circuit_config = get_circuit_characteristics(circuit)
        self.tire_models = get_tire_degradation_model(circuit)

        # Environment configuration
        self.max_laps = self.circuit_config['laps']
        self.pit_time_loss = self.circuit_config['pit_time_loss']
        self.tire_compounds = config.environment_config['tire_compounds']
        self.compound_codes = config.environment_config['tire_compound_codes']

        # Define action and observation spaces
        self._setup_spaces()

        # Initialize state variables
        self._reset_state()

        # Race history tracking
        self.race_history = []
        self.pit_stop_history = []

        # Performance tracking
        self.baseline_lap_time = self._calculate_baseline_lap_time()
        self.current_lap_time = 0.0
        self.best_lap_time = float('inf')

        # Random number generator
        self.np_random = None
        self.seed()

        logger.info(f"F1 Environment initialized: {circuit} ({self.max_laps} laps)")

    def _setup_spaces(self) -> None:
        """Setup action and observation spaces."""
        # Action space: [pit_decision, tire_choice, pace_mode]
        self.action_space = spaces.MultiDiscrete([2, 3, 11])

        # Observation space: 18-dimensional continuous state
        self.observation_space = spaces.Box(
            low=np.array([0, 50, 0, 0, 0.0, 0.0, 1, 0.0, 0.0, 0, 0, 0.0, 0, 0.0, -10.0, 0, 0.0, 0.0]),
            high=np.array([70, 70, 2, 70, 1.0, 110.0, 20, 120.0, 60.0, 1, 1, 50.0, 1, 1.0, 10.0, 1, 200.0, 200.0]),
            dtype=np.float32
        )

    def seed(self, seed: int = None) -> List[int]:
        """Seed the environment's random number generator."""
        self.np_random, seed = gym.utils.seeding.np_random(seed)
        return [seed]

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        """Reset the environment to start a new race."""
        super().reset(seed=seed)
        if seed is not None:
            self.seed(seed)

        # Reset race state
        self._reset_state()

        # Initialize race conditions
        self._initialize_race_conditions()

        # Get initial observation
        observation = self._get_observation()
        info = self._get_info()

        return observation, info

    def _reset_state(self) -> None:
        """Reset all state variables."""
        self.current_lap = 0
        self.total_laps = self.max_laps
        self.tire_compound = 1  # Start with medium tires
        self.tire_age = 0
        self.tire_wear = 0.0
        self.fuel_load = config.environment_config['max_fuel_load']
        self.track_position = self.starting_position
        self.gap_to_leader = (self.starting_position - 1) * 0.3
        self.gap_to_next = 0.3 if self.starting_position > 1 else 0.0
        self.weather_condition = 0  # Start dry
        self.safety_car_active = False
        self.track_temperature = 25.0
        self.pit_window_optimal = False
        self.opponent_pit_probability = 0.1
        self.sector_times_delta = 0.0
        self.drs_available = self.starting_position > 1
        self.current_lap_time = 0.0
        self.best_lap_time = float('inf')

        # Additional state tracking
        self.stint_number = 1
        self.total_pit_stops = 0
        self.race_finished = False
        self.dnf = False
        self.points_scored = 0
        self.final_position = self.starting_position

        # Clear history
        self.race_history = []
        self.pit_stop_history = []

        # Tire strategy tracking
        self.tire_strategy = [(0, self.tire_compound)]  # (lap, compound)

    def _initialize_race_conditions(self) -> None:
        """Initialize race-specific conditions."""
        # Set weather based on scenario
        if self.weather_scenario == 'wet':
            self.weather_condition = 1
            self.track_temperature = 15.0
        elif self.weather_scenario == 'variable':
            self.weather_condition = self.np_random.choice([0, 1], p=[0.7, 0.3])
            self.track_temperature = self.np_random.uniform(15.0, 35.0)
        else:  # dry
            self.weather_condition = 0
            self.track_temperature = self.np_random.uniform(20.0, 40.0)

        # Initialize tire state based on starting compound
        self._update_tire_performance()

    def _get_observation(self) -> np.ndarray:
        """Get current observation."""
        observation = np.array([
            self.current_lap,
            self.total_laps,
            self.tire_compound,
            self.tire_age,
            self.tire_wear,
            self.fuel_load,
            self.track_position,
            self.gap_to_leader,
            self.gap_to_next,
            self.weather_condition,
            float(self.safety_car_active),
            self.track_temperature,
            float(self.pit_window_optimal),
            self.opponent_pit_probability,
            self.sector_times_delta,
            float(self.drs_available),
            self.current_lap_time,
            self.best_lap_time if self.best_lap_time != float('inf') else 0.0
        ], dtype=np.float32)
        
        return observation

    def _get_info(self) -> Dict[str, Any]:
        """Get additional info."""
        return {
            'position': self.track_position,
            'lap': self.current_lap,
            'tire_compound': self.tire_compounds[self.tire_compound],
            'tire_age': self.tire_age,
            'tire_wear': self.tire_wear,
            'fuel_load': self.fuel_load,
            'gap_to_leader': self.gap_to_leader,
            'weather': 'wet' if self.weather_condition == 1 else 'dry',
            'safety_car': self.safety_car_active,
            'pit_stops': self.total_pit_stops,
            'tire_strategy': self.tire_strategy,
            'points': self.points_scored,
            'race_finished': self.race_finished,
            'dnf': self.dnf,
            'current_lap_time': self.current_lap_time,
            'best_lap_time': self.best_lap_time if self.best_lap_time != float('inf') else 0.0
        }

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Execute one step in the environment."""
        if self.race_finished or self.dnf:
            observation = self._get_observation()
            return observation, 0.0, True, False, self._get_info()

        # Parse action
        pit_decision = int(action[0])
        tire_choice = int(action[1])
        pace_mode = int(action[2])

        # Execute pit stop if requested
        pit_stop_executed = False
        if pit_decision == 1:
            pit_stop_executed = self._execute_pit_stop(tire_choice)

        # Advance one lap
        self._advance_lap(pace_mode)

        # Update race dynamics
        self._update_race_dynamics()

        # Calculate reward
        reward = self._calculate_reward(pit_stop_executed, pace_mode)

        # Check if race is finished
        terminated = self.race_finished or self.dnf
        truncated = False  # No truncation in this environment

        # Get observation and info
        observation = self._get_observation()
        info = self._get_info()

        return observation, reward, terminated, truncated, info

    def _execute_pit_stop(self, tire_choice: int) -> bool:
        """Execute a pit stop."""
        # Check if pit stop is valid
        if self.current_lap >= self.total_laps - 1:
            return False  # Can't pit on last lap

        # Apply pit stop time loss
        pit_time = self.pit_time_loss + self.np_random.normal(0, 1)  # Add some randomness
        self.current_lap_time += pit_time

        # Change tires
        self.tire_compound = tire_choice
        self.tire_age = 0
        self.tire_wear = 0.0

        # Update stint
        self.stint_number += 1
        self.total_pit_stops += 1
        self.tire_strategy.append((self.current_lap, tire_choice))

        # Record pit stop
        self.pit_stop_history.append({
            'lap': self.current_lap,
            'tire_compound': tire_choice,
            'pit_time': pit_time
        })

        logger.debug(f"Pit stop executed on lap {self.current_lap}: {self.tire_compounds[tire_choice]} tires")

        return True

    def _advance_lap(self, pace_mode: int) -> None:
        """Advance the race by one lap."""
        self.current_lap += 1

        # Update tire wear
        self.tire_age += 1
        self._update_tire_performance()

        # Calculate lap time based on various factors
        base_lap_time = self.baseline_lap_time
        
        # Tire degradation effect
        tire_factor = 1.0 + (self.tire_wear * 0.1)
        
        # Pace mode effect (0=conservative, 10=aggressive)
        pace_factor = 1.0 - (pace_mode - 5) * 0.01  # Conservative is faster, aggressive is slower
        
        # Fuel load effect (lighter car is faster)
        fuel_factor = 1.0 - (self.fuel_load / config.environment_config['max_fuel_load']) * 0.05
        
        # Weather effect
        weather_factor = 1.0 + (self.weather_condition * 0.1)  # Wet weather slower
        
        # Safety car effect
        sc_factor = 1.5 if self.safety_car_active else 1.0
        
        # Calculate current lap time
        self.current_lap_time = base_lap_time * tire_factor * pace_factor * fuel_factor * weather_factor * sc_factor
        
        # Update best lap time
        if self.current_lap_time < self.best_lap_time:
            self.best_lap_time = self.current_lap_time

        # Update fuel
        fuel_consumption = config.environment_config['fuel_flow_rate'] * (1.0 + (pace_mode - 5) * 0.02)
        self.fuel_load = max(0.0, self.fuel_load - fuel_consumption)

        # Check for DNF
        if self.fuel_load <= 0:
            self.dnf = True
            logger.info("DNF: Out of fuel")

        # Check if race is finished
        if self.current_lap >= self.total_laps:
            self.race_finished = True

    def _update_tire_performance(self) -> None:
        """Update tire performance based on age and compound."""
        # Get tire model for current compound
        compound_name = self.tire_compounds[self.tire_compound]
        tire_model = self.tire_models.get(compound_name, {})
        
        # Calculate degradation based on tire model with increased sensitivity
        degradation_rate = tire_model.get('degradation_rate', 0.02) * config.environment_config.get('tire_degradation_sensitivity', 1.0)
        peak_performance = tire_model.get('peak_performance', 0.95)
        
        # Apply degradation
        self.tire_wear = min(1.0, self.tire_age * degradation_rate)
        
        # Check for tire failure
        if self.tire_wear > config.environment_config['tire_failure_threshold']:
            failure_probability = (self.tire_wear - config.environment_config['tire_failure_threshold']) * 2
            if self.np_random.random() < failure_probability:
                self.dnf = True
                logger.info("DNF: Tire failure")

    def _update_race_dynamics(self) -> None:
        """Update race dynamics including position changes."""
        # Simple position update model
        # In a real implementation, this would be more complex
        
        # Random position changes based on performance
        performance_factor = 1.0 - self.tire_wear + (5 - abs(5 - self.sector_times_delta)) * 0.01
        
        # Add some randomness
        position_change = self.np_random.normal(0, 0.5) * performance_factor
        
        # Update position
        new_position = max(1, min(20, self.track_position + position_change))
        self.track_position = int(round(new_position))
        
        # Update gaps
        self.gap_to_leader = max(0.0, self.gap_to_leader + self.np_random.normal(0, 0.2))
        self.gap_to_next = max(0.0, self.gap_to_next + self.np_random.normal(0, 0.1))
        
        # Update safety car status
        if self.random_events and not self.safety_car_active:
            if self.np_random.random() < config.environment_config['safety_car_probability']:
                self.safety_car_active = True
                logger.info("Safety car deployed")
        elif self.safety_car_active:
            # Safety car for a few laps
            if self.np_random.random() < 0.3:  # 30% chance to end safety car
                self.safety_car_active = False
                logger.info("Safety car in this lap")
        
        # Update pit window optimality based on tire wear and lap
        optimal_window = config.environment_config['optimal_pit_window']
        if (optimal_window[0] <= self.current_lap <= optimal_window[1] and 
            self.tire_wear > 0.4):  # Increased threshold for better timing
            self.pit_window_optimal = True
        else:
            self.pit_window_optimal = False

    def _calculate_reward(self, pit_stop_executed: bool, pace_mode: int) -> float:
        """Calculate reward for the current step."""
        reward = 0.0

        # Position improvement reward - increased significantly for better performance
        position_improvement = self.starting_position - self.track_position
        reward += position_improvement * config.rewards['position_improvement']

        # Enhanced position-based rewards for podium finishes
        if self.track_position <= 3:
            # Podium bonus - significantly increased to encourage podium finishes
            reward += config.rewards['podium_bonus'] * (4 - self.track_position)  # More for 1st place
        elif self.track_position <= 10:
            # Points finish bonus
            reward += config.rewards['points_finish_bonus']
        
        # Lap time performance reward - adjusted for better sensitivity
        if self.current_lap_time > 0:
            time_diff = self.baseline_lap_time - self.current_lap_time
            reward += time_diff * config.rewards['lap_time_performance']

        # Pit timing efficiency reward - enhanced for better pit stop strategy
        if pit_stop_executed:
            # Reward for pitting at optimal time
            if self.pit_window_optimal:
                reward += config.rewards['pit_timing_efficiency']
            else:
                reward += config.rewards['pit_penalty']

        # Enhanced tire management reward - more significant for efficient strategies
        if self.tire_wear < 0.6:  # Reduced threshold for better tire management
            reward += config.rewards['tire_management_score']
        elif self.tire_wear > 0.8:  # Penalty for excessive tire wear
            reward -= config.rewards['tire_management_score'] * 0.5

        # Fuel efficiency reward
        fuel_efficiency = self.fuel_load / config.environment_config['max_fuel_load']
        reward += fuel_efficiency * config.rewards['fuel_efficiency']

        # Pit stop efficiency - penalize excessive pit stops
        if self.total_pit_stops > 3:  # More aggressive penalty for too many pit stops
            reward -= (self.total_pit_stops - 3) * config.rewards['excessive_pit_stop_penalty']

        # Finish bonus
        if self.race_finished:
            reward += config.rewards['finish_bonus']
            
            # Points based on finishing position - enhanced point system
            points_system = [25, 18, 15, 12, 10, 8, 6, 4, 2, 1]  # F1 points
            if self.track_position <= len(points_system):
                self.points_scored = points_system[self.track_position - 1]
                reward += self.points_scored * config.rewards['points_multiplier']
            
            # Win bonus - increased for stronger incentive
            if self.track_position == 1:
                reward += config.rewards['win_bonus']

        # Safety violations penalty
        if self.dnf:
            reward += config.rewards['safety_violations']

        return reward

    def _calculate_baseline_lap_time(self) -> float:
        """Calculate baseline lap time for the circuit."""
        # Base time based on circuit characteristics
        base_time = 90.0  # Default
        
        # Adjust based on circuit length and characteristics
        if 'length' in self.circuit_config:
            # Rough calculation: longer circuits generally have longer lap times
            base_time = 60.0 + (self.circuit_config['length'] * 20)
        
        return base_time

    def render(self) -> Optional[np.ndarray]:
        """Render the environment."""
        if self.render_mode == "human":
            print(f"Lap {self.current_lap}/{self.total_laps} - "
                  f"Position: P{self.track_position} - "
                  f"Tire: {self.tire_compounds[self.tire_compound]} ({self.tire_age} laps) - "
                  f"Fuel: {self.fuel_load:.1f}kg")
        elif self.render_mode == "rgb_array":
            # Return a dummy RGB array for visualization
            return np.zeros((400, 600, 3), dtype=np.uint8)
        
        return None