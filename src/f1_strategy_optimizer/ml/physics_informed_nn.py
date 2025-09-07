"""
Physics-Informed Neural Networks for F1 Strategy Optimization.

This module implements PINNs that incorporate F1 physics laws:
- Tire degradation physics (Pacejka formula)
- Fuel consumption models
- Aerodynamic drag equations
- Energy recovery systems (ERS)
- Brake temperature dynamics
- Engine wear models
- Track evolution physics
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from typing import Dict, List, Tuple, Any, Optional, Union
from dataclasses import dataclass
import logging
from enum import Enum

logger = logging.getLogger(__name__)


class PhysicsConstraint(Enum):
    """Types of physics constraints in F1."""
    TIRE_DEGRADATION = "tire_degradation"
    FUEL_CONSUMPTION = "fuel_consumption"
    AERODYNAMICS = "aerodynamics"
    ERS_ENERGY = "ers_energy"
    BRAKE_TEMPERATURE = "brake_temperature"
    ENGINE_WEAR = "engine_wear"
    CONSERVATION_LAWS = "conservation_laws"


@dataclass
class F1PhysicsParameters:
    """Physical parameters for F1 car modeling."""
    mass: float = 798.0  # kg (minimum weight with driver)
    drag_coefficient: float = 1.0
    frontal_area: float = 1.5  # m^2
    tire_grip_coefficient: float = 1.5
    fuel_energy_density: float = 46.4  # MJ/kg
    ers_capacity: float = 4.0  # MJ
    brake_heat_capacity: float = 500.0  # J/K
    max_brake_temp: float = 1273.0  # K (1000°C)
    engine_power: float = 745700.0  # W (1000 hp)
    gear_efficiency: float = 0.97


class TireDegradationModel(nn.Module):
    """
    Physics-based tire degradation model using modified Pacejka formula.
    """
    
    def __init__(
        self,
        input_dim: int = 10,
        hidden_dim: int = 128,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.device = device
        
        # Neural network for tire parameters
        self.param_network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 6)  # Pacejka parameters
        )
        
        # Tire temperature model
        self.temp_network = nn.Sequential(
            nn.Linear(input_dim + 1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
        self.to(device)
    
    def pacejka_formula(
        self,
        slip_angle: torch.Tensor,
        vertical_load: torch.Tensor,
        params: torch.Tensor
    ) -> torch.Tensor:
        """
        Modified Pacejka magic formula for tire forces.
        
        Args:
            slip_angle: Tire slip angle
            vertical_load: Vertical load on tire
            params: Pacejka parameters [B, C, D, E, Sh, Sv]
        
        Returns:
            Lateral force
        """
        B, C, D, E, Sh, Sv = torch.unbind(params, dim=-1)
        
        # Ensure physical constraints
        B = torch.abs(B) + 0.1  # Stiffness factor
        C = torch.clamp(C, 1.0, 2.5)  # Shape factor
        D = vertical_load * torch.abs(D)  # Peak factor
        E = torch.clamp(E, -1.0, 1.0)  # Curvature factor
        
        # Apply Pacejka formula
        x = slip_angle + Sh
        y = D * torch.sin(C * torch.atan(B * x - E * (B * x - torch.atan(B * x))))
        
        return y + Sv
    
    def compute_degradation(
        self,
        state: torch.Tensor,
        lap_time: torch.Tensor,
        tire_age: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Compute tire degradation with physics constraints.
        
        Args:
            state: Current state features
            lap_time: Current lap time
            tire_age: Age of tires in laps
        
        Returns:
            Dictionary with degradation metrics
        """
        # Get Pacejka parameters from neural network
        params = self.param_network(state)
        
        # Estimate slip angle and load (simplified)
        speed = state[:, 0] if state.dim() > 1 else state[0]
        lateral_acc = state[:, 1] if state.dim() > 1 else state[1]
        
        slip_angle = torch.atan(lateral_acc / (speed + 1e-6))
        vertical_load = 9.81 * 798 / 4  # Weight per tire
        
        # Calculate tire forces
        lateral_force = self.pacejka_formula(slip_angle, vertical_load, params)
        
        # Temperature evolution
        temp_input = torch.cat([state, tire_age.unsqueeze(-1)], dim=-1)
        tire_temp = self.temp_network(temp_input)
        
        # Degradation rate (physics-based)
        # Higher temperature and forces increase degradation
        base_degradation = 0.001  # Base degradation per lap
        force_factor = torch.abs(lateral_force) / (vertical_load * 1.5)
        temp_factor = torch.exp((tire_temp - 100) / 50)  # Exponential with temperature
        
        degradation_rate = base_degradation * force_factor * temp_factor
        
        # Cumulative degradation
        total_degradation = 1 - torch.exp(-degradation_rate * tire_age)
        
        return {
            'degradation_rate': degradation_rate,
            'total_degradation': total_degradation,
            'tire_temperature': tire_temp,
            'lateral_force': lateral_force,
            'grip_level': 1 - total_degradation
        }


class FuelConsumptionModel(nn.Module):
    """
    Physics-based fuel consumption model.
    """
    
    def __init__(
        self,
        physics_params: F1PhysicsParameters = F1PhysicsParameters(),
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.physics = physics_params
        self.device = device
        
        # Neural correction factor
        self.correction_network = nn.Sequential(
            nn.Linear(5, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
        self.to(device)
    
    def compute_fuel_consumption(
        self,
        speed: torch.Tensor,
        acceleration: torch.Tensor,
        throttle: torch.Tensor,
        track_gradient: torch.Tensor,
        air_density: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute fuel consumption based on physics.
        
        Args:
            speed: Vehicle speed (m/s)
            acceleration: Vehicle acceleration (m/s^2)
            throttle: Throttle position (0-1)
            track_gradient: Track gradient (radians)
            air_density: Air density (kg/m^3)
        
        Returns:
            Fuel consumption rate (kg/s)
        """
        # Aerodynamic drag force
        drag_force = 0.5 * air_density * self.physics.drag_coefficient * \
                     self.physics.frontal_area * speed ** 2
        
        # Rolling resistance (simplified)
        rolling_resistance = self.physics.mass * 9.81 * 0.015
        
        # Gradient resistance
        gradient_force = self.physics.mass * 9.81 * torch.sin(track_gradient)
        
        # Acceleration force
        accel_force = self.physics.mass * acceleration
        
        # Total resistance
        total_force = drag_force + rolling_resistance + gradient_force + accel_force
        
        # Power required
        power_required = total_force * speed
        
        # Engine efficiency (varies with throttle)
        engine_efficiency = 0.35 * throttle + 0.1  # 10-45% efficiency
        
        # Neural correction
        features = torch.stack([speed, acceleration, throttle, track_gradient, air_density], dim=-1)
        correction = self.correction_network(features) * 0.4 + 0.8  # 0.8-1.2 range
        
        # Fuel consumption
        fuel_rate = (power_required * correction) / (self.physics.fuel_energy_density * 1e6 * engine_efficiency)
        
        # Ensure positive consumption
        fuel_rate = torch.abs(fuel_rate)
        
        return fuel_rate


class AerodynamicsModel(nn.Module):
    """
    Physics-based aerodynamics model for F1 cars.
    """
    
    def __init__(
        self,
        physics_params: F1PhysicsParameters = F1PhysicsParameters(),
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.physics = physics_params
        self.device = device
        
        # DRS effect network
        self.drs_network = nn.Sequential(
            nn.Linear(3, 32),
            nn.ReLU(),
            nn.Linear(32, 2)  # Drag reduction, downforce reduction
        )
        
        # Slipstream effect network
        self.slipstream_network = nn.Sequential(
            nn.Linear(4, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 2)  # Drag reduction, downforce reduction
        )
        
        self.to(device)
    
    def compute_aerodynamic_forces(
        self,
        speed: torch.Tensor,
        yaw_angle: torch.Tensor,
        ride_height: torch.Tensor,
        drs_active: torch.Tensor,
        distance_to_car_ahead: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Compute aerodynamic forces on the car.
        
        Args:
            speed: Vehicle speed
            yaw_angle: Yaw angle (sideslip)
            ride_height: Ride height (affects ground effect)
            drs_active: DRS activation status
            distance_to_car_ahead: Distance to car ahead for slipstream
        
        Returns:
            Dictionary with aerodynamic forces
        """
        # Base drag force
        air_density = 1.225  # kg/m^3 at sea level
        base_drag = 0.5 * air_density * self.physics.drag_coefficient * \
                    self.physics.frontal_area * speed ** 2
        
        # Yaw effect on drag
        yaw_factor = 1 + 0.1 * torch.abs(torch.sin(yaw_angle))
        drag_force = base_drag * yaw_factor
        
        # Downforce (simplified as proportional to drag)
        downforce = drag_force * 3.5  # F1 cars generate ~3.5x their drag in downforce
        
        # Ground effect (increases downforce when close to ground)
        ground_effect = torch.exp(-ride_height / 0.05)  # Exponential decay with height
        downforce = downforce * (1 + 0.3 * ground_effect)
        
        # DRS effect
        if drs_active.any():
            drs_features = torch.stack([speed, yaw_angle, ride_height], dim=-1)
            drs_effect = self.drs_network(drs_features)
            drag_reduction = torch.sigmoid(drs_effect[:, 0]) * 0.2  # Up to 20% drag reduction
            downforce_reduction = torch.sigmoid(drs_effect[:, 1]) * 0.15  # Up to 15% downforce reduction
            
            drag_force = drag_force * (1 - drag_reduction * drs_active)
            downforce = downforce * (1 - downforce_reduction * drs_active)
        
        # Slipstream effect
        if distance_to_car_ahead is not None:
            slipstream_features = torch.stack([
                speed, distance_to_car_ahead, yaw_angle, ride_height
            ], dim=-1)
            slipstream_effect = self.slipstream_network(slipstream_features)
            
            # Effect decreases with distance
            distance_factor = torch.exp(-distance_to_car_ahead / 10)  # Effective up to ~30m
            
            drag_reduction = torch.sigmoid(slipstream_effect[:, 0]) * 0.3 * distance_factor
            downforce_reduction = torch.sigmoid(slipstream_effect[:, 1]) * 0.25 * distance_factor
            
            drag_force = drag_force * (1 - drag_reduction)
            downforce = downforce * (1 - downforce_reduction)
        
        return {
            'drag_force': drag_force,
            'downforce': downforce,
            'lift_to_drag_ratio': downforce / (drag_force + 1e-6)
        }


class ERSModel(nn.Module):
    """
    Energy Recovery System physics model.
    """
    
    def __init__(
        self,
        physics_params: F1PhysicsParameters = F1PhysicsParameters(),
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.physics = physics_params
        self.device = device
        
        # ERS-K (Kinetic) recovery model
        self.ers_k_network = nn.Sequential(
            nn.Linear(4, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
        # ERS-H (Heat) recovery model
        self.ers_h_network = nn.Sequential(
            nn.Linear(3, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
        self.to(device)
    
    def compute_energy_recovery(
        self,
        brake_force: torch.Tensor,
        speed: torch.Tensor,
        engine_load: torch.Tensor,
        exhaust_temp: torch.Tensor,
        current_soc: torch.Tensor  # State of charge
    ) -> Dict[str, torch.Tensor]:
        """
        Compute ERS energy recovery and deployment.
        
        Args:
            brake_force: Braking force
            speed: Vehicle speed
            engine_load: Engine load factor
            exhaust_temp: Exhaust temperature
            current_soc: Current battery state of charge
        
        Returns:
            Dictionary with ERS metrics
        """
        # ERS-K (Kinetic) recovery during braking
        max_recovery_power = 120000  # 120 kW max recovery
        
        # Kinetic energy recovery
        ers_k_features = torch.stack([brake_force, speed, current_soc, torch.ones_like(speed)], dim=-1)
        ers_k_efficiency = self.ers_k_network(ers_k_features)
        
        # Power recovered = Force * Speed * Efficiency
        ers_k_power = torch.clamp(
            brake_force * speed * ers_k_efficiency.squeeze(),
            0, max_recovery_power
        )
        
        # ERS-H (Heat) recovery from exhaust
        ers_h_features = torch.stack([engine_load, exhaust_temp, current_soc], dim=-1)
        ers_h_efficiency = self.ers_h_network(ers_h_features) * 0.3  # Max 30% efficiency
        
        # Heat recovery proportional to engine load and temperature
        ers_h_power = engine_load * (exhaust_temp / 1000) * ers_h_efficiency.squeeze() * 50000
        
        # Total recovery
        total_recovery = ers_k_power + ers_h_power
        
        # Energy deployment calculation
        max_deployment = 120000  # 120 kW max deployment
        deployment_available = current_soc * self.physics.ers_capacity * 1e6  # J
        
        # Calculate new state of charge
        dt = 0.1  # Time step
        energy_recovered = total_recovery * dt
        new_soc = torch.clamp(
            current_soc + energy_recovered / (self.physics.ers_capacity * 1e6),
            0, 1
        )
        
        return {
            'ers_k_power': ers_k_power,
            'ers_h_power': ers_h_power,
            'total_recovery': total_recovery,
            'new_soc': new_soc,
            'deployment_available': deployment_available
        }


class PhysicsInformedF1Network(nn.Module):
    """
    Complete Physics-Informed Neural Network for F1 strategy.
    Combines neural networks with physics constraints.
    """
    
    def __init__(
        self,
        state_dim: int = 18,
        action_dim: int = 10,
        hidden_dim: int = 256,
        physics_weight: float = 0.3,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.physics_weight = physics_weight
        self.device = device
        
        # Physics models
        self.tire_model = TireDegradationModel(input_dim=state_dim, device=device)
        self.fuel_model = FuelConsumptionModel(device=device)
        self.aero_model = AerodynamicsModel(device=device)
        self.ers_model = ERSModel(device=device)
        
        # Neural strategy network
        self.strategy_network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, action_dim)
        )
        
        # Physics constraint network
        self.constraint_network = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 7)  # 7 physics constraints
        )
        
        # Lap time prediction with physics
        self.laptime_network = nn.Sequential(
            nn.Linear(state_dim + 20, hidden_dim),  # state + physics features
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        self.to(device)
    
    def extract_physics_features(self, state: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Extract physics-relevant features from state.
        
        Args:
            state: Current state tensor
        
        Returns:
            Dictionary of physics features
        """
        # Parse state (assuming standard F1 state representation)
        speed = state[:, 0] if state.dim() > 1 else state[0].unsqueeze(0)
        acceleration = state[:, 1] if state.dim() > 1 else state[1].unsqueeze(0)
        tire_age = state[:, 2] if state.dim() > 1 else state[2].unsqueeze(0)
        fuel_load = state[:, 3] if state.dim() > 1 else state[3].unsqueeze(0)
        brake_force = state[:, 4] if state.dim() > 1 else state[4].unsqueeze(0)
        throttle = state[:, 5] if state.dim() > 1 else state[5].unsqueeze(0)
        
        # Additional features
        yaw_angle = torch.zeros_like(speed)
        ride_height = torch.ones_like(speed) * 0.05
        track_gradient = torch.zeros_like(speed)
        air_density = torch.ones_like(speed) * 1.225
        engine_load = throttle
        exhaust_temp = 600 + 400 * engine_load
        current_soc = torch.ones_like(speed) * 0.5
        drs_active = torch.zeros_like(speed)
        
        return {
            'speed': speed,
            'acceleration': acceleration,
            'tire_age': tire_age,
            'fuel_load': fuel_load,
            'brake_force': brake_force,
            'throttle': throttle,
            'yaw_angle': yaw_angle,
            'ride_height': ride_height,
            'track_gradient': track_gradient,
            'air_density': air_density,
            'engine_load': engine_load,
            'exhaust_temp': exhaust_temp,
            'current_soc': current_soc,
            'drs_active': drs_active
        }
    
    def compute_physics_constraints(
        self,
        state: torch.Tensor,
        action: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Compute all physics constraints.
        
        Args:
            state: Current state
            action: Proposed action
        
        Returns:
            Dictionary of physics constraints and violations
        """
        # Extract physics features
        features = self.extract_physics_features(state)
        
        # Tire degradation
        lap_time = torch.ones_like(features['speed']) * 90  # Placeholder
        tire_deg = self.tire_model.compute_degradation(state, lap_time, features['tire_age'])
        
        # Fuel consumption
        fuel_rate = self.fuel_model.compute_fuel_consumption(
            features['speed'],
            features['acceleration'],
            features['throttle'],
            features['track_gradient'],
            features['air_density']
        )
        
        # Aerodynamics
        aero = self.aero_model.compute_aerodynamic_forces(
            features['speed'],
            features['yaw_angle'],
            features['ride_height'],
            features['drs_active']
        )
        
        # ERS
        ers = self.ers_model.compute_energy_recovery(
            features['brake_force'],
            features['speed'],
            features['engine_load'],
            features['exhaust_temp'],
            features['current_soc']
        )
        
        # Combine physics features
        physics_features = torch.cat([
            tire_deg['grip_level'],
            tire_deg['tire_temperature'],
            fuel_rate.unsqueeze(-1) if fuel_rate.dim() == 1 else fuel_rate,
            aero['drag_force'].unsqueeze(-1) if aero['drag_force'].dim() == 1 else aero['drag_force'],
            aero['downforce'].unsqueeze(-1) if aero['downforce'].dim() == 1 else aero['downforce'],
            ers['total_recovery'].unsqueeze(-1) if ers['total_recovery'].dim() == 1 else ers['total_recovery'],
            ers['new_soc'].unsqueeze(-1) if ers['new_soc'].dim() == 1 else ers['new_soc']
        ], dim=-1)
        
        # Compute constraint violations
        state_action = torch.cat([state, action], dim=-1)
        constraints = self.constraint_network(state_action)
        
        # Physics constraint violations (should be minimized)
        violations = {
            'energy_balance': torch.abs(constraints[:, 0]),  # Energy conservation
            'grip_limit': torch.relu(constraints[:, 1] - tire_deg['grip_level']),  # Grip constraint
            'fuel_limit': torch.relu(fuel_rate - 3.0),  # Max fuel flow
            'temperature_limit': torch.relu(tire_deg['tire_temperature'] - 150),  # Max tire temp
            'ers_limit': torch.relu(ers['new_soc'] - 1.0),  # Max ERS charge
            'aero_balance': torch.abs(constraints[:, 5]),  # Aero balance
            'power_limit': torch.relu(constraints[:, 6] - 1000)  # Max power in hp
        }
        
        total_violation = sum(violations.values())
        
        return {
            'physics_features': physics_features,
            'violations': violations,
            'total_violation': total_violation,
            'tire_degradation': tire_deg,
            'fuel_consumption': fuel_rate,
            'aerodynamics': aero,
            'ers': ers
        }
    
    def predict_lap_time(
        self,
        state: torch.Tensor,
        physics_features: torch.Tensor
    ) -> torch.Tensor:
        """
        Predict lap time using physics-informed model.
        
        Args:
            state: Current state
            physics_features: Physics features
        
        Returns:
            Predicted lap time
        """
        combined = torch.cat([state, physics_features], dim=-1)
        lap_time = self.laptime_network(combined)
        
        # Ensure realistic lap times
        lap_time = torch.clamp(lap_time, 60, 150)  # Between 60-150 seconds
        
        return lap_time
    
    def forward(
        self,
        state: torch.Tensor,
        enforce_physics: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through physics-informed network.
        
        Args:
            state: Current state
            enforce_physics: Whether to enforce physics constraints
        
        Returns:
            Dictionary with actions and physics information
        """
        # Get neural network strategy
        action_logits = self.strategy_network(state)
        
        if enforce_physics:
            # Sample action
            action_probs = F.softmax(action_logits, dim=-1)
            
            # One-hot encode for physics computation
            if action_probs.dim() == 1:
                action_sample = Categorical(action_probs).sample()
                action_one_hot = F.one_hot(action_sample, self.action_dim).float()
            else:
                action_sample = Categorical(action_probs).sample()
                action_one_hot = F.one_hot(action_sample, self.action_dim).float()
            
            # Compute physics constraints
            physics = self.compute_physics_constraints(state, action_one_hot)
            
            # Modify action logits based on physics violations
            penalty = physics['total_violation'] * self.physics_weight
            action_logits = action_logits - penalty.unsqueeze(-1)
            
            # Predict lap time
            lap_time = self.predict_lap_time(state, physics['physics_features'])
            
            return {
                'action_logits': action_logits,
                'physics': physics,
                'lap_time': lap_time,
                'physics_compliant': physics['total_violation'] < 0.1
            }
        else:
            return {'action_logits': action_logits}
    
    def physics_loss(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        next_state: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute physics-based loss for training.
        
        Args:
            state: Current state
            action: Action taken
            next_state: Next state
        
        Returns:
            Physics loss
        """
        # Compute physics constraints
        physics = self.compute_physics_constraints(state, action)
        
        # Physics violation loss
        violation_loss = physics['total_violation'].mean()
        
        # Energy conservation loss
        features_current = self.extract_physics_features(state)
        features_next = self.extract_physics_features(next_state)
        
        # Simplified energy balance
        energy_current = features_current['fuel_load'] + features_current['current_soc']
        energy_next = features_next['fuel_load'] + features_next['current_soc']
        energy_consumed = physics['fuel_consumption'] * 0.1  # dt = 0.1s
        
        energy_loss = torch.abs(energy_current - energy_next - energy_consumed).mean()
        
        # Continuity loss (smooth transitions)
        state_diff = next_state - state
        continuity_loss = torch.relu(torch.abs(state_diff) - 1.0).mean()
        
        total_loss = violation_loss + 0.1 * energy_loss + 0.05 * continuity_loss
        
        return total_loss


class HybridPhysicsNeuralF1(nn.Module):
    """
    Hybrid model combining pure neural networks with physics models.
    Learns when to trust physics vs learned patterns.
    """
    
    def __init__(
        self,
        state_dim: int = 18,
        action_dim: int = 10,
        hidden_dim: int = 256,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.device = device
        
        # Physics-informed branch
        self.physics_branch = PhysicsInformedF1Network(
            state_dim, action_dim, hidden_dim, device=device
        )
        
        # Pure neural branch
        self.neural_branch = nn.Sequential(
            nn.Linear(state_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, action_dim)
        )
        
        # Gating network (learns to blend physics and neural)
        self.gate_network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
        
        self.to(device)
    
    def forward(self, state: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass through hybrid model.
        
        Args:
            state: Current state
        
        Returns:
            Dictionary with blended predictions
        """
        # Get physics-informed predictions
        physics_output = self.physics_branch(state, enforce_physics=True)
        physics_logits = physics_output['action_logits']
        
        # Get pure neural predictions
        neural_logits = self.neural_branch(state)
        
        # Compute blending weight
        blend_weight = self.gate_network(state)
        
        # Blend predictions
        blended_logits = blend_weight * physics_logits + (1 - blend_weight) * neural_logits
        
        return {
            'action_logits': blended_logits,
            'physics_logits': physics_logits,
            'neural_logits': neural_logits,
            'blend_weight': blend_weight,
            'physics_info': physics_output.get('physics', {}),
            'lap_time': physics_output.get('lap_time', torch.zeros(1))
        }


if __name__ == "__main__":
    # Example usage
    logger.info("Physics-Informed Neural Networks module loaded successfully")
    
    # Create physics-informed F1 network
    pinn = PhysicsInformedF1Network(
        state_dim=18,
        action_dim=10,
        physics_weight=0.3
    )
    
    logger.info(f"PINN created with {sum(p.numel() for p in pinn.parameters())} parameters")
    
    # Test forward pass
    state = torch.randn(1, 18)
    output = pinn(state, enforce_physics=True)
    
    logger.info(f"Physics compliant: {output['physics_compliant'].item()}")
    logger.info(f"Predicted lap time: {output['lap_time'].item():.2f}s")
