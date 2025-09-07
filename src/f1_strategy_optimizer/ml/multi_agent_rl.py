"""
Multi-Agent Reinforcement Learning for F1 Strategy Optimization.

This module implements MARL algorithms for full grid simulation including:
- QMIX: Cooperative multi-agent learning
- MADDPG: Multi-agent deep deterministic policy gradient  
- CommNet: Communication between agents
- Opponent modeling with self-play
- Nash equilibrium strategies
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical, Normal
import numpy as np
from typing import Dict, List, Tuple, Any, Optional, Union
from dataclasses import dataclass
from collections import deque
import gymnasium as gym
from gymnasium import spaces
import logging
from enum import Enum

logger = logging.getLogger(__name__)


class AgentType(Enum):
    """Types of agents in the multi-agent system."""
    LEARNING = "learning"
    OPPONENT = "opponent"
    TEAMMATE = "teammate"
    SAFETY_CAR = "safety_car"


@dataclass
class AgentState:
    """State representation for a single agent."""
    position: int
    lap: int
    tire_compound: int
    tire_age: int
    tire_wear: float
    fuel_load: float
    gap_to_leader: float
    gap_to_next: float
    is_pitting: bool
    team_id: int
    driver_skill: float
    car_performance: float


# ========================= Multi-Agent F1 Environment =========================

class MultiAgentF1Env(gym.Env):
    """
    Multi-agent F1 environment for full grid simulation.
    Supports 20 cars with different strategies and interactions.
    """
    
    def __init__(
        self,
        n_agents: int = 20,
        circuit: str = 'silverstone',
        weather: str = 'dry',
        enable_communication: bool = True,
        enable_slipstream: bool = True,
        enable_blocking: bool = True,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.n_agents = n_agents
        self.circuit = circuit
        self.weather = weather
        self.enable_communication = enable_communication
        self.enable_slipstream = enable_slipstream
        self.enable_blocking = enable_blocking
        self.device = device
        
        # Environment parameters
        self.total_laps = 52  # Example for Silverstone
        self.pit_time_loss = 25.0  # seconds
        self.slipstream_benefit = 0.3  # seconds per lap
        self.blocking_penalty = 0.2  # seconds per lap
        
        # Agent states
        self.agents = [AgentState(
            position=i+1,
            lap=0,
            tire_compound=1,  # Medium
            tire_age=0,
            tire_wear=0.0,
            fuel_load=100.0,
            gap_to_leader=i * 0.5,
            gap_to_next=0.5 if i > 0 else 0.0,
            is_pitting=False,
            team_id=i // 2,  # 2 cars per team
            driver_skill=np.random.uniform(0.9, 1.1),
            car_performance=np.random.uniform(0.95, 1.05)
        ) for i in range(n_agents)]
        
        # Action and observation spaces for each agent
        self.action_spaces = [
            spaces.MultiDiscrete([2, 3, 11])  # pit, tire, pace
            for _ in range(n_agents)
        ]
        
        self.observation_spaces = [
            spaces.Box(low=-np.inf, high=np.inf, shape=(30,), dtype=np.float32)
            for _ in range(n_agents)
        ]
        
        # Interaction matrix for agent relationships
        self.interaction_matrix = np.zeros((n_agents, n_agents))
        
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None):
        """Reset the multi-agent environment."""
        super().reset(seed=seed)
        
        # Reset all agents
        for i, agent in enumerate(self.agents):
            agent.position = i + 1
            agent.lap = 0
            agent.tire_compound = 1
            agent.tire_age = 0
            agent.tire_wear = 0.0
            agent.fuel_load = 100.0
            agent.gap_to_leader = i * 0.5
            agent.gap_to_next = 0.5 if i > 0 else 0.0
            agent.is_pitting = False
        
        observations = [self._get_observation(i) for i in range(self.n_agents)]
        info = {"agents": self.agents}
        
        return observations, info
    
    def step(self, actions: List[np.ndarray]):
        """Execute actions for all agents."""
        rewards = []
        dones = []
        
        # Process pit stops first
        for i, action in enumerate(actions):
            if action[0] == 1:  # Pit decision
                self._process_pit_stop(i, action[1])
        
        # Update positions based on pace and interactions
        self._update_positions(actions)
        
        # Calculate interactions (slipstream, blocking)
        if self.enable_slipstream or self.enable_blocking:
            self._calculate_interactions()
        
        # Update tire and fuel
        for i, agent in enumerate(self.agents):
            agent.tire_age += 1
            agent.tire_wear = min(1.0, agent.tire_wear + 0.015)
            agent.fuel_load = max(0.0, agent.fuel_load - 1.5)
            agent.lap += 1
            
            # Calculate reward
            reward = self._calculate_reward(i)
            rewards.append(reward)
            
            # Check if race finished
            done = agent.lap >= self.total_laps
            dones.append(done)
        
        observations = [self._get_observation(i) for i in range(self.n_agents)]
        info = {"agents": self.agents, "interactions": self.interaction_matrix}
        
        return observations, rewards, dones, False, info
    
    def _get_observation(self, agent_idx: int) -> np.ndarray:
        """Get observation for a specific agent."""
        agent = self.agents[agent_idx]
        
        # Own state
        own_state = [
            agent.position / self.n_agents,
            agent.lap / self.total_laps,
            agent.tire_compound / 2,
            agent.tire_age / 30,
            agent.tire_wear,
            agent.fuel_load / 100,
            agent.gap_to_leader / 100,
            agent.gap_to_next / 10,
            float(agent.is_pitting),
            agent.driver_skill,
            agent.car_performance
        ]
        
        # Nearby agents (front and back)
        nearby_agents = []
        for offset in [-2, -1, 1, 2]:
            idx = agent.position - 1 + offset
            if 0 <= idx < self.n_agents and idx != agent_idx:
                other = self.agents[idx]
                nearby_agents.extend([
                    other.position / self.n_agents,
                    other.tire_wear,
                    float(other.is_pitting),
                    (other.lap - agent.lap) / 10
                ])
            else:
                nearby_agents.extend([0, 0, 0, 0])
        
        # Team mate information
        teammate_idx = agent_idx + 1 if agent_idx % 2 == 0 else agent_idx - 1
        if 0 <= teammate_idx < self.n_agents:
            teammate = self.agents[teammate_idx]
            teammate_info = [
                teammate.position / self.n_agents,
                teammate.tire_wear,
                float(teammate.is_pitting)
            ]
        else:
            teammate_info = [0, 0, 0]
        
        return np.array(own_state + nearby_agents + teammate_info, dtype=np.float32)
    
    def _process_pit_stop(self, agent_idx: int, tire_choice: int):
        """Process pit stop for an agent."""
        agent = self.agents[agent_idx]
        agent.is_pitting = True
        agent.tire_compound = tire_choice
        agent.tire_age = 0
        agent.tire_wear = 0.0
        
        # Add pit time to gap
        agent.gap_to_leader += self.pit_time_loss
    
    def _update_positions(self, actions: List[np.ndarray]):
        """Update agent positions based on pace and performance."""
        lap_times = []
        
        for i, agent in enumerate(self.agents):
            # Base lap time
            base_time = 90.0  # seconds
            
            # Tire performance factor
            tire_factor = 1.0 + agent.tire_wear * 0.05
            
            # Fuel factor
            fuel_factor = 1.0 - (agent.fuel_load / 100) * 0.01
            
            # Pace factor from action
            pace = actions[i][2] / 10.0  # 0 to 1
            pace_factor = 0.98 + pace * 0.04  # 0.98 to 1.02
            
            # Driver and car factors
            performance_factor = agent.driver_skill * agent.car_performance
            
            # Calculate lap time
            lap_time = base_time * tire_factor * fuel_factor * pace_factor / performance_factor
            
            if agent.is_pitting:
                lap_time += self.pit_time_loss
                agent.is_pitting = False
            
            lap_times.append((i, lap_time))
        
        # Sort by lap time to update positions
        lap_times.sort(key=lambda x: x[1])
        
        for new_pos, (agent_idx, lap_time) in enumerate(lap_times):
            self.agents[agent_idx].position = new_pos + 1
        
        # Update gaps
        self._update_gaps()
    
    def _update_gaps(self):
        """Update gaps between agents."""
        sorted_agents = sorted(self.agents, key=lambda x: x.position)
        
        for i, agent in enumerate(sorted_agents):
            if i == 0:
                agent.gap_to_leader = 0.0
                agent.gap_to_next = 0.0
            else:
                agent.gap_to_leader = sum(a.gap_to_next for a in sorted_agents[:i])
                if i < len(sorted_agents) - 1:
                    agent.gap_to_next = np.random.uniform(0.5, 2.0)
                else:
                    agent.gap_to_next = 0.0
    
    def _calculate_interactions(self):
        """Calculate agent interactions (slipstream, blocking)."""
        self.interaction_matrix = np.zeros((self.n_agents, self.n_agents))
        
        for i, agent_i in enumerate(self.agents):
            for j, agent_j in enumerate(self.agents):
                if i != j:
                    # Check for slipstream
                    if self.enable_slipstream:
                        if agent_j.position == agent_i.position - 1:  # Car ahead
                            if agent_i.gap_to_next < 1.0:  # Within 1 second
                                self.interaction_matrix[i, j] = self.slipstream_benefit
                    
                    # Check for blocking
                    if self.enable_blocking:
                        if agent_j.position == agent_i.position + 1:  # Car behind
                            if agent_j.gap_to_next < 0.5:  # Very close
                                self.interaction_matrix[i, j] = -self.blocking_penalty
    
    def _calculate_reward(self, agent_idx: int) -> float:
        """Calculate reward for an agent."""
        agent = self.agents[agent_idx]
        
        # Position reward
        position_reward = (self.n_agents - agent.position + 1) / self.n_agents * 10
        
        # Progress reward
        progress_reward = agent.lap / self.total_laps * 5
        
        # Tire management reward
        tire_reward = -agent.tire_wear * 2
        
        # Interaction rewards
        interaction_reward = np.sum(self.interaction_matrix[agent_idx, :])
        
        return position_reward + progress_reward + tire_reward + interaction_reward


# ========================= QMIX =========================

class QMIX(nn.Module):
    """
    QMIX: Monotonic Value Function Factorisation for Deep Multi-Agent RL.
    Learns centralized Q-function with decentralized policies.
    """
    
    def __init__(
        self,
        n_agents: int,
        state_dim: int,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        hypernet_hidden: int = 64,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.n_agents = n_agents
        self.state_dim = state_dim
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.device = device
        
        # Individual agent Q-networks
        self.agent_networks = nn.ModuleList([
            self._build_agent_network(obs_dim, action_dim, hidden_dim)
            for _ in range(n_agents)
        ])
        
        # Mixing network
        self.hyper_w1 = nn.Sequential(
            nn.Linear(state_dim, hypernet_hidden),
            nn.ReLU(),
            nn.Linear(hypernet_hidden, n_agents * 32)
        )
        
        self.hyper_w2 = nn.Sequential(
            nn.Linear(state_dim, hypernet_hidden),
            nn.ReLU(),
            nn.Linear(hypernet_hidden, 32)
        )
        
        self.hyper_b1 = nn.Linear(state_dim, 32)
        self.hyper_b2 = nn.Sequential(
            nn.Linear(state_dim, hypernet_hidden),
            nn.ReLU(),
            nn.Linear(hypernet_hidden, 1)
        )
        
        self.to(device)
    
    def _build_agent_network(self, obs_dim: int, action_dim: int, hidden_dim: int):
        """Build individual agent Q-network."""
        return nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
    
    def forward(self, observations: torch.Tensor, state: torch.Tensor):
        """
        Forward pass through QMIX.
        
        Args:
            observations: (batch, n_agents, obs_dim)
            state: (batch, state_dim)
        
        Returns:
            q_total: (batch, 1)
            q_values: (batch, n_agents, action_dim)
        """
        batch_size = observations.size(0)
        
        # Get individual Q-values
        q_values = []
        for i in range(self.n_agents):
            agent_obs = observations[:, i, :]
            agent_q = self.agent_networks[i](agent_obs)
            q_values.append(agent_q)
        
        q_values = torch.stack(q_values, dim=1)  # (batch, n_agents, action_dim)
        
        # Get chosen actions' Q-values
        chosen_action_q_values = q_values.max(dim=-1)[0]  # (batch, n_agents)
        
        # Mixing network
        w1 = torch.abs(self.hyper_w1(state))
        w1 = w1.view(batch_size, self.n_agents, 32)
        
        b1 = self.hyper_b1(state)
        b1 = b1.view(batch_size, 1, 32)
        
        w2 = torch.abs(self.hyper_w2(state))
        w2 = w2.view(batch_size, 32, 1)
        
        b2 = self.hyper_b2(state)
        b2 = b2.view(batch_size, 1, 1)
        
        # Forward through mixing network
        hidden = F.elu(torch.bmm(chosen_action_q_values.unsqueeze(1), w1) + b1)
        q_total = torch.bmm(hidden, w2) + b2
        
        return q_total.squeeze(-1).squeeze(-1), q_values


# ========================= MADDPG =========================

class MADDPG(nn.Module):
    """
    Multi-Agent Deep Deterministic Policy Gradient.
    Centralized training with decentralized execution.
    """
    
    def __init__(
        self,
        n_agents: int,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.n_agents = n_agents
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.device = device
        
        # Actor networks (decentralized)
        self.actors = nn.ModuleList([
            self._build_actor(obs_dim, action_dim, hidden_dim)
            for _ in range(n_agents)
        ])
        
        # Critic networks (centralized)
        critic_input_dim = n_agents * (obs_dim + action_dim)
        self.critics = nn.ModuleList([
            self._build_critic(critic_input_dim, hidden_dim)
            for _ in range(n_agents)
        ])
        
        # Target networks
        self.target_actors = nn.ModuleList([
            self._build_actor(obs_dim, action_dim, hidden_dim)
            for _ in range(n_agents)
        ])
        
        self.target_critics = nn.ModuleList([
            self._build_critic(critic_input_dim, hidden_dim)
            for _ in range(n_agents)
        ])
        
        # Initialize target networks
        self._update_target_networks(tau=1.0)
        
        self.to(device)
    
    def _build_actor(self, obs_dim: int, action_dim: int, hidden_dim: int):
        """Build actor network."""
        return nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Softmax(dim=-1)
        )
    
    def _build_critic(self, input_dim: int, hidden_dim: int):
        """Build critic network."""
        return nn.Sequential(
            nn.Linear(input_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def get_actions(self, observations: torch.Tensor, add_noise: bool = False):
        """Get actions from all agents."""
        actions = []
        for i in range(self.n_agents):
            obs = observations[:, i, :]
            action = self.actors[i](obs)
            
            if add_noise:
                noise = torch.randn_like(action) * 0.1
                action = action + noise
                action = F.softmax(action, dim=-1)
            
            actions.append(action)
        
        return torch.stack(actions, dim=1)
    
    def get_q_values(self, observations: torch.Tensor, actions: torch.Tensor):
        """Get Q-values from centralized critics."""
        batch_size = observations.size(0)
        
        # Flatten observations and actions for centralized critics
        obs_flat = observations.view(batch_size, -1)
        act_flat = actions.view(batch_size, -1)
        critic_input = torch.cat([obs_flat, act_flat], dim=-1)
        
        q_values = []
        for i in range(self.n_agents):
            q = self.critics[i](critic_input)
            q_values.append(q)
        
        return torch.stack(q_values, dim=1).squeeze(-1)
    
    def _update_target_networks(self, tau: float = 0.01):
        """Soft update of target networks."""
        for target_actor, actor in zip(self.target_actors, self.actors):
            for target_param, param in zip(target_actor.parameters(), actor.parameters()):
                target_param.data.copy_(tau * param.data + (1.0 - tau) * target_param.data)
        
        for target_critic, critic in zip(self.target_critics, self.critics):
            for target_param, param in zip(target_critic.parameters(), critic.parameters()):
                target_param.data.copy_(tau * param.data + (1.0 - tau) * target_param.data)


# ========================= CommNet =========================

class CommNet(nn.Module):
    """
    Communication Network for Multi-Agent RL.
    Agents can share information through communication channels.
    """
    
    def __init__(
        self,
        n_agents: int,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        comm_dim: int = 128,
        n_comm_rounds: int = 2,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.n_agents = n_agents
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.comm_dim = comm_dim
        self.n_comm_rounds = n_comm_rounds
        self.device = device
        
        # Observation encoder
        self.obs_encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Communication module
        self.comm_encoder = nn.Linear(hidden_dim, comm_dim)
        self.comm_decoder = nn.Linear(comm_dim, hidden_dim)
        
        # GRU for processing communications
        self.comm_gru = nn.GRU(hidden_dim + comm_dim, hidden_dim, batch_first=True)
        
        # Action decoder
        self.action_decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
        
        self.to(device)
    
    def forward(self, observations: torch.Tensor):
        """
        Forward pass with communication.
        
        Args:
            observations: (batch, n_agents, obs_dim)
        
        Returns:
            actions: (batch, n_agents, action_dim)
            communications: List of communication tensors
        """
        batch_size = observations.size(0)
        
        # Encode observations
        hidden_states = []
        for i in range(self.n_agents):
            obs = observations[:, i, :]
            hidden = self.obs_encoder(obs)
            hidden_states.append(hidden)
        
        hidden_states = torch.stack(hidden_states, dim=1)  # (batch, n_agents, hidden_dim)
        
        # Communication rounds
        communications = []
        for round_idx in range(self.n_comm_rounds):
            # Generate communications
            comm_messages = []
            for i in range(self.n_agents):
                hidden = hidden_states[:, i, :]
                comm = self.comm_encoder(hidden)
                comm_messages.append(comm)
            
            comm_messages = torch.stack(comm_messages, dim=1)  # (batch, n_agents, comm_dim)
            communications.append(comm_messages)
            
            # Aggregate communications (mean pooling excluding self)
            aggregated_comm = []
            for i in range(self.n_agents):
                mask = torch.ones(self.n_agents, dtype=torch.bool)
                mask[i] = False
                other_comms = comm_messages[:, mask, :].mean(dim=1)
                aggregated_comm.append(other_comms)
            
            aggregated_comm = torch.stack(aggregated_comm, dim=1)  # (batch, n_agents, comm_dim)
            
            # Update hidden states with communications
            gru_input = torch.cat([hidden_states, aggregated_comm], dim=-1)
            hidden_states, _ = self.comm_gru(gru_input)
        
        # Decode actions
        actions = []
        for i in range(self.n_agents):
            hidden = hidden_states[:, i, :]
            action = self.action_decoder(hidden)
            actions.append(action)
        
        actions = torch.stack(actions, dim=1)  # (batch, n_agents, action_dim)
        
        return actions, communications


# ========================= Opponent Modeling =========================

class OpponentModel(nn.Module):
    """
    Opponent modeling for predicting other agents' behaviors.
    Uses self-play and learning from demonstrations.
    """
    
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        n_opponents: int = 19,
        history_length: int = 10,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.n_opponents = n_opponents
        self.history_length = history_length
        self.device = device
        
        # LSTM for modeling opponent history
        self.lstm = nn.LSTM(
            obs_dim + action_dim,
            hidden_dim,
            num_layers=2,
            batch_first=True
        )
        
        # Opponent type classifier
        self.type_classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 5)  # 5 opponent types
        )
        
        # Action predictor
        self.action_predictor = nn.Sequential(
            nn.Linear(hidden_dim + 5, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
        
        # Value estimator
        self.value_estimator = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        self.to(device)
    
    def forward(self, opponent_history: torch.Tensor):
        """
        Predict opponent actions and values.
        
        Args:
            opponent_history: (batch, n_opponents, history_length, obs_dim + action_dim)
        
        Returns:
            predicted_actions: (batch, n_opponents, action_dim)
            opponent_types: (batch, n_opponents, 5)
            opponent_values: (batch, n_opponents, 1)
        """
        batch_size = opponent_history.size(0)
        
        predicted_actions = []
        opponent_types = []
        opponent_values = []
        
        for i in range(self.n_opponents):
            # Process opponent history
            history = opponent_history[:, i, :, :]
            lstm_out, (h_n, c_n) = self.lstm(history)
            
            # Use last hidden state
            hidden = h_n[-1]
            
            # Classify opponent type
            opp_type = self.type_classifier(hidden)
            opponent_types.append(opp_type)
            
            # Predict action
            action_input = torch.cat([hidden, F.softmax(opp_type, dim=-1)], dim=-1)
            action = self.action_predictor(action_input)
            predicted_actions.append(action)
            
            # Estimate value
            value = self.value_estimator(hidden)
            opponent_values.append(value)
        
        predicted_actions = torch.stack(predicted_actions, dim=1)
        opponent_types = torch.stack(opponent_types, dim=1)
        opponent_values = torch.stack(opponent_values, dim=1)
        
        return predicted_actions, opponent_types, opponent_values


# ========================= Nash Equilibrium Solver =========================

class NashEquilibriumSolver(nn.Module):
    """
    Computes Nash equilibrium strategies for multi-agent racing.
    Uses iterative best response and fictitious play.
    """
    
    def __init__(
        self,
        n_agents: int,
        action_dim: int,
        hidden_dim: int = 256,
        n_iterations: int = 100,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.n_agents = n_agents
        self.action_dim = action_dim
        self.n_iterations = n_iterations
        self.device = device
        
        # Strategy networks for each agent
        self.strategy_networks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(n_agents * action_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, action_dim),
                nn.Softmax(dim=-1)
            )
            for _ in range(n_agents)
        ])
        
        # Value networks for Nash-VI
        self.value_networks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(n_agents * action_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1)
            )
            for _ in range(n_agents)
        ])
        
        self.to(device)
    
    def compute_best_response(self, agent_idx: int, opponent_strategies: torch.Tensor):
        """Compute best response for an agent given opponent strategies."""
        # Flatten opponent strategies
        opp_flat = opponent_strategies.view(opponent_strategies.size(0), -1)
        
        # Compute best response
        best_response = self.strategy_networks[agent_idx](opp_flat)
        
        return best_response
    
    def fictitious_play(self, payoff_matrix: torch.Tensor):
        """
        Compute Nash equilibrium using fictitious play.
        
        Args:
            payoff_matrix: (n_agents, action_dim^n_agents) payoff matrix
        
        Returns:
            equilibrium_strategies: (n_agents, action_dim)
        """
        # Initialize uniform strategies
        strategies = torch.ones(self.n_agents, self.action_dim) / self.action_dim
        strategies = strategies.to(self.device)
        
        # History of strategies
        strategy_history = torch.zeros(self.n_agents, self.action_dim).to(self.device)
        
        for iteration in range(self.n_iterations):
            new_strategies = torch.zeros_like(strategies)
            
            for i in range(self.n_agents):
                # Compute expected payoff for each action
                expected_payoffs = torch.zeros(self.action_dim).to(self.device)
                
                for a in range(self.action_dim):
                    # Expected payoff for action a
                    payoff = 0.0
                    for opp_actions in range(self.action_dim ** (self.n_agents - 1)):
                        # Convert to multi-index
                        opp_action_indices = []
                        temp = opp_actions
                        for j in range(self.n_agents):
                            if j != i:
                                opp_action_indices.append(temp % self.action_dim)
                                temp //= self.action_dim
                        
                        # Compute probability of opponent actions
                        prob = 1.0
                        opp_idx = 0
                        for j in range(self.n_agents):
                            if j != i:
                                prob *= strategies[j, opp_action_indices[opp_idx]]
                                opp_idx += 1
                        
                        # Add to expected payoff
                        action_profile_idx = a * (self.action_dim ** (self.n_agents - 1)) + opp_actions
                        payoff += prob * payoff_matrix[i, action_profile_idx]
                    
                    expected_payoffs[a] = payoff
                
                # Best response
                best_action = torch.argmax(expected_payoffs)
                new_strategies[i, best_action] = 1.0
            
            # Update strategy history (fictitious play)
            strategy_history = strategy_history + new_strategies
            strategies = strategy_history / (iteration + 1)
        
        return strategies
    
    def forward(self, game_state: torch.Tensor):
        """
        Compute Nash equilibrium strategies for current game state.
        
        Args:
            game_state: (batch, game_state_dim)
        
        Returns:
            equilibrium_strategies: (batch, n_agents, action_dim)
        """
        batch_size = game_state.size(0)
        equilibrium_strategies = []
        
        for b in range(batch_size):
            # Initialize strategies
            strategies = torch.ones(self.n_agents, self.action_dim) / self.action_dim
            strategies = strategies.to(self.device)
            
            # Iterative best response
            for _ in range(self.n_iterations):
                new_strategies = []
                
                for i in range(self.n_agents):
                    # Get opponent strategies
                    opp_strategies = strategies[torch.arange(self.n_agents) != i]
                    
                    # Compute best response
                    best_response = self.compute_best_response(i, opp_strategies.unsqueeze(0))
                    new_strategies.append(best_response.squeeze(0))
                
                strategies = torch.stack(new_strategies)
            
            equilibrium_strategies.append(strategies)
        
        return torch.stack(equilibrium_strategies)


# ========================= Self-Play Training =========================

class SelfPlayTrainer:
    """
    Self-play training for multi-agent F1 strategies.
    Maintains a pool of past policies for diverse training.
    """
    
    def __init__(
        self,
        env: MultiAgentF1Env,
        n_agents: int,
        obs_dim: int,
        action_dim: int,
        pool_size: int = 50,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.env = env
        self.n_agents = n_agents
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.pool_size = pool_size
        self.device = device
        
        # Policy pool
        self.policy_pool = deque(maxlen=pool_size)
        
        # Current learning agents
        self.learning_agents = MADDPG(n_agents, obs_dim, action_dim, device=device)
        
        # Opponent model
        self.opponent_model = OpponentModel(obs_dim, action_dim, device=device)
        
        # Nash solver
        self.nash_solver = NashEquilibriumSolver(n_agents, action_dim, device=device)
        
        # Optimizers
        self.actor_optimizers = [
            optim.Adam(actor.parameters(), lr=1e-4)
            for actor in self.learning_agents.actors
        ]
        
        self.critic_optimizers = [
            optim.Adam(critic.parameters(), lr=3e-4)
            for critic in self.learning_agents.critics
        ]
        
        self.opponent_optimizer = optim.Adam(self.opponent_model.parameters(), lr=3e-4)
    
    def select_opponents(self):
        """Select opponents from policy pool."""
        if len(self.policy_pool) == 0:
            # Use current policy if pool is empty
            return self.learning_agents
        
        # Randomly select from pool
        idx = np.random.randint(0, len(self.policy_pool))
        return self.policy_pool[idx]
    
    def train_step(self, batch: Dict[str, torch.Tensor]):
        """Single training step for self-play."""
        observations = batch['observations'].to(self.device)
        actions = batch['actions'].to(self.device)
        rewards = batch['rewards'].to(self.device)
        next_observations = batch['next_observations'].to(self.device)
        dones = batch['dones'].to(self.device)
        
        batch_size = observations.size(0)
        
        # Train critics
        with torch.no_grad():
            next_actions = self.learning_agents.get_actions(next_observations)
            next_q_values = self.learning_agents.get_q_values(next_observations, next_actions)
            target_q_values = rewards + 0.99 * (1 - dones) * next_q_values
        
        current_q_values = self.learning_agents.get_q_values(observations, actions)
        
        critic_losses = []
        for i in range(self.n_agents):
            critic_loss = F.mse_loss(current_q_values[:, i], target_q_values[:, i])
            
            self.critic_optimizers[i].zero_grad()
            critic_loss.backward(retain_graph=True)
            self.critic_optimizers[i].step()
            
            critic_losses.append(critic_loss.item())
        
        # Train actors
        predicted_actions = self.learning_agents.get_actions(observations)
        actor_q_values = self.learning_agents.get_q_values(observations, predicted_actions)
        
        actor_losses = []
        for i in range(self.n_agents):
            actor_loss = -actor_q_values[:, i].mean()
            
            self.actor_optimizers[i].zero_grad()
            actor_loss.backward(retain_graph=True)
            self.actor_optimizers[i].step()
            
            actor_losses.append(actor_loss.item())
        
        # Update target networks
        self.learning_agents._update_target_networks()
        
        # Train opponent model
        if 'opponent_history' in batch:
            opponent_history = batch['opponent_history'].to(self.device)
            true_opponent_actions = batch['true_opponent_actions'].to(self.device)
            
            predicted_actions, _, _ = self.opponent_model(opponent_history)
            opponent_loss = F.cross_entropy(
                predicted_actions.view(-1, self.action_dim),
                true_opponent_actions.view(-1)
            )
            
            self.opponent_optimizer.zero_grad()
            opponent_loss.backward()
            self.opponent_optimizer.step()
        
        return {
            'critic_losses': critic_losses,
            'actor_losses': actor_losses,
            'opponent_loss': opponent_loss.item() if 'opponent_history' in batch else 0
        }
    
    def add_to_pool(self):
        """Add current policy to the pool."""
        import copy
        policy_copy = copy.deepcopy(self.learning_agents)
        self.policy_pool.append(policy_copy)
    
    def compute_exploitability(self):
        """Compute exploitability of current strategy."""
        # This would compute how much the current strategy
        # can be exploited by a best response
        pass


if __name__ == "__main__":
    # Example usage
    logger.info("Multi-Agent RL module loaded successfully")
    
    # Create multi-agent environment
    env = MultiAgentF1Env(n_agents=20)
    
    # Create QMIX model
    qmix = QMIX(
        n_agents=20,
        state_dim=600,  # 20 agents * 30 obs_dim
        obs_dim=30,
        action_dim=10
    )
    
    logger.info(f"QMIX model created with {sum(p.numel() for p in qmix.parameters())} parameters")
    
    # Test environment
    obs, info = env.reset()
    logger.info(f"Environment reset: {len(obs)} agents initialized")
