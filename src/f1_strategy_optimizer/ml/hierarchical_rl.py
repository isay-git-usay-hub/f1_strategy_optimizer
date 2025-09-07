"""
Hierarchical Reinforcement Learning for F1 Strategy Optimization.

This module implements two-level decision making:
- High-level: Strategic decisions (overall race strategy)
- Low-level: Tactical execution (lap-by-lap decisions)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical, Normal
import numpy as np
from typing import Dict, List, Tuple, Any, Optional, Union
from dataclasses import dataclass
from enum import Enum
import gymnasium as gym
from gymnasium import spaces
import logging

logger = logging.getLogger(__name__)


class StrategyType(Enum):
    """High-level race strategies."""
    ONE_STOP_EARLY = "one_stop_early"
    ONE_STOP_LATE = "one_stop_late"
    TWO_STOP_AGGRESSIVE = "two_stop_aggressive"
    TWO_STOP_CONSERVATIVE = "two_stop_conservative"
    THREE_STOP = "three_stop"
    REACTIVE = "reactive"


@dataclass
class StrategyOption:
    """Represents a high-level strategy option."""
    strategy_type: StrategyType
    target_pit_laps: List[int]
    tire_sequence: List[int]
    pace_profile: str  # "aggressive", "balanced", "conservative"
    expected_duration: int
    risk_level: float


class HierarchicalF1Agent(nn.Module):
    """
    Hierarchical RL Agent for F1 Strategy.
    Uses HAM (Hierarchical Actor-Mimic) architecture.
    """
    
    def __init__(
        self,
        state_dim: int = 18,
        high_action_dim: int = 6,  # Number of strategy options
        low_action_dim: int = 10,  # Tactical actions
        hidden_dim: int = 512,
        option_duration: int = 10,  # Laps per high-level decision
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.state_dim = state_dim
        self.high_action_dim = high_action_dim
        self.low_action_dim = low_action_dim
        self.option_duration = option_duration
        self.device = device
        
        # High-level policy (Manager)
        self.high_policy = self._build_high_policy(state_dim, high_action_dim, hidden_dim)
        self.high_value = self._build_value_network(state_dim, hidden_dim)
        
        # Low-level policies (Workers) - one for each strategy
        self.low_policies = nn.ModuleList([
            self._build_low_policy(state_dim + high_action_dim, low_action_dim, hidden_dim // 2)
            for _ in range(high_action_dim)
        ])
        
        # Option value functions
        self.option_values = nn.ModuleList([
            self._build_value_network(state_dim, hidden_dim // 2)
            for _ in range(high_action_dim)
        ])
        
        # Termination networks for each option
        self.termination_nets = nn.ModuleList([
            self._build_termination_network(state_dim, hidden_dim // 2)
            for _ in range(high_action_dim)
        ])
        
        # Goal encoder (transforms high-level action to goal representation)
        self.goal_encoder = nn.Sequential(
            nn.Linear(high_action_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, high_action_dim)
        )
        
        self.to(device)
        
        # Track current option
        self.current_option = None
        self.option_start_step = 0
    
    def _build_high_policy(self, state_dim: int, action_dim: int, hidden_dim: int):
        """Build high-level policy network."""
        return nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
    
    def _build_low_policy(self, input_dim: int, action_dim: int, hidden_dim: int):
        """Build low-level policy network."""
        return nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
    
    def _build_value_network(self, state_dim: int, hidden_dim: int):
        """Build value network."""
        return nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def _build_termination_network(self, state_dim: int, hidden_dim: int):
        """Build termination probability network."""
        return nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
    
    def select_option(self, state: torch.Tensor) -> int:
        """Select high-level option (strategy)."""
        high_logits = self.high_policy(state)
        high_probs = F.softmax(high_logits, dim=-1)
        
        if state.dim() == 1:
            option = Categorical(high_probs).sample()
        else:
            option = Categorical(high_probs).sample()
        
        self.current_option = option.item() if hasattr(option, 'item') else option
        self.option_start_step = 0
        
        return self.current_option
    
    def should_terminate_option(self, state: torch.Tensor, steps_in_option: int) -> bool:
        """Determine if current option should terminate."""
        if self.current_option is None:
            return True
        
        # Check duration-based termination
        if steps_in_option >= self.option_duration:
            return True
        
        # Check learned termination
        termination_prob = self.termination_nets[self.current_option](state)
        terminate = torch.bernoulli(termination_prob).item() > 0.5
        
        return terminate
    
    def get_action(self, state: torch.Tensor, option: Optional[int] = None) -> torch.Tensor:
        """Get low-level action given state and option."""
        if option is None:
            option = self.current_option
        
        if option is None:
            # If no option selected, select one
            option = self.select_option(state)
        
        # Encode goal
        goal_one_hot = F.one_hot(torch.tensor(option), self.high_action_dim).float().to(self.device)
        goal = self.goal_encoder(goal_one_hot)
        
        # Concatenate state and goal
        if state.dim() == 1:
            state_goal = torch.cat([state, goal])
        else:
            goal = goal.unsqueeze(0).expand(state.size(0), -1)
            state_goal = torch.cat([state, goal], dim=-1)
        
        # Get action from corresponding low-level policy
        action_logits = self.low_policies[option](state_goal)
        
        return action_logits
    
    def forward(self, state: torch.Tensor, deterministic: bool = False):
        """Forward pass through hierarchical agent."""
        # Check if we need to select new option
        if self.should_terminate_option(state, self.option_start_step):
            self.select_option(state)
        
        # Get low-level action
        action_logits = self.get_action(state)
        
        if deterministic:
            action = torch.argmax(action_logits, dim=-1)
        else:
            action_probs = F.softmax(action_logits, dim=-1)
            action = Categorical(action_probs).sample()
        
        self.option_start_step += 1
        
        # Get values
        high_value = self.high_value(state)
        option_value = self.option_values[self.current_option](state)
        
        return action, high_value, option_value


class HIRO(nn.Module):
    """
    HIRO: Hierarchical Reinforcement Learning with Off-policy Correction.
    Data-efficient hierarchical RL with goal-conditioned policies.
    """
    
    def __init__(
        self,
        state_dim: int = 18,
        goal_dim: int = 8,
        action_dim: int = 10,
        hidden_dim: int = 512,
        subgoal_horizon: int = 10,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.state_dim = state_dim
        self.goal_dim = goal_dim
        self.action_dim = action_dim
        self.subgoal_horizon = subgoal_horizon
        self.device = device
        
        # High-level controller (outputs subgoals)
        self.high_controller = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, goal_dim * 2)  # Mean and std
        )
        
        # Low-level controller (goal-conditioned policy)
        self.low_controller = nn.Sequential(
            nn.Linear(state_dim + goal_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
        
        # High-level critic
        self.high_critic = nn.Sequential(
            nn.Linear(state_dim + goal_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
        # Low-level critic
        self.low_critic = nn.Sequential(
            nn.Linear(state_dim + goal_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
        # Goal transition model (for off-policy correction)
        self.goal_transition = nn.Sequential(
            nn.Linear(goal_dim + action_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, goal_dim)
        )
        
        self.to(device)
    
    def get_subgoal(self, state: torch.Tensor) -> torch.Tensor:
        """Generate subgoal from high-level controller."""
        output = self.high_controller(state)
        mean, log_std = output.chunk(2, dim=-1)
        std = torch.exp(log_std.clamp(-20, 2))
        
        # Sample subgoal
        subgoal = mean + std * torch.randn_like(mean)
        
        return subgoal, mean, log_std
    
    def get_action(self, state: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        """Get action from low-level controller."""
        state_goal = torch.cat([state, goal], dim=-1)
        action_logits = self.low_controller(state_goal)
        return action_logits
    
    def off_policy_correction(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        goals: torch.Tensor,
        next_states: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute off-policy corrected goals for more efficient learning.
        """
        batch_size = states.size(0)
        corrected_goals = []
        
        for t in range(self.subgoal_horizon):
            if t == 0:
                # Initial goal is the original goal
                corrected_goals.append(goals)
            else:
                # Predict goal transition
                prev_goal = corrected_goals[-1]
                action = actions[:, t-1] if actions.dim() > 1 else actions
                
                goal_action = torch.cat([prev_goal, action], dim=-1)
                goal_delta = self.goal_transition(goal_action)
                
                # Compute corrected goal
                new_goal = prev_goal + goal_delta
                corrected_goals.append(new_goal)
        
        return torch.stack(corrected_goals, dim=1)
    
    def forward(self, state: torch.Tensor, goal: Optional[torch.Tensor] = None):
        """Forward pass through HIRO."""
        if goal is None:
            goal, _, _ = self.get_subgoal(state)
        
        action_logits = self.get_action(state, goal)
        
        # Compute values
        state_goal = torch.cat([state, goal], dim=-1)
        high_value = self.high_critic(state_goal)
        
        action_probs = F.softmax(action_logits, dim=-1)
        action = Categorical(action_probs).sample()
        
        state_goal_action = torch.cat([state_goal, F.one_hot(action, self.action_dim).float()], dim=-1)
        low_value = self.low_critic(state_goal_action)
        
        return action, goal, high_value, low_value


class OptionCriticF1(nn.Module):
    """
    Option-Critic Architecture for F1 Strategy.
    Learns options (temporally extended actions) and policies over options.
    """
    
    def __init__(
        self,
        state_dim: int = 18,
        n_options: int = 6,
        action_dim: int = 10,
        hidden_dim: int = 512,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.state_dim = state_dim
        self.n_options = n_options
        self.action_dim = action_dim
        self.device = device
        
        # Shared feature extractor
        self.feature_extractor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )
        
        # Policy over options
        self.option_policy = nn.Linear(hidden_dim, n_options)
        
        # Intra-option policies
        self.option_policies = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, action_dim)
            )
            for _ in range(n_options)
        ])
        
        # Termination functions
        self.termination_functions = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 4),
                nn.ReLU(),
                nn.Linear(hidden_dim // 4, 1),
                nn.Sigmoid()
            )
            for _ in range(n_options)
        ])
        
        # Q-values over options
        self.q_options = nn.Linear(hidden_dim, n_options)
        
        # Option-value functions
        self.option_values = nn.ModuleList([
            nn.Linear(hidden_dim, 1)
            for _ in range(n_options)
        ])
        
        self.to(device)
        
        # Track current option
        self.current_option = None
    
    def get_option(self, state: torch.Tensor, epsilon: float = 0.0) -> int:
        """Select an option using epsilon-greedy."""
        features = self.feature_extractor(state)
        
        if np.random.random() < epsilon:
            option = np.random.randint(0, self.n_options)
        else:
            q_values = self.q_options(features)
            option = torch.argmax(q_values, dim=-1).item()
        
        self.current_option = option
        return option
    
    def get_action(self, state: torch.Tensor, option: Optional[int] = None) -> torch.Tensor:
        """Get action for given option."""
        if option is None:
            option = self.current_option
        
        if option is None:
            option = self.get_option(state)
        
        features = self.feature_extractor(state)
        action_logits = self.option_policies[option](features)
        
        return action_logits
    
    def get_termination(self, state: torch.Tensor, option: Optional[int] = None) -> float:
        """Get termination probability for current option."""
        if option is None:
            option = self.current_option
        
        features = self.feature_extractor(state)
        termination_prob = self.termination_functions[option](features)
        
        return termination_prob.item()
    
    def forward(self, state: torch.Tensor, option: Optional[int] = None):
        """Forward pass through option-critic."""
        features = self.feature_extractor(state)
        
        if option is None:
            # Select option
            option_logits = self.option_policy(features)
            option_probs = F.softmax(option_logits, dim=-1)
            option = Categorical(option_probs).sample()
            self.current_option = option.item()
        
        # Get action
        action_logits = self.option_policies[self.current_option](features)
        action_probs = F.softmax(action_logits, dim=-1)
        action = Categorical(action_probs).sample()
        
        # Get values
        q_options = self.q_options(features)
        option_value = self.option_values[self.current_option](features)
        termination_prob = self.termination_functions[self.current_option](features)
        
        return {
            'action': action,
            'option': self.current_option,
            'q_options': q_options,
            'option_value': option_value,
            'termination_prob': termination_prob,
            'action_logits': action_logits
        }


class StrategicTacticalF1(nn.Module):
    """
    Complete two-level F1 strategy system.
    Strategic level: Overall race strategy planning
    Tactical level: Lap-by-lap execution
    """
    
    def __init__(
        self,
        state_dim: int = 18,
        strategic_dim: int = 32,
        action_dim: int = 10,
        hidden_dim: int = 512,
        planning_horizon: int = 20,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.state_dim = state_dim
        self.strategic_dim = strategic_dim
        self.action_dim = action_dim
        self.planning_horizon = planning_horizon
        self.device = device
        
        # Strategic planner (computes race strategy)
        self.strategic_planner = self._build_strategic_planner(state_dim, strategic_dim, hidden_dim)
        
        # Tactical executor (executes strategy lap-by-lap)
        self.tactical_executor = self._build_tactical_executor(
            state_dim + strategic_dim, action_dim, hidden_dim
        )
        
        # Strategy encoder/decoder
        self.strategy_encoder = nn.Sequential(
            nn.Linear(strategic_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, strategic_dim)
        )
        
        # Value networks
        self.strategic_value = nn.Sequential(
            nn.Linear(state_dim + strategic_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
        self.tactical_value = nn.Sequential(
            nn.Linear(state_dim + strategic_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
        # Strategy components
        self.pit_stop_predictor = nn.Sequential(
            nn.Linear(strategic_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 5),  # Max 5 pit stops
            nn.Sigmoid()
        )
        
        self.tire_sequence_predictor = nn.Sequential(
            nn.Linear(strategic_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 15)  # 5 stops * 3 compounds
        )
        
        self.pace_profile_predictor = nn.Sequential(
            nn.Linear(strategic_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, planning_horizon)
        )
        
        self.to(device)
        
        # Current strategy
        self.current_strategy = None
        self.strategy_step = 0
    
    def _build_strategic_planner(self, state_dim: int, strategic_dim: int, hidden_dim: int):
        """Build strategic planning network."""
        return nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, strategic_dim)
        )
    
    def _build_tactical_executor(self, input_dim: int, action_dim: int, hidden_dim: int):
        """Build tactical execution network."""
        return nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, action_dim)
        )
    
    def compute_strategy(self, state: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Compute high-level race strategy."""
        # Generate strategic representation
        strategy_repr = self.strategic_planner(state)
        
        # Encode strategy
        encoded_strategy = self.strategy_encoder(strategy_repr)
        
        # Decode strategy components
        pit_stops = self.pit_stop_predictor(encoded_strategy)
        tire_sequence = self.tire_sequence_predictor(encoded_strategy)
        pace_profile = self.pace_profile_predictor(encoded_strategy)
        
        # Reshape tire sequence
        tire_sequence = tire_sequence.view(-1, 5, 3)  # (batch, stops, compounds)
        tire_sequence = F.softmax(tire_sequence, dim=-1)
        
        # Normalize pace profile
        pace_profile = torch.sigmoid(pace_profile)
        
        strategy = {
            'representation': encoded_strategy,
            'pit_stops': pit_stops,
            'tire_sequence': tire_sequence,
            'pace_profile': pace_profile
        }
        
        self.current_strategy = strategy
        self.strategy_step = 0
        
        return strategy
    
    def execute_tactical_action(
        self,
        state: torch.Tensor,
        strategy: Optional[Dict[str, torch.Tensor]] = None
    ) -> torch.Tensor:
        """Execute tactical action based on strategy."""
        if strategy is None:
            strategy = self.current_strategy
        
        if strategy is None:
            strategy = self.compute_strategy(state)
        
        # Combine state with strategy
        strategy_repr = strategy['representation']
        if state.dim() == 1:
            state_strategy = torch.cat([state, strategy_repr])
        else:
            if strategy_repr.dim() == 1:
                strategy_repr = strategy_repr.unsqueeze(0).expand(state.size(0), -1)
            state_strategy = torch.cat([state, strategy_repr], dim=-1)
        
        # Get tactical action
        action_logits = self.tactical_executor(state_strategy)
        
        self.strategy_step += 1
        
        return action_logits
    
    def should_replan(self, state: torch.Tensor, steps_since_plan: int) -> bool:
        """Determine if strategy should be replanned."""
        # Replan every N laps
        if steps_since_plan >= self.planning_horizon:
            return True
        
        # Replan if significant state change detected
        # (This could be more sophisticated)
        
        return False
    
    def forward(self, state: torch.Tensor, force_replan: bool = False):
        """Forward pass through strategic-tactical system."""
        # Check if we need to replan
        if force_replan or self.should_replan(state, self.strategy_step):
            strategy = self.compute_strategy(state)
        else:
            strategy = self.current_strategy
        
        # Execute tactical action
        action_logits = self.execute_tactical_action(state, strategy)
        
        # Sample action
        action_probs = F.softmax(action_logits, dim=-1)
        action = Categorical(action_probs).sample()
        
        # Compute values
        strategy_repr = strategy['representation']
        if state.dim() == 1:
            state_strategy = torch.cat([state, strategy_repr])
            state_strategy_action = torch.cat([
                state_strategy,
                F.one_hot(action, self.action_dim).float()
            ])
        else:
            if strategy_repr.dim() == 1:
                strategy_repr = strategy_repr.unsqueeze(0)
            state_strategy = torch.cat([state, strategy_repr], dim=-1)
            state_strategy_action = torch.cat([
                state_strategy,
                F.one_hot(action, self.action_dim).float()
            ], dim=-1)
        
        strategic_value = self.strategic_value(state_strategy)
        tactical_value = self.tactical_value(state_strategy_action)
        
        return {
            'action': action,
            'strategy': strategy,
            'strategic_value': strategic_value,
            'tactical_value': tactical_value,
            'action_logits': action_logits
        }


class HierarchicalTrainer:
    """Trainer for hierarchical RL agents."""
    
    def __init__(
        self,
        agent: nn.Module,
        env: gym.Env,
        learning_rate_high: float = 3e-4,
        learning_rate_low: float = 3e-4,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.agent = agent
        self.env = env
        self.device = device
        
        # Optimizers
        if isinstance(agent, HierarchicalF1Agent):
            self.high_optimizer = optim.Adam(
                list(agent.high_policy.parameters()) + 
                list(agent.high_value.parameters()),
                lr=learning_rate_high
            )
            self.low_optimizers = [
                optim.Adam(policy.parameters(), lr=learning_rate_low)
                for policy in agent.low_policies
            ]
        elif isinstance(agent, HIRO):
            self.high_optimizer = optim.Adam(
                list(agent.high_controller.parameters()) +
                list(agent.high_critic.parameters()),
                lr=learning_rate_high
            )
            self.low_optimizer = optim.Adam(
                list(agent.low_controller.parameters()) +
                list(agent.low_critic.parameters()),
                lr=learning_rate_low
            )
        elif isinstance(agent, OptionCriticF1):
            self.optimizer = optim.Adam(agent.parameters(), lr=learning_rate_low)
        elif isinstance(agent, StrategicTacticalF1):
            self.strategic_optimizer = optim.Adam(
                list(agent.strategic_planner.parameters()) +
                list(agent.strategic_value.parameters()),
                lr=learning_rate_high
            )
            self.tactical_optimizer = optim.Adam(
                list(agent.tactical_executor.parameters()) +
                list(agent.tactical_value.parameters()),
                lr=learning_rate_low
            )
    
    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Single training step for hierarchical agent."""
        states = batch['states'].to(self.device)
        actions = batch['actions'].to(self.device)
        rewards = batch['rewards'].to(self.device)
        next_states = batch['next_states'].to(self.device)
        dones = batch['dones'].to(self.device)
        
        if isinstance(self.agent, HierarchicalF1Agent):
            return self._train_ham(states, actions, rewards, next_states, dones)
        elif isinstance(self.agent, HIRO):
            return self._train_hiro(states, actions, rewards, next_states, dones, batch)
        elif isinstance(self.agent, OptionCriticF1):
            return self._train_option_critic(states, actions, rewards, next_states, dones)
        elif isinstance(self.agent, StrategicTacticalF1):
            return self._train_strategic_tactical(states, actions, rewards, next_states, dones)
    
    def _train_ham(self, states, actions, rewards, next_states, dones):
        """Train Hierarchical Actor-Mimic agent."""
        # This would implement the HAM training algorithm
        losses = {}
        
        # Train high-level policy
        high_values = self.agent.high_value(states)
        next_high_values = self.agent.high_value(next_states)
        high_targets = rewards + 0.99 * (1 - dones) * next_high_values.detach()
        high_value_loss = F.mse_loss(high_values.squeeze(), high_targets)
        
        # Train low-level policies
        # (Implementation would be more complex with proper option handling)
        
        self.high_optimizer.zero_grad()
        high_value_loss.backward()
        self.high_optimizer.step()
        
        losses['high_value_loss'] = high_value_loss.item()
        
        return losses
    
    def _train_hiro(self, states, actions, rewards, next_states, dones, batch):
        """Train HIRO agent."""
        losses = {}
        
        # Get subgoals
        subgoals, means, log_stds = self.agent.get_subgoal(states)
        
        # Train low-level controller
        action_logits = self.agent.get_action(states, subgoals)
        action_probs = F.softmax(action_logits, dim=-1)
        action_log_probs = F.log_softmax(action_logits, dim=-1)
        
        # Compute low-level loss
        low_advantages = batch.get('low_advantages', rewards)  # Simplified
        low_policy_loss = -(action_log_probs * low_advantages.unsqueeze(-1)).mean()
        
        # Off-policy correction if available
        if 'goals' in batch:
            corrected_goals = self.agent.off_policy_correction(
                states, actions, batch['goals'], next_states
            )
            # Additional loss for goal correction
            goal_loss = F.mse_loss(corrected_goals.mean(dim=1), subgoals)
            low_policy_loss += goal_loss
        
        self.low_optimizer.zero_grad()
        low_policy_loss.backward()
        self.low_optimizer.step()
        
        # Train high-level controller
        high_values = self.agent.high_critic(torch.cat([states, subgoals], dim=-1))
        next_subgoals, _, _ = self.agent.get_subgoal(next_states)
        next_high_values = self.agent.high_critic(torch.cat([next_states, next_subgoals], dim=-1))
        
        high_targets = rewards + 0.99 * (1 - dones) * next_high_values.detach()
        high_value_loss = F.mse_loss(high_values.squeeze(), high_targets)
        
        self.high_optimizer.zero_grad()
        high_value_loss.backward()
        self.high_optimizer.step()
        
        losses['low_policy_loss'] = low_policy_loss.item()
        losses['high_value_loss'] = high_value_loss.item()
        
        return losses
    
    def _train_option_critic(self, states, actions, rewards, next_states, dones):
        """Train Option-Critic agent."""
        losses = {}
        
        # Forward pass
        outputs = self.agent(states)
        
        # Compute losses (simplified version)
        q_options = outputs['q_options']
        option_values = outputs['option_value']
        
        # Temporal difference error for options
        next_outputs = self.agent(next_states)
        next_q_options = next_outputs['q_options']
        
        option_targets = rewards + 0.99 * (1 - dones) * next_q_options.max(dim=-1)[0].detach()
        option_loss = F.mse_loss(q_options.max(dim=-1)[0], option_targets)
        
        # Termination loss
        termination_advantage = (next_q_options.max(dim=-1)[0] - option_values.squeeze()).detach()
        termination_loss = -(outputs['termination_prob'] * termination_advantage).mean()
        
        # Policy loss
        action_log_probs = F.log_softmax(outputs['action_logits'], dim=-1)
        advantages = rewards  # Simplified
        policy_loss = -(action_log_probs.max(dim=-1)[0] * advantages).mean()
        
        total_loss = option_loss + termination_loss + policy_loss
        
        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()
        
        losses['option_loss'] = option_loss.item()
        losses['termination_loss'] = termination_loss.item()
        losses['policy_loss'] = policy_loss.item()
        
        return losses
    
    def _train_strategic_tactical(self, states, actions, rewards, next_states, dones):
        """Train Strategic-Tactical agent."""
        losses = {}
        
        # Forward pass
        outputs = self.agent(states)
        
        # Train strategic planner
        strategic_values = outputs['strategic_value']
        next_outputs = self.agent(next_states)
        next_strategic_values = next_outputs['strategic_value']
        
        strategic_targets = rewards + 0.99 * (1 - dones) * next_strategic_values.detach()
        strategic_value_loss = F.mse_loss(strategic_values.squeeze(), strategic_targets)
        
        self.strategic_optimizer.zero_grad()
        strategic_value_loss.backward(retain_graph=True)
        self.strategic_optimizer.step()
        
        # Train tactical executor
        tactical_values = outputs['tactical_value']
        next_tactical_values = next_outputs['tactical_value']
        
        tactical_targets = rewards + 0.99 * (1 - dones) * next_tactical_values.detach()
        tactical_value_loss = F.mse_loss(tactical_values.squeeze(), tactical_targets)
        
        # Policy loss
        action_log_probs = F.log_softmax(outputs['action_logits'], dim=-1)
        advantages = rewards  # Simplified
        tactical_policy_loss = -(action_log_probs.max(dim=-1)[0] * advantages).mean()
        
        total_tactical_loss = tactical_value_loss + tactical_policy_loss
        
        self.tactical_optimizer.zero_grad()
        total_tactical_loss.backward()
        self.tactical_optimizer.step()
        
        losses['strategic_value_loss'] = strategic_value_loss.item()
        losses['tactical_value_loss'] = tactical_value_loss.item()
        losses['tactical_policy_loss'] = tactical_policy_loss.item()
        
        return losses


if __name__ == "__main__":
    # Example usage
    logger.info("Hierarchical RL module loaded successfully")
    
    # Create hierarchical agent
    agent = StrategicTacticalF1(
        state_dim=18,
        strategic_dim=32,
        action_dim=10
    )
    
    logger.info(f"Strategic-Tactical agent created with {sum(p.numel() for p in agent.parameters())} parameters")
    
    # Test forward pass
    state = torch.randn(1, 18)
    output = agent(state)
    
    logger.info(f"Strategy computed: pit_stops shape = {output['strategy']['pit_stops'].shape}")
