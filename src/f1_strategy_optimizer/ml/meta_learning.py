"""
Meta-Learning for F1 Strategy Optimization.

This module implements meta-learning algorithms for quick adaptation to new circuits:
- MAML (Model-Agnostic Meta-Learning)
- Reptile
- FOMAML (First-Order MAML)
- Meta-SGD
- Learn2Learn integration
- Few-shot learning for new tracks
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical
import numpy as np
from typing import Dict, List, Tuple, Any, Optional, Union, Callable
from dataclasses import dataclass
from collections import OrderedDict
import copy
import logging

logger = logging.getLogger(__name__)


@dataclass
class CircuitTask:
    """Represents a meta-learning task for a specific circuit."""
    circuit_name: str
    support_set: Dict[str, torch.Tensor]  # Few examples for adaptation
    query_set: Dict[str, torch.Tensor]    # Examples for evaluation
    circuit_characteristics: Dict[str, float]  # Track-specific features


class MetaF1Network(nn.Module):
    """Base network for meta-learning in F1 strategy."""
    
    def __init__(
        self,
        input_dim: int = 18,
        hidden_dim: int = 256,
        output_dim: int = 10,
        n_layers: int = 3,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.device = device
        
        layers = []
        in_dim = input_dim
        
        for i in range(n_layers - 1):
            layers.append(('linear' + str(i), nn.Linear(in_dim, hidden_dim)))
            layers.append(('bn' + str(i), nn.BatchNorm1d(hidden_dim)))
            layers.append(('relu' + str(i), nn.ReLU()))
            in_dim = hidden_dim
        
        layers.append(('linear_out', nn.Linear(hidden_dim, output_dim)))
        
        self.model = nn.Sequential(OrderedDict(layers))
        self.to(device)
    
    def forward(self, x: torch.Tensor, params: Optional[OrderedDict] = None) -> torch.Tensor:
        """
        Forward pass with optional parameters (for meta-learning).
        
        Args:
            x: Input tensor
            params: Optional parameters to use instead of self.parameters()
        
        Returns:
            Output tensor
        """
        if params is None:
            return self.model(x)
        
        # Manual forward pass with provided parameters
        x_out = x
        param_idx = 0
        
        for name, module in self.model.named_children():
            if isinstance(module, nn.Linear):
                weight = params[f'{name}.weight'] if f'{name}.weight' in params else module.weight
                bias = params[f'{name}.bias'] if f'{name}.bias' in params else module.bias
                x_out = F.linear(x_out, weight, bias)
            elif isinstance(module, nn.BatchNorm1d):
                x_out = module(x_out)  # Use running stats for batch norm
            elif isinstance(module, nn.ReLU):
                x_out = F.relu(x_out)
        
        return x_out
    
    def get_params(self) -> OrderedDict:
        """Get parameters as OrderedDict for meta-learning."""
        return OrderedDict(self.named_parameters())


class MAML(nn.Module):
    """
    Model-Agnostic Meta-Learning for F1 strategy.
    Enables quick adaptation to new circuits with few examples.
    """
    
    def __init__(
        self,
        base_model: nn.Module,
        inner_lr: float = 0.01,
        outer_lr: float = 0.001,
        inner_steps: int = 5,
        first_order: bool = False,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.base_model = base_model
        self.inner_lr = inner_lr
        self.outer_lr = outer_lr
        self.inner_steps = inner_steps
        self.first_order = first_order  # Use FOMAML if True
        self.device = device
        
        self.meta_optimizer = optim.Adam(self.base_model.parameters(), lr=outer_lr)
        
    def inner_loop(
        self,
        support_x: torch.Tensor,
        support_y: torch.Tensor,
        params: Optional[OrderedDict] = None
    ) -> OrderedDict:
        """
        Inner loop adaptation on support set.
        
        Args:
            support_x: Support set inputs
            support_y: Support set targets
            params: Initial parameters
        
        Returns:
            Adapted parameters
        """
        if params is None:
            params = OrderedDict(self.base_model.named_parameters())
        
        # Clone parameters for gradient computation
        if not self.first_order:
            params = OrderedDict({k: v.clone() for k, v in params.items()})
        
        for step in range(self.inner_steps):
            # Forward pass
            logits = self.base_model(support_x, params)
            loss = F.cross_entropy(logits, support_y)
            
            # Compute gradients
            grads = torch.autograd.grad(
                loss,
                params.values(),
                create_graph=not self.first_order
            )
            
            # Update parameters
            params = OrderedDict({
                name: param - self.inner_lr * grad
                for (name, param), grad in zip(params.items(), grads)
            })
        
        return params
    
    def forward(
        self,
        tasks: List[CircuitTask],
        training: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Meta-learning forward pass.
        
        Args:
            tasks: List of circuit tasks
            training: Whether in training mode
        
        Returns:
            Dictionary with losses and metrics
        """
        task_losses = []
        task_accuracies = []
        
        for task in tasks:
            # Extract data
            support_x = task.support_set['states'].to(self.device)
            support_y = task.support_set['actions'].to(self.device)
            query_x = task.query_set['states'].to(self.device)
            query_y = task.query_set['actions'].to(self.device)
            
            # Inner loop adaptation
            adapted_params = self.inner_loop(support_x, support_y)
            
            # Evaluate on query set
            query_logits = self.base_model(query_x, adapted_params)
            query_loss = F.cross_entropy(query_logits, query_y)
            
            # Calculate accuracy
            predictions = query_logits.argmax(dim=-1)
            accuracy = (predictions == query_y).float().mean()
            
            task_losses.append(query_loss)
            task_accuracies.append(accuracy)
        
        # Meta-optimization step
        meta_loss = torch.stack(task_losses).mean()
        
        if training:
            self.meta_optimizer.zero_grad()
            meta_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.base_model.parameters(), 1.0)
            self.meta_optimizer.step()
        
        return {
            'meta_loss': meta_loss.item(),
            'mean_accuracy': torch.stack(task_accuracies).mean().item(),
            'task_losses': [l.item() for l in task_losses]
        }
    
    def adapt(
        self,
        new_circuit_data: Dict[str, torch.Tensor],
        adaptation_steps: Optional[int] = None
    ) -> nn.Module:
        """
        Adapt to a new circuit with few examples.
        
        Args:
            new_circuit_data: Data from new circuit
            adaptation_steps: Number of adaptation steps
        
        Returns:
            Adapted model
        """
        if adaptation_steps is None:
            adaptation_steps = self.inner_steps
        
        support_x = new_circuit_data['states'].to(self.device)
        support_y = new_circuit_data['actions'].to(self.device)
        
        # Get adapted parameters
        adapted_params = self.inner_loop(support_x, support_y)
        
        # Create new model with adapted parameters
        adapted_model = copy.deepcopy(self.base_model)
        for name, param in adapted_params.items():
            *path, last = name.split('.')
            
            # Navigate to the parameter
            obj = adapted_model
            for p in path:
                obj = getattr(obj, p)
            
            # Set the adapted parameter
            setattr(obj, last, nn.Parameter(param.detach()))
        
        return adapted_model


class Reptile(nn.Module):
    """
    Reptile meta-learning algorithm.
    Simpler alternative to MAML with similar performance.
    """
    
    def __init__(
        self,
        base_model: nn.Module,
        inner_lr: float = 0.01,
        outer_lr: float = 0.001,
        inner_steps: int = 10,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.base_model = base_model
        self.inner_lr = inner_lr
        self.outer_lr = outer_lr
        self.inner_steps = inner_steps
        self.device = device
        
        self.meta_optimizer = optim.Adam(self.base_model.parameters(), lr=outer_lr)
    
    def inner_loop(
        self,
        data_x: torch.Tensor,
        data_y: torch.Tensor,
        n_steps: Optional[int] = None
    ) -> OrderedDict:
        """
        Inner loop optimization.
        
        Args:
            data_x: Input data
            data_y: Target data
            n_steps: Number of gradient steps
        
        Returns:
            Updated parameters
        """
        if n_steps is None:
            n_steps = self.inner_steps
        
        # Clone model for inner loop
        inner_model = copy.deepcopy(self.base_model)
        inner_optimizer = optim.SGD(inner_model.parameters(), lr=self.inner_lr)
        
        for _ in range(n_steps):
            logits = inner_model(data_x)
            loss = F.cross_entropy(logits, data_y)
            
            inner_optimizer.zero_grad()
            loss.backward()
            inner_optimizer.step()
        
        return OrderedDict(inner_model.named_parameters())
    
    def forward(
        self,
        tasks: List[CircuitTask],
        training: bool = True
    ) -> Dict[str, float]:
        """
        Reptile training step.
        
        Args:
            tasks: List of circuit tasks
            training: Whether in training mode
        
        Returns:
            Dictionary with metrics
        """
        initial_params = OrderedDict(self.base_model.named_parameters())
        
        task_final_params = []
        task_losses = []
        
        for task in tasks:
            # Combine support and query for Reptile
            all_x = torch.cat([
                task.support_set['states'],
                task.query_set['states']
            ]).to(self.device)
            all_y = torch.cat([
                task.support_set['actions'],
                task.query_set['actions']
            ]).to(self.device)
            
            # Inner loop optimization
            final_params = self.inner_loop(all_x, all_y)
            task_final_params.append(final_params)
            
            # Evaluate loss
            with torch.no_grad():
                logits = self.base_model(all_x)
                loss = F.cross_entropy(logits, all_y)
                task_losses.append(loss.item())
        
        if training:
            # Reptile meta-update: move towards average of task-specific parameters
            with torch.no_grad():
                for name, param in self.base_model.named_parameters():
                    # Compute average direction
                    avg_grad = torch.zeros_like(param)
                    for task_params in task_final_params:
                        avg_grad += (task_params[name] - param)
                    avg_grad /= len(tasks)
                    
                    # Update parameter
                    param.data += self.outer_lr * avg_grad
        
        return {
            'mean_loss': np.mean(task_losses),
            'task_losses': task_losses
        }


class MetaSGD(nn.Module):
    """
    Meta-SGD: Learning to learn gradient descent.
    Learns both initialization and learning rates.
    """
    
    def __init__(
        self,
        base_model: nn.Module,
        inner_steps: int = 5,
        outer_lr: float = 0.001,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.base_model = base_model
        self.inner_steps = inner_steps
        self.device = device
        
        # Learn a learning rate for each parameter
        self.learning_rates = nn.ParameterDict()
        for name, param in base_model.named_parameters():
            self.learning_rates[name.replace('.', '_')] = nn.Parameter(
                torch.ones(param.shape) * 0.01
            )
        
        # Meta-optimizer for both model and learning rates
        self.meta_optimizer = optim.Adam(
            list(self.base_model.parameters()) + list(self.learning_rates.parameters()),
            lr=outer_lr
        )
    
    def inner_loop(
        self,
        support_x: torch.Tensor,
        support_y: torch.Tensor,
        params: Optional[OrderedDict] = None
    ) -> OrderedDict:
        """
        Inner loop with learned learning rates.
        
        Args:
            support_x: Support set inputs
            support_y: Support set targets
            params: Initial parameters
        
        Returns:
            Adapted parameters
        """
        if params is None:
            params = OrderedDict(self.base_model.named_parameters())
        
        params = OrderedDict({k: v.clone() for k, v in params.items()})
        
        for _ in range(self.inner_steps):
            # Forward pass
            logits = self.base_model(support_x, params)
            loss = F.cross_entropy(logits, support_y)
            
            # Compute gradients
            grads = torch.autograd.grad(loss, params.values(), create_graph=True)
            
            # Update with learned learning rates
            params = OrderedDict({
                name: param - self.learning_rates[name.replace('.', '_')] * grad
                for (name, param), grad in zip(params.items(), grads)
            })
        
        return params
    
    def forward(
        self,
        tasks: List[CircuitTask],
        training: bool = True
    ) -> Dict[str, float]:
        """
        Meta-SGD forward pass.
        
        Args:
            tasks: List of circuit tasks
            training: Whether in training mode
        
        Returns:
            Dictionary with metrics
        """
        task_losses = []
        
        for task in tasks:
            support_x = task.support_set['states'].to(self.device)
            support_y = task.support_set['actions'].to(self.device)
            query_x = task.query_set['states'].to(self.device)
            query_y = task.query_set['actions'].to(self.device)
            
            # Adapt on support set
            adapted_params = self.inner_loop(support_x, support_y)
            
            # Evaluate on query set
            query_logits = self.base_model(query_x, adapted_params)
            query_loss = F.cross_entropy(query_logits, query_y)
            
            task_losses.append(query_loss)
        
        meta_loss = torch.stack(task_losses).mean()
        
        if training:
            self.meta_optimizer.zero_grad()
            meta_loss.backward()
            self.meta_optimizer.step()
            
            # Ensure learning rates stay positive
            with torch.no_grad():
                for lr in self.learning_rates.values():
                    lr.data = torch.clamp(lr.data, min=1e-6)
        
        return {
            'meta_loss': meta_loss.item(),
            'task_losses': [l.item() for l in task_losses]
        }


class ProtoNet(nn.Module):
    """
    Prototypical Networks for few-shot learning.
    Learns a prototype representation for each circuit.
    """
    
    def __init__(
        self,
        encoder: nn.Module,
        feature_dim: int = 256,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.encoder = encoder
        self.feature_dim = feature_dim
        self.device = device
        
        # Additional projection head
        self.projection = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, feature_dim)
        )
        
        self.to(device)
    
    def compute_prototypes(
        self,
        support_x: torch.Tensor,
        support_y: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute prototype for each class.
        
        Args:
            support_x: Support set inputs
            support_y: Support set labels
        
        Returns:
            Prototypes tensor
        """
        # Encode support set
        features = self.encoder(support_x)
        features = self.projection(features)
        
        # Compute prototypes as mean of examples per class
        classes = torch.unique(support_y)
        prototypes = []
        
        for c in classes:
            mask = support_y == c
            class_features = features[mask]
            prototype = class_features.mean(dim=0)
            prototypes.append(prototype)
        
        return torch.stack(prototypes)
    
    def forward(
        self,
        support_x: torch.Tensor,
        support_y: torch.Tensor,
        query_x: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass computing distances to prototypes.
        
        Args:
            support_x: Support set inputs
            support_y: Support set labels
            query_x: Query set inputs
        
        Returns:
            Negative distances (for use with cross-entropy)
        """
        # Compute prototypes
        prototypes = self.compute_prototypes(support_x, support_y)
        
        # Encode query set
        query_features = self.encoder(query_x)
        query_features = self.projection(query_features)
        
        # Compute distances to prototypes
        distances = torch.cdist(query_features, prototypes)
        
        # Return negative distances (so minimum distance = maximum logit)
        return -distances


class CircuitAdaptiveF1(nn.Module):
    """
    Complete meta-learning system for F1 strategy that adapts to new circuits.
    Combines multiple meta-learning techniques.
    """
    
    def __init__(
        self,
        state_dim: int = 18,
        action_dim: int = 10,
        hidden_dim: int = 256,
        meta_algorithm: str = 'maml',  # 'maml', 'reptile', 'meta_sgd', 'proto'
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.meta_algorithm = meta_algorithm
        self.device = device
        
        # Base network for strategy
        self.strategy_network = MetaF1Network(
            input_dim=state_dim,
            hidden_dim=hidden_dim,
            output_dim=action_dim,
            device=device
        )
        
        # Circuit encoder for context
        self.circuit_encoder = nn.Sequential(
            nn.Linear(10, hidden_dim),  # 10 circuit characteristics
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim // 4)
        )
        
        # Meta-learner
        if meta_algorithm == 'maml':
            self.meta_learner = MAML(
                self.strategy_network,
                inner_lr=0.01,
                outer_lr=0.001,
                device=device
            )
        elif meta_algorithm == 'reptile':
            self.meta_learner = Reptile(
                self.strategy_network,
                inner_lr=0.01,
                outer_lr=0.001,
                device=device
            )
        elif meta_algorithm == 'meta_sgd':
            self.meta_learner = MetaSGD(
                self.strategy_network,
                device=device
            )
        elif meta_algorithm == 'proto':
            self.meta_learner = ProtoNet(
                self.strategy_network,
                feature_dim=hidden_dim,
                device=device
            )
        
        # Circuit-specific adaptation modules
        self.adaptation_networks = nn.ModuleDict()
        
        self.to(device)
    
    def create_circuit_task(
        self,
        circuit_name: str,
        circuit_data: Dict[str, torch.Tensor],
        n_support: int = 10,
        n_query: int = 10
    ) -> CircuitTask:
        """
        Create a meta-learning task for a circuit.
        
        Args:
            circuit_name: Name of the circuit
            circuit_data: Data from the circuit
            n_support: Number of support examples
            n_query: Number of query examples
        
        Returns:
            CircuitTask object
        """
        # Split data into support and query
        total_examples = circuit_data['states'].size(0)
        indices = torch.randperm(total_examples)
        
        support_indices = indices[:n_support]
        query_indices = indices[n_support:n_support + n_query]
        
        support_set = {
            'states': circuit_data['states'][support_indices],
            'actions': circuit_data['actions'][support_indices]
        }
        
        query_set = {
            'states': circuit_data['states'][query_indices],
            'actions': circuit_data['actions'][query_indices]
        }
        
        # Extract circuit characteristics
        circuit_chars = self.extract_circuit_characteristics(circuit_name)
        
        return CircuitTask(
            circuit_name=circuit_name,
            support_set=support_set,
            query_set=query_set,
            circuit_characteristics=circuit_chars
        )
    
    def extract_circuit_characteristics(self, circuit_name: str) -> Dict[str, float]:
        """
        Extract characteristics for a circuit.
        
        Args:
            circuit_name: Name of the circuit
        
        Returns:
            Dictionary of circuit characteristics
        """
        # Example characteristics (would be loaded from data)
        circuit_profiles = {
            'monaco': {
                'avg_speed': 0.3, 'straight_ratio': 0.2, 'elevation_change': 0.4,
                'corner_severity': 0.9, 'overtaking_difficulty': 0.95,
                'tire_wear_factor': 0.3, 'fuel_consumption': 0.4,
                'pit_time_loss': 0.8, 'safety_car_probability': 0.6,
                'weather_variability': 0.3
            },
            'monza': {
                'avg_speed': 0.95, 'straight_ratio': 0.8, 'elevation_change': 0.1,
                'corner_severity': 0.3, 'overtaking_difficulty': 0.4,
                'tire_wear_factor': 0.6, 'fuel_consumption': 0.8,
                'pit_time_loss': 0.5, 'safety_car_probability': 0.3,
                'weather_variability': 0.4
            }
        }
        
        # Default profile for unknown circuits
        default_profile = {
            'avg_speed': 0.5, 'straight_ratio': 0.5, 'elevation_change': 0.5,
            'corner_severity': 0.5, 'overtaking_difficulty': 0.5,
            'tire_wear_factor': 0.5, 'fuel_consumption': 0.5,
            'pit_time_loss': 0.5, 'safety_car_probability': 0.5,
            'weather_variability': 0.5
        }
        
        return circuit_profiles.get(circuit_name, default_profile)
    
    def adapt_to_circuit(
        self,
        circuit_name: str,
        adaptation_data: Dict[str, torch.Tensor],
        n_adaptation_steps: int = 10
    ) -> nn.Module:
        """
        Adapt the model to a specific circuit.
        
        Args:
            circuit_name: Name of the circuit
            adaptation_data: Data for adaptation
            n_adaptation_steps: Number of adaptation steps
        
        Returns:
            Adapted model for the circuit
        """
        if circuit_name not in self.adaptation_networks:
            # Create circuit-specific adaptation network
            self.adaptation_networks[circuit_name] = copy.deepcopy(self.strategy_network)
        
        # Get circuit characteristics
        circuit_chars = self.extract_circuit_characteristics(circuit_name)
        circuit_encoding = self.circuit_encoder(
            torch.tensor(list(circuit_chars.values()), dtype=torch.float32).to(self.device)
        )
        
        # Adapt using meta-learner
        if hasattr(self.meta_learner, 'adapt'):
            adapted_model = self.meta_learner.adapt(
                adaptation_data,
                adaptation_steps=n_adaptation_steps
            )
        else:
            # Fallback to fine-tuning
            adapted_model = copy.deepcopy(self.strategy_network)
            optimizer = optim.Adam(adapted_model.parameters(), lr=0.001)
            
            for _ in range(n_adaptation_steps):
                states = adaptation_data['states'].to(self.device)
                actions = adaptation_data['actions'].to(self.device)
                
                logits = adapted_model(states)
                loss = F.cross_entropy(logits, actions)
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        
        self.adaptation_networks[circuit_name] = adapted_model
        return adapted_model
    
    def forward(
        self,
        state: torch.Tensor,
        circuit_name: Optional[str] = None
    ) -> torch.Tensor:
        """
        Forward pass with optional circuit-specific model.
        
        Args:
            state: Current state
            circuit_name: Name of the circuit
        
        Returns:
            Action logits
        """
        if circuit_name and circuit_name in self.adaptation_networks:
            # Use circuit-specific adapted model
            return self.adaptation_networks[circuit_name](state)
        else:
            # Use base model
            return self.strategy_network(state)


class MetaLearningTrainer:
    """Trainer for meta-learning models."""
    
    def __init__(
        self,
        meta_model: CircuitAdaptiveF1,
        circuit_data: Dict[str, Dict[str, torch.Tensor]],
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.meta_model = meta_model
        self.circuit_data = circuit_data
        self.device = device
    
    def create_meta_batch(
        self,
        batch_size: int = 4,
        n_support: int = 10,
        n_query: int = 10
    ) -> List[CircuitTask]:
        """
        Create a batch of meta-learning tasks.
        
        Args:
            batch_size: Number of tasks in batch
            n_support: Support set size
            n_query: Query set size
        
        Returns:
            List of circuit tasks
        """
        tasks = []
        circuit_names = list(self.circuit_data.keys())
        
        for _ in range(batch_size):
            # Sample random circuit
            circuit_name = np.random.choice(circuit_names)
            
            # Create task
            task = self.meta_model.create_circuit_task(
                circuit_name,
                self.circuit_data[circuit_name],
                n_support,
                n_query
            )
            tasks.append(task)
        
        return tasks
    
    def train_epoch(self, n_batches: int = 100) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Args:
            n_batches: Number of batches
        
        Returns:
            Dictionary with metrics
        """
        epoch_metrics = {
            'meta_loss': [],
            'accuracy': []
        }
        
        for _ in range(n_batches):
            # Create meta-batch
            tasks = self.create_meta_batch()
            
            # Meta-learning step
            metrics = self.meta_model.meta_learner(tasks, training=True)
            
            epoch_metrics['meta_loss'].append(metrics.get('meta_loss', 0))
            epoch_metrics['accuracy'].append(metrics.get('mean_accuracy', 0))
        
        return {
            'mean_meta_loss': np.mean(epoch_metrics['meta_loss']),
            'mean_accuracy': np.mean(epoch_metrics['accuracy'])
        }
    
    def evaluate_on_new_circuit(
        self,
        circuit_name: str,
        circuit_data: Dict[str, torch.Tensor],
        n_adaptation_examples: int = 10
    ) -> Dict[str, float]:
        """
        Evaluate on a new circuit after adaptation.
        
        Args:
            circuit_name: Name of new circuit
            circuit_data: Data from new circuit
            n_adaptation_examples: Number of examples for adaptation
        
        Returns:
            Dictionary with evaluation metrics
        """
        # Split data
        adaptation_data = {
            'states': circuit_data['states'][:n_adaptation_examples],
            'actions': circuit_data['actions'][:n_adaptation_examples]
        }
        
        test_data = {
            'states': circuit_data['states'][n_adaptation_examples:],
            'actions': circuit_data['actions'][n_adaptation_examples:]
        }
        
        # Adapt to new circuit
        adapted_model = self.meta_model.adapt_to_circuit(
            circuit_name,
            adaptation_data
        )
        
        # Evaluate
        with torch.no_grad():
            test_states = test_data['states'].to(self.device)
            test_actions = test_data['actions'].to(self.device)
            
            logits = adapted_model(test_states)
            predictions = logits.argmax(dim=-1)
            
            accuracy = (predictions == test_actions).float().mean().item()
            loss = F.cross_entropy(logits, test_actions).item()
        
        return {
            'test_accuracy': accuracy,
            'test_loss': loss
        }


if __name__ == "__main__":
    # Example usage
    logger.info("Meta-Learning module loaded successfully")
    
    # Create meta-learning model
    meta_f1 = CircuitAdaptiveF1(
        state_dim=18,
        action_dim=10,
        meta_algorithm='maml'
    )
    
    logger.info(f"CircuitAdaptiveF1 created with {sum(p.numel() for p in meta_f1.parameters())} parameters")
    
    # Example adaptation
    example_data = {
        'states': torch.randn(20, 18),
        'actions': torch.randint(0, 10, (20,))
    }
    
    adapted_model = meta_f1.adapt_to_circuit('monaco', example_data, n_adaptation_steps=5)
    logger.info("Successfully adapted to Monaco circuit")
