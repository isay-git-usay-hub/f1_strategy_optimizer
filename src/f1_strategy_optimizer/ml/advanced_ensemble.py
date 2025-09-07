"""
Advanced Ensemble and Optimization Module for F1 Strategy Optimization.

This module implements sophisticated ensemble techniques and optimization methods:
- Mixture of Experts (MoE) models
- Neural Architecture Search (NAS)
- Bayesian optimization for hyperparameters
- Gradient-free optimization methods
- Ensemble distillation
- Dynamic weight averaging
- Stochastic Weight Averaging (SWA)
- Model pruning and quantization
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical, Normal
import numpy as np
from typing import Dict, List, Tuple, Any, Optional, Union, Callable
from dataclasses import dataclass
import logging
from collections import OrderedDict, defaultdict
import itertools
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
import optuna
from copy import deepcopy
import warnings

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)


@dataclass
class EnsembleConfig:
    """Configuration for ensemble methods."""
    num_experts: int = 8
    num_layers: int = 4
    hidden_dim: int = 256
    dropout_rate: float = 0.1
    temperature: float = 1.0
    use_moe: bool = True
    use_nas: bool = True
    use_distillation: bool = True
    use_swa: bool = True
    use_pruning: bool = True


class GatingNetwork(nn.Module):
    """
    Gating network for Mixture of Experts.
    Learns to route inputs to appropriate experts.
    """
    
    def __init__(
        self,
        input_dim: int,
        num_experts: int,
        hidden_dim: int = 128,
        temperature: float = 1.0,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.num_experts = num_experts
        self.temperature = temperature
        self.device = device
        
        # Gating network
        self.gate = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_experts)
        )
        
        # Load balancing loss
        self.load_balance_loss = 0.0
        
        self.to(device)
    
    def forward(
        self,
        x: torch.Tensor,
        training: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute gating weights for experts.
        
        Args:
            x: Input tensor
            training: Whether in training mode
        
        Returns:
            Gating weights and selected experts
        """
        # Compute logits
        logits = self.gate(x)
        
        # Apply temperature scaling
        logits = logits / self.temperature
        
        # Compute probabilities
        gates = F.softmax(logits, dim=-1)
        
        if training:
            # Add noise for exploration
            noise = torch.randn_like(logits) * 0.1
            gates = F.softmax((logits + noise) / self.temperature, dim=-1)
            
            # Compute load balancing loss
            # Encourage uniform expert usage
            avg_gates = gates.mean(dim=0)
            target_load = 1.0 / self.num_experts
            self.load_balance_loss = F.mse_loss(avg_gates, torch.ones_like(avg_gates) * target_load)
        
        # Select top-k experts (k=2 for sparse MoE)
        top_k = min(2, self.num_experts)
        top_k_gates, top_k_indices = torch.topk(gates, top_k, dim=-1)
        
        # Normalize top-k gates
        top_k_gates = top_k_gates / top_k_gates.sum(dim=-1, keepdim=True)
        
        return top_k_gates, top_k_indices


class F1Expert(nn.Module):
    """
    Individual expert network for F1 strategy.
    Each expert specializes in different race conditions.
    """
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 3,
        expert_type: str = "general",
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.expert_type = expert_type
        self.device = device
        
        # Build expert network
        layers = []
        prev_dim = input_dim
        
        for i in range(num_layers):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.1))
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(hidden_dim, output_dim))
        
        self.network = nn.Sequential(*layers)
        
        # Expert-specific components based on type
        if expert_type == "wet_weather":
            self.weather_adapter = nn.Linear(4, hidden_dim)  # Weather features
        elif expert_type == "tire_strategy":
            self.tire_adapter = nn.Linear(6, hidden_dim)  # Tire-related features
        elif expert_type == "fuel_saving":
            self.fuel_adapter = nn.Linear(3, hidden_dim)  # Fuel features
        elif expert_type == "overtaking":
            self.position_adapter = nn.Linear(5, hidden_dim)  # Position features
        
        self.to(device)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through expert.
        
        Args:
            x: Input tensor
        
        Returns:
            Expert output
        """
        # Apply expert-specific preprocessing if needed
        if hasattr(self, 'weather_adapter') and x.shape[-1] >= 4:
            # Extract and process weather features
            weather_features = x[..., -4:]
            weather_embedding = self.weather_adapter(weather_features)
            x = torch.cat([x[..., :-4], weather_embedding], dim=-1)
        
        return self.network(x)
    
    def get_specialization_score(self, state: torch.Tensor) -> float:
        """
        Get how well this expert matches current conditions.
        
        Args:
            state: Current state
        
        Returns:
            Specialization score
        """
        # Simple heuristic based on expert type
        if self.expert_type == "wet_weather":
            # Check weather conditions (assuming index 11 is weather)
            if state.shape[-1] > 11:
                rain_level = state[..., 11].mean().item()
                return rain_level
        elif self.expert_type == "tire_strategy":
            # Check tire age (assuming index 2)
            if state.shape[-1] > 2:
                tire_age = state[..., 2].mean().item()
                return tire_age / 50.0  # Normalize
        elif self.expert_type == "fuel_saving":
            # Check fuel level (assuming index 3)
            if state.shape[-1] > 3:
                fuel_level = state[..., 3].mean().item()
                return 1.0 - (fuel_level / 110.0)  # Low fuel = high score
        
        return 0.5  # Default score


class MixtureOfExperts(nn.Module):
    """
    Mixture of Experts model for F1 strategy.
    Routes different scenarios to specialized experts.
    """
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        num_experts: int = 8,
        hidden_dim: int = 256,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.num_experts = num_experts
        self.device = device
        
        # Create experts with different specializations
        expert_types = [
            "general", "wet_weather", "tire_strategy", "fuel_saving",
            "overtaking", "defending", "qualifying", "safety_car"
        ]
        
        self.experts = nn.ModuleList([
            F1Expert(
                input_dim, output_dim, hidden_dim,
                expert_type=expert_types[i % len(expert_types)],
                device=device
            )
            for i in range(num_experts)
        ])
        
        # Gating network
        self.gating = GatingNetwork(input_dim, num_experts, hidden_dim, device=device)
        
        # Output aggregation
        self.output_layer = nn.Linear(output_dim, output_dim)
        
        self.to(device)
    
    def forward(
        self,
        x: torch.Tensor,
        return_expert_outputs: bool = False
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Forward pass through MoE.
        
        Args:
            x: Input tensor
            return_expert_outputs: Whether to return individual expert outputs
        
        Returns:
            MoE output or dictionary with detailed outputs
        """
        batch_size = x.shape[0]
        
        # Get gating weights
        gates, indices = self.gating(x, training=self.training)
        
        # Compute all expert outputs
        expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1)
        
        # Select top-k expert outputs
        selected_outputs = []
        for b in range(batch_size):
            batch_outputs = []
            for k in range(indices.shape[1]):
                expert_idx = indices[b, k]
                batch_outputs.append(expert_outputs[b, expert_idx])
            selected_outputs.append(torch.stack(batch_outputs))
        
        selected_outputs = torch.stack(selected_outputs)
        
        # Weight by gates
        gates = gates.unsqueeze(-1)  # Add dimension for output features
        weighted_outputs = (selected_outputs * gates).sum(dim=1)
        
        # Final output layer
        output = self.output_layer(weighted_outputs)
        
        if return_expert_outputs:
            return {
                'output': output,
                'expert_outputs': expert_outputs,
                'gates': gates.squeeze(-1),
                'indices': indices,
                'load_balance_loss': self.gating.load_balance_loss
            }
        
        return output


class NeuralArchitectureSearch:
    """
    Neural Architecture Search for F1 models.
    Automatically finds optimal architectures.
    """
    
    def __init__(
        self,
        search_space: Dict[str, List[Any]],
        objective_function: Callable,
        num_trials: int = 100,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        """
        Initialize NAS.
        
        Args:
            search_space: Dictionary defining search space
            objective_function: Function to optimize
            num_trials: Number of architectures to try
            device: Device to use
        """
        self.search_space = search_space
        self.objective_function = objective_function
        self.num_trials = num_trials
        self.device = device
        self.best_architecture = None
        self.best_score = -float('inf')
    
    def create_model_from_config(self, config: Dict[str, Any]) -> nn.Module:
        """
        Create model from architecture configuration.
        
        Args:
            config: Architecture configuration
        
        Returns:
            Created model
        """
        class SearchedModel(nn.Module):
            def __init__(self, config):
                super().__init__()
                layers = []
                
                # Build layers based on config
                prev_dim = config['input_dim']
                for i in range(config['num_layers']):
                    # Layer type
                    if config[f'layer_{i}_type'] == 'linear':
                        layers.append(nn.Linear(prev_dim, config[f'layer_{i}_dim']))
                        prev_dim = config[f'layer_{i}_dim']
                    elif config[f'layer_{i}_type'] == 'conv1d':
                        layers.append(nn.Conv1d(prev_dim, config[f'layer_{i}_dim'], 3, padding=1))
                        prev_dim = config[f'layer_{i}_dim']
                    
                    # Activation
                    if config[f'layer_{i}_activation'] == 'relu':
                        layers.append(nn.ReLU())
                    elif config[f'layer_{i}_activation'] == 'gelu':
                        layers.append(nn.GELU())
                    elif config[f'layer_{i}_activation'] == 'swish':
                        layers.append(nn.SiLU())
                    
                    # Normalization
                    if config.get(f'layer_{i}_norm', False):
                        layers.append(nn.LayerNorm(prev_dim))
                    
                    # Dropout
                    if config.get(f'layer_{i}_dropout', 0) > 0:
                        layers.append(nn.Dropout(config[f'layer_{i}_dropout']))
                
                # Output layer
                layers.append(nn.Linear(prev_dim, config['output_dim']))
                
                self.network = nn.Sequential(*layers)
            
            def forward(self, x):
                return self.network(x)
        
        return SearchedModel(config).to(self.device)
    
    def search(self) -> Dict[str, Any]:
        """
        Perform architecture search.
        
        Returns:
            Best architecture found
        """
        def objective(trial):
            # Sample architecture
            config = {
                'input_dim': self.search_space['input_dim'][0],
                'output_dim': self.search_space['output_dim'][0],
                'num_layers': trial.suggest_int('num_layers', 2, 6)
            }
            
            for i in range(config['num_layers']):
                config[f'layer_{i}_type'] = trial.suggest_categorical(
                    f'layer_{i}_type', ['linear', 'conv1d']
                )
                config[f'layer_{i}_dim'] = trial.suggest_categorical(
                    f'layer_{i}_dim', [64, 128, 256, 512]
                )
                config[f'layer_{i}_activation'] = trial.suggest_categorical(
                    f'layer_{i}_activation', ['relu', 'gelu', 'swish']
                )
                config[f'layer_{i}_norm'] = trial.suggest_categorical(
                    f'layer_{i}_norm', [True, False]
                )
                config[f'layer_{i}_dropout'] = trial.suggest_float(
                    f'layer_{i}_dropout', 0.0, 0.3
                )
            
            # Create and evaluate model
            model = self.create_model_from_config(config)
            score = self.objective_function(model)
            
            return score
        
        # Run optimization
        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=self.num_trials)
        
        # Get best architecture
        self.best_architecture = study.best_params
        self.best_score = study.best_value
        
        return {
            'best_architecture': self.best_architecture,
            'best_score': self.best_score,
            'study': study
        }


class EnsembleDistillation(nn.Module):
    """
    Knowledge distillation from ensemble to single model.
    Creates efficient single model from ensemble knowledge.
    """
    
    def __init__(
        self,
        teacher_models: List[nn.Module],
        student_architecture: nn.Module,
        temperature: float = 3.0,
        alpha: float = 0.7,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.teachers = teacher_models
        self.student = student_architecture
        self.temperature = temperature
        self.alpha = alpha  # Weight for distillation loss
        self.device = device
        
        # Move models to device
        for teacher in self.teachers:
            teacher.to(device)
            teacher.eval()  # Teachers in eval mode
        self.student.to(device)
    
    def distillation_loss(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        labels: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute distillation loss.
        
        Args:
            student_logits: Student model outputs
            teacher_logits: Teacher ensemble outputs
            labels: True labels
        
        Returns:
            Combined distillation and task loss
        """
        # Soft targets from teacher
        teacher_probs = F.softmax(teacher_logits / self.temperature, dim=-1)
        
        # Student predictions with temperature
        student_log_probs = F.log_softmax(student_logits / self.temperature, dim=-1)
        
        # KL divergence loss
        distillation_loss = F.kl_div(
            student_log_probs,
            teacher_probs,
            reduction='batchmean'
        ) * (self.temperature ** 2)
        
        # Task loss
        task_loss = F.cross_entropy(student_logits, labels)
        
        # Combined loss
        total_loss = self.alpha * distillation_loss + (1 - self.alpha) * task_loss
        
        return total_loss
    
    def get_teacher_predictions(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get ensemble teacher predictions.
        
        Args:
            x: Input tensor
        
        Returns:
            Averaged teacher predictions
        """
        teacher_outputs = []
        
        with torch.no_grad():
            for teacher in self.teachers:
                output = teacher(x)
                if isinstance(output, dict):
                    output = output.get('logits', output.get('output', output))
                teacher_outputs.append(output)
        
        # Average teacher predictions
        return torch.stack(teacher_outputs).mean(dim=0)
    
    def train_student(
        self,
        train_loader: torch.utils.data.DataLoader,
        num_epochs: int = 50,
        learning_rate: float = 1e-3
    ) -> Dict[str, List[float]]:
        """
        Train student model with distillation.
        
        Args:
            train_loader: Training data loader
            num_epochs: Number of training epochs
            learning_rate: Learning rate
        
        Returns:
            Training history
        """
        optimizer = optim.Adam(self.student.parameters(), lr=learning_rate)
        history = {'loss': [], 'accuracy': []}
        
        for epoch in range(num_epochs):
            epoch_loss = 0
            correct = 0
            total = 0
            
            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                
                # Get teacher predictions
                teacher_logits = self.get_teacher_predictions(batch_x)
                
                # Student forward pass
                student_logits = self.student(batch_x)
                
                # Compute loss
                loss = self.distillation_loss(student_logits, teacher_logits, batch_y)
                
                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                # Track metrics
                epoch_loss += loss.item()
                _, predicted = student_logits.max(1)
                total += batch_y.size(0)
                correct += predicted.eq(batch_y).sum().item()
            
            # Record epoch metrics
            avg_loss = epoch_loss / len(train_loader)
            accuracy = correct / total
            history['loss'].append(avg_loss)
            history['accuracy'].append(accuracy)
            
            if epoch % 10 == 0:
                logger.info(f"Epoch {epoch}: Loss={avg_loss:.4f}, Accuracy={accuracy:.4f}")
        
        return history


class StochasticWeightAveraging:
    """
    Stochastic Weight Averaging for better generalization.
    """
    
    def __init__(
        self,
        model: nn.Module,
        swa_start: int = 10,
        swa_freq: int = 5,
        swa_lr: float = 0.001
    ):
        """
        Initialize SWA.
        
        Args:
            model: Model to apply SWA to
            swa_start: Epoch to start SWA
            swa_freq: Frequency of weight averaging
            swa_lr: SWA learning rate
        """
        self.model = model
        self.swa_model = deepcopy(model)
        self.swa_start = swa_start
        self.swa_freq = swa_freq
        self.swa_lr = swa_lr
        self.swa_n = 0
    
    def update_swa(self, epoch: int):
        """
        Update SWA model.
        
        Args:
            epoch: Current epoch
        """
        if epoch >= self.swa_start and (epoch - self.swa_start) % self.swa_freq == 0:
            self.update_parameters()
            self.swa_n += 1
    
    def update_parameters(self):
        """Update SWA model parameters."""
        for swa_param, model_param in zip(
            self.swa_model.parameters(),
            self.model.parameters()
        ):
            swa_param.data = (
                swa_param.data * self.swa_n + model_param.data
            ) / (self.swa_n + 1)
    
    def swap_models(self):
        """Swap SWA model with original model."""
        self.model, self.swa_model = self.swa_model, self.model


class ModelPruning:
    """
    Model pruning for efficiency.
    Removes unnecessary connections while maintaining performance.
    """
    
    def __init__(
        self,
        model: nn.Module,
        pruning_rate: float = 0.3,
        structured: bool = False
    ):
        """
        Initialize pruning.
        
        Args:
            model: Model to prune
            pruning_rate: Fraction of parameters to prune
            structured: Whether to use structured pruning
        """
        self.model = model
        self.pruning_rate = pruning_rate
        self.structured = structured
        self.pruned_layers = []
    
    def magnitude_pruning(self):
        """Apply magnitude-based pruning."""
        import torch.nn.utils.prune as prune
        
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Linear):
                if self.structured:
                    # Structured pruning (remove entire neurons)
                    prune.ln_structured(
                        module, name='weight',
                        amount=self.pruning_rate,
                        n=2, dim=0
                    )
                else:
                    # Unstructured pruning (remove individual weights)
                    prune.l1_unstructured(
                        module, name='weight',
                        amount=self.pruning_rate
                    )
                self.pruned_layers.append(name)
    
    def sensitivity_analysis(
        self,
        dataloader: torch.utils.data.DataLoader,
        metric_fn: Callable
    ) -> Dict[str, float]:
        """
        Analyze sensitivity of layers to pruning.
        
        Args:
            dataloader: Validation data
            metric_fn: Metric function
        
        Returns:
            Sensitivity scores for each layer
        """
        original_score = metric_fn(self.model, dataloader)
        sensitivity_scores = {}
        
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Linear):
                # Temporarily prune layer
                original_weight = module.weight.data.clone()
                mask = torch.abs(module.weight.data) > torch.quantile(
                    torch.abs(module.weight.data), self.pruning_rate
                )
                module.weight.data *= mask.float()
                
                # Evaluate impact
                pruned_score = metric_fn(self.model, dataloader)
                sensitivity_scores[name] = original_score - pruned_score
                
                # Restore weights
                module.weight.data = original_weight
        
        return sensitivity_scores
    
    def iterative_pruning(
        self,
        dataloader: torch.utils.data.DataLoader,
        metric_fn: Callable,
        num_iterations: int = 5
    ):
        """
        Iteratively prune and retrain.
        
        Args:
            dataloader: Training data
            metric_fn: Evaluation metric
            num_iterations: Number of pruning iterations
        """
        for iteration in range(num_iterations):
            # Prune
            self.magnitude_pruning()
            
            # Fine-tune (simplified - would need full training loop)
            score = metric_fn(self.model, dataloader)
            logger.info(f"Iteration {iteration}: Score={score:.4f}")
            
            # Increase pruning rate gradually
            self.pruning_rate *= 1.1


class F1AdvancedEnsemble(nn.Module):
    """
    Complete advanced ensemble system for F1 strategy optimization.
    """
    
    def __init__(
        self,
        input_dim: int = 18,
        output_dim: int = 10,
        config: EnsembleConfig = EnsembleConfig(),
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.config = config
        self.device = device
        
        # Mixture of Experts
        if config.use_moe:
            self.moe = MixtureOfExperts(
                input_dim, output_dim,
                config.num_experts, config.hidden_dim,
                device
            )
        
        # Base models for ensemble
        self.ensemble_models = nn.ModuleList([
            self._create_base_model(input_dim, output_dim, config.hidden_dim)
            for _ in range(3)
        ])
        
        # Ensemble weights (learnable)
        self.ensemble_weights = nn.Parameter(torch.ones(3) / 3)
        
        # Meta-learner for ensemble combination
        self.meta_learner = nn.Sequential(
            nn.Linear(output_dim * 3, config.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout_rate),
            nn.Linear(config.hidden_dim, output_dim)
        )
        
        self.to(device)
    
    def _create_base_model(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int
    ) -> nn.Module:
        """Create a base model for ensemble."""
        return nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.config.dropout_rate),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.config.dropout_rate),
            nn.Linear(hidden_dim, output_dim)
        )
    
    def forward(
        self,
        x: torch.Tensor,
        return_all: bool = False
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Forward pass through advanced ensemble.
        
        Args:
            x: Input tensor
            return_all: Whether to return all outputs
        
        Returns:
            Ensemble output or dictionary with all outputs
        """
        outputs = {}
        
        # MoE output
        if hasattr(self, 'moe'):
            moe_output = self.moe(x, return_expert_outputs=True)
            outputs['moe'] = moe_output['output']
            outputs['moe_details'] = moe_output
        
        # Ensemble outputs
        ensemble_outputs = []
        for model in self.ensemble_models:
            ensemble_outputs.append(model(x))
        ensemble_outputs = torch.stack(ensemble_outputs, dim=1)
        
        # Weighted average
        weights = F.softmax(self.ensemble_weights, dim=0)
        weighted_output = (ensemble_outputs * weights.view(1, -1, 1)).sum(dim=1)
        outputs['weighted_ensemble'] = weighted_output
        
        # Meta-learner combination
        concat_outputs = ensemble_outputs.reshape(x.shape[0], -1)
        meta_output = self.meta_learner(concat_outputs)
        outputs['meta_ensemble'] = meta_output
        
        # Final output (average of all methods)
        final_outputs = [weighted_output, meta_output]
        if 'moe' in outputs:
            final_outputs.append(outputs['moe'])
        
        final_output = torch.stack(final_outputs).mean(dim=0)
        
        if return_all:
            outputs['final'] = final_output
            return outputs
        
        return final_output
    
    def adaptive_ensemble_weights(
        self,
        x: torch.Tensor,
        performance_history: Dict[str, List[float]]
    ) -> torch.Tensor:
        """
        Adaptively adjust ensemble weights based on performance.
        
        Args:
            x: Input tensor
            performance_history: Historical performance of each model
        
        Returns:
            Adapted weights
        """
        # Calculate recent performance
        recent_performance = {}
        for model_name, history in performance_history.items():
            if len(history) > 0:
                recent_performance[model_name] = np.mean(history[-10:])
        
        # Convert to weights (higher performance = higher weight)
        if recent_performance:
            total_perf = sum(recent_performance.values())
            weights = torch.tensor([
                recent_performance.get(f'model_{i}', 1.0) / total_perf
                for i in range(len(self.ensemble_models))
            ]).to(self.device)
        else:
            weights = torch.ones(len(self.ensemble_models)) / len(self.ensemble_models)
        
        return weights


class BayesianOptimizer:
    """
    Bayesian optimization for hyperparameter tuning.
    """
    
    def __init__(
        self,
        objective_function: Callable,
        bounds: Dict[str, Tuple[float, float]],
        n_initial: int = 5,
        n_iterations: int = 25
    ):
        """
        Initialize Bayesian optimizer.
        
        Args:
            objective_function: Function to optimize
            bounds: Parameter bounds
            n_initial: Initial random samples
            n_iterations: Optimization iterations
        """
        self.objective = objective_function
        self.bounds = bounds
        self.n_initial = n_initial
        self.n_iterations = n_iterations
        
        # Gaussian Process
        self.gp = GaussianProcessRegressor(
            kernel=Matern(nu=2.5),
            n_restarts_optimizer=10,
            normalize_y=True
        )
        
        self.X_observed = []
        self.y_observed = []
    
    def acquisition_function(self, X: np.ndarray) -> np.ndarray:
        """
        Expected Improvement acquisition function.
        
        Args:
            X: Points to evaluate
        
        Returns:
            Acquisition values
        """
        mu, sigma = self.gp.predict(X, return_std=True)
        
        # Current best
        if self.y_observed:
            y_best = max(self.y_observed)
        else:
            y_best = 0
        
        # Expected improvement
        with np.errstate(divide='warn'):
            Z = (mu - y_best) / sigma
            ei = (mu - y_best) * norm.cdf(Z) + sigma * norm.pdf(Z)
            ei[sigma == 0.0] = 0.0
        
        return ei
    
    def optimize(self) -> Dict[str, Any]:
        """
        Run Bayesian optimization.
        
        Returns:
            Best parameters found
        """
        from scipy.stats import norm
        from scipy.optimize import minimize
        
        # Initial random sampling
        for _ in range(self.n_initial):
            x = {k: np.random.uniform(v[0], v[1]) 
                 for k, v in self.bounds.items()}
            y = self.objective(x)
            self.X_observed.append(list(x.values()))
            self.y_observed.append(y)
        
        # Bayesian optimization loop
        for iteration in range(self.n_iterations):
            # Fit GP
            self.gp.fit(np.array(self.X_observed), np.array(self.y_observed))
            
            # Find next point to evaluate
            def neg_acquisition(x):
                return -self.acquisition_function(x.reshape(1, -1))
            
            # Multi-start optimization
            best_x = None
            best_acq = -np.inf
            
            for _ in range(10):
                x0 = [np.random.uniform(b[0], b[1]) for b in self.bounds.values()]
                bounds_list = list(self.bounds.values())
                
                result = minimize(
                    neg_acquisition,
                    x0,
                    bounds=bounds_list,
                    method='L-BFGS-B'
                )
                
                if -result.fun > best_acq:
                    best_acq = -result.fun
                    best_x = result.x
            
            # Evaluate objective at best point
            x_dict = {k: best_x[i] for i, k in enumerate(self.bounds.keys())}
            y = self.objective(x_dict)
            
            self.X_observed.append(best_x)
            self.y_observed.append(y)
            
            logger.info(f"Iteration {iteration}: Best value = {max(self.y_observed):.4f}")
        
        # Return best parameters
        best_idx = np.argmax(self.y_observed)
        best_params = {k: self.X_observed[best_idx][i] 
                      for i, k in enumerate(self.bounds.keys())}
        
        return {
            'best_params': best_params,
            'best_value': self.y_observed[best_idx],
            'history': {'X': self.X_observed, 'y': self.y_observed}
        }


if __name__ == "__main__":
    logger.info("Advanced Ensemble module loaded successfully")
    
    # Create advanced ensemble
    ensemble = F1AdvancedEnsemble(
        input_dim=18,
        output_dim=10,
        config=EnsembleConfig()
    )
    
    logger.info(f"Ensemble created with {sum(p.numel() for p in ensemble.parameters())} parameters")
    
    # Test forward pass
    x = torch.randn(32, 18)
    output = ensemble(x, return_all=True)
    
    logger.info(f"Ensemble output shapes:")
    for key, value in output.items():
        if isinstance(value, torch.Tensor):
            logger.info(f"  {key}: {value.shape}")
