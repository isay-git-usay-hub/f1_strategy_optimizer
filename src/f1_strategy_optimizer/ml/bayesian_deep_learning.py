"""
Bayesian Deep Learning for F1 Strategy Optimization.

This module implements uncertainty quantification techniques:
- Monte Carlo Dropout
- Bayesian Neural Networks
- Variational Inference
- Gaussian Processes for lap time modeling
- Ensemble uncertainty estimation
- Epistemic vs Aleatoric uncertainty
- Confidence-aware decision making
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Normal, Categorical, kl_divergence
import numpy as np
from typing import Dict, List, Tuple, Any, Optional, Union
from dataclasses import dataclass
import logging
from enum import Enum

logger = logging.getLogger(__name__)


class UncertaintyType(Enum):
    """Types of uncertainty in predictions."""
    EPISTEMIC = "epistemic"  # Model uncertainty
    ALEATORIC = "aleatoric"  # Data uncertainty
    TOTAL = "total"  # Combined uncertainty


@dataclass
class UncertainPrediction:
    """Prediction with uncertainty estimates."""
    mean: torch.Tensor
    variance: torch.Tensor
    epistemic_uncertainty: torch.Tensor
    aleatoric_uncertainty: torch.Tensor
    confidence: float
    samples: Optional[torch.Tensor] = None


class BayesianLinear(nn.Module):
    """
    Bayesian linear layer with weight uncertainty.
    Uses variational inference with reparameterization trick.
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        prior_var: float = 1.0,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.device = device
        
        # Weight parameters
        self.weight_mu = nn.Parameter(torch.zeros(out_features, in_features))
        self.weight_rho = nn.Parameter(torch.zeros(out_features, in_features))
        
        # Bias parameters
        self.bias_mu = nn.Parameter(torch.zeros(out_features))
        self.bias_rho = nn.Parameter(torch.zeros(out_features))
        
        # Prior distributions
        self.weight_prior = Normal(0, prior_var)
        self.bias_prior = Normal(0, prior_var)
        
        # Initialize parameters
        self.reset_parameters()
        self.to(device)
    
    def reset_parameters(self):
        """Initialize parameters."""
        # Initialize means with Xavier normal
        nn.init.xavier_normal_(self.weight_mu)
        nn.init.zeros_(self.bias_mu)
        
        # Initialize log-variances
        nn.init.constant_(self.weight_rho, -3)
        nn.init.constant_(self.bias_rho, -3)
    
    def forward(self, x: torch.Tensor, sample: bool = True) -> torch.Tensor:
        """
        Forward pass with optional sampling.
        
        Args:
            x: Input tensor
            sample: Whether to sample weights
        
        Returns:
            Output tensor
        """
        if sample:
            # Sample weights using reparameterization trick
            weight_epsilon = torch.randn_like(self.weight_mu)
            weight_sigma = torch.log1p(torch.exp(self.weight_rho))
            weight = self.weight_mu + weight_sigma * weight_epsilon
            
            bias_epsilon = torch.randn_like(self.bias_mu)
            bias_sigma = torch.log1p(torch.exp(self.bias_rho))
            bias = self.bias_mu + bias_sigma * bias_epsilon
        else:
            # Use mean weights
            weight = self.weight_mu
            bias = self.bias_mu
        
        return F.linear(x, weight, bias)
    
    def kl_divergence(self) -> torch.Tensor:
        """Calculate KL divergence between posterior and prior."""
        weight_sigma = torch.log1p(torch.exp(self.weight_rho))
        weight_posterior = Normal(self.weight_mu, weight_sigma)
        
        bias_sigma = torch.log1p(torch.exp(self.bias_rho))
        bias_posterior = Normal(self.bias_mu, bias_sigma)
        
        kl_weight = kl_divergence(weight_posterior, self.weight_prior).sum()
        kl_bias = kl_divergence(bias_posterior, self.bias_prior).sum()
        
        return kl_weight + kl_bias


class MCDropout(nn.Module):
    """
    Monte Carlo Dropout for uncertainty estimation.
    Keeps dropout active during inference.
    """
    
    def __init__(self, p: float = 0.1):
        super().__init__()
        self.p = p
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply dropout even during evaluation."""
        return F.dropout(x, p=self.p, training=True)


class BayesianF1Network(nn.Module):
    """
    Bayesian Neural Network for F1 strategy with uncertainty quantification.
    """
    
    def __init__(
        self,
        input_dim: int = 18,
        hidden_dim: int = 256,
        output_dim: int = 10,
        n_layers: int = 3,
        dropout_rate: float = 0.1,
        use_variational: bool = True,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.use_variational = use_variational
        self.device = device
        
        layers = []
        in_dim = input_dim
        
        for i in range(n_layers - 1):
            if use_variational:
                layers.append(BayesianLinear(in_dim, hidden_dim, device=device))
            else:
                layers.append(nn.Linear(in_dim, hidden_dim))
            
            layers.append(nn.ReLU())
            layers.append(MCDropout(dropout_rate))
            in_dim = hidden_dim
        
        # Output layer with both mean and variance
        if use_variational:
            self.output_mean = BayesianLinear(hidden_dim, output_dim, device=device)
            self.output_log_var = BayesianLinear(hidden_dim, output_dim, device=device)
        else:
            self.output_mean = nn.Linear(hidden_dim, output_dim)
            self.output_log_var = nn.Linear(hidden_dim, output_dim)
        
        self.feature_extractor = nn.Sequential(*layers)
        self.to(device)
    
    def forward(
        self,
        x: torch.Tensor,
        n_samples: int = 1
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with uncertainty estimation.
        
        Args:
            x: Input tensor
            n_samples: Number of forward passes for MC estimation
        
        Returns:
            Mean and variance predictions
        """
        if n_samples > 1:
            # Monte Carlo sampling
            means = []
            log_vars = []
            
            for _ in range(n_samples):
                features = self.feature_extractor(x)
                mean = self.output_mean(features, sample=self.use_variational)
                log_var = self.output_log_var(features, sample=self.use_variational)
                means.append(mean)
                log_vars.append(log_var)
            
            means = torch.stack(means)
            log_vars = torch.stack(log_vars)
            
            # Calculate statistics
            mean_pred = means.mean(dim=0)
            
            # Total uncertainty = epistemic + aleatoric
            aleatoric_var = torch.exp(log_vars).mean(dim=0)
            epistemic_var = means.var(dim=0)
            total_var = aleatoric_var + epistemic_var
            
            return mean_pred, total_var
        else:
            features = self.feature_extractor(x)
            mean = self.output_mean(features, sample=self.use_variational)
            log_var = self.output_log_var(features, sample=self.use_variational)
            return mean, torch.exp(log_var)
    
    def predict_with_uncertainty(
        self,
        x: torch.Tensor,
        n_samples: int = 100
    ) -> UncertainPrediction:
        """
        Make prediction with detailed uncertainty estimates.
        
        Args:
            x: Input tensor
            n_samples: Number of MC samples
        
        Returns:
            UncertainPrediction object
        """
        # Collect samples
        means = []
        vars = []
        
        for _ in range(n_samples):
            features = self.feature_extractor(x)
            mean = self.output_mean(features, sample=True)
            log_var = self.output_log_var(features, sample=True)
            means.append(mean)
            vars.append(torch.exp(log_var))
        
        means = torch.stack(means)
        vars = torch.stack(vars)
        
        # Calculate uncertainties
        mean_pred = means.mean(dim=0)
        epistemic_uncertainty = means.var(dim=0)
        aleatoric_uncertainty = vars.mean(dim=0)
        total_variance = epistemic_uncertainty + aleatoric_uncertainty
        
        # Calculate confidence (inverse of uncertainty)
        confidence = 1.0 / (1.0 + total_variance.mean().item())
        
        return UncertainPrediction(
            mean=mean_pred,
            variance=total_variance,
            epistemic_uncertainty=epistemic_uncertainty,
            aleatoric_uncertainty=aleatoric_uncertainty,
            confidence=confidence,
            samples=means
        )
    
    def elbo_loss(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        n_samples: int = 1,
        kl_weight: float = 1.0
    ) -> torch.Tensor:
        """
        Evidence Lower Bound loss for variational inference.
        
        Args:
            x: Input tensor
            y: Target tensor
            n_samples: Number of samples
            kl_weight: Weight for KL divergence term
        
        Returns:
            ELBO loss
        """
        # Likelihood term
        mean, var = self.forward(x, n_samples)
        likelihood = -F.cross_entropy(mean, y)
        
        # KL divergence term
        kl_div = 0
        if self.use_variational:
            for module in self.modules():
                if isinstance(module, BayesianLinear):
                    kl_div += module.kl_divergence()
        
        # ELBO = likelihood - KL
        elbo = likelihood - kl_weight * kl_div / x.size(0)
        
        return -elbo  # Return negative ELBO as loss


class DeepEnsemble(nn.Module):
    """
    Deep ensemble for uncertainty estimation.
    Trains multiple models with different initializations.
    """
    
    def __init__(
        self,
        base_model_class: type,
        n_models: int = 5,
        model_kwargs: Dict[str, Any] = {},
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.n_models = n_models
        self.device = device
        
        # Create ensemble of models
        self.models = nn.ModuleList([
            base_model_class(**model_kwargs).to(device)
            for _ in range(n_models)
        ])
        
        # Individual optimizers for each model
        self.optimizers = [
            optim.Adam(model.parameters(), lr=1e-3)
            for model in self.models
        ]
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through ensemble.
        
        Args:
            x: Input tensor
        
        Returns:
            Mean and variance across ensemble
        """
        predictions = []
        
        for model in self.models:
            with torch.no_grad():
                pred = model(x)
                predictions.append(pred)
        
        predictions = torch.stack(predictions)
        
        # Calculate mean and variance
        mean = predictions.mean(dim=0)
        variance = predictions.var(dim=0)
        
        return mean, variance
    
    def train_step(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        model_idx: Optional[int] = None
    ) -> Dict[str, float]:
        """
        Training step for ensemble.
        
        Args:
            x: Input tensor
            y: Target tensor
            model_idx: Specific model to train (None for all)
        
        Returns:
            Dictionary with losses
        """
        losses = {}
        
        if model_idx is not None:
            # Train specific model
            model = self.models[model_idx]
            optimizer = self.optimizers[model_idx]
            
            pred = model(x)
            loss = F.cross_entropy(pred, y)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            losses[f'model_{model_idx}_loss'] = loss.item()
        else:
            # Train all models
            for i, (model, optimizer) in enumerate(zip(self.models, self.optimizers)):
                pred = model(x)
                loss = F.cross_entropy(pred, y)
                
                # Add diversity term to encourage different predictions
                if i > 0:
                    prev_pred = self.models[i-1](x).detach()
                    diversity_loss = -F.mse_loss(pred, prev_pred) * 0.1
                    loss = loss + diversity_loss
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                losses[f'model_{i}_loss'] = loss.item()
        
        return losses
    
    def predict_with_uncertainty(self, x: torch.Tensor) -> UncertainPrediction:
        """
        Predict with uncertainty using ensemble.
        
        Args:
            x: Input tensor
        
        Returns:
            UncertainPrediction object
        """
        predictions = []
        
        with torch.no_grad():
            for model in self.models:
                pred = model(x)
                predictions.append(pred)
        
        predictions = torch.stack(predictions)
        
        # Calculate statistics
        mean = predictions.mean(dim=0)
        variance = predictions.var(dim=0)
        
        # For ensemble, all uncertainty is epistemic
        epistemic_uncertainty = variance
        aleatoric_uncertainty = torch.zeros_like(variance)
        
        confidence = 1.0 / (1.0 + variance.mean().item())
        
        return UncertainPrediction(
            mean=mean,
            variance=variance,
            epistemic_uncertainty=epistemic_uncertainty,
            aleatoric_uncertainty=aleatoric_uncertainty,
            confidence=confidence,
            samples=predictions
        )


class GaussianProcessF1(nn.Module):
    """
    Gaussian Process for F1 lap time modeling with uncertainty.
    Uses neural network features with GP head.
    """
    
    def __init__(
        self,
        input_dim: int = 18,
        hidden_dim: int = 128,
        feature_dim: int = 64,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.device = device
        self.feature_dim = feature_dim
        
        # Feature extractor
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feature_dim)
        )
        
        # RBF kernel parameters
        self.length_scale = nn.Parameter(torch.ones(feature_dim))
        self.signal_variance = nn.Parameter(torch.ones(1))
        self.noise_variance = nn.Parameter(torch.ones(1) * 0.1)
        
        self.to(device)
    
    def rbf_kernel(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """
        RBF (Gaussian) kernel function.
        
        Args:
            x1: First set of points (n1, feature_dim)
            x2: Second set of points (n2, feature_dim)
        
        Returns:
            Kernel matrix (n1, n2)
        """
        # Scaled Euclidean distance
        x1 = x1 / self.length_scale
        x2 = x2 / self.length_scale
        
        dist = torch.cdist(x1, x2, p=2)
        
        # RBF kernel
        K = self.signal_variance * torch.exp(-0.5 * dist ** 2)
        
        return K
    
    def forward(
        self,
        x_train: torch.Tensor,
        y_train: torch.Tensor,
        x_test: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        GP prediction with uncertainty.
        
        Args:
            x_train: Training inputs
            y_train: Training targets
            x_test: Test inputs
        
        Returns:
            Mean and variance predictions
        """
        # Extract features
        train_features = self.feature_extractor(x_train)
        test_features = self.feature_extractor(x_test)
        
        # Compute kernel matrices
        K_train = self.rbf_kernel(train_features, train_features)
        K_train = K_train + torch.eye(K_train.size(0)).to(self.device) * self.noise_variance
        
        K_test_train = self.rbf_kernel(test_features, train_features)
        K_test = self.rbf_kernel(test_features, test_features)
        
        # GP prediction
        L = torch.linalg.cholesky(K_train)
        alpha = torch.linalg.solve(L, y_train.unsqueeze(-1))
        alpha = torch.linalg.solve(L.T, alpha)
        
        # Mean prediction
        mean = K_test_train @ alpha
        mean = mean.squeeze(-1)
        
        # Variance prediction
        v = torch.linalg.solve(L, K_test_train.T)
        variance = torch.diag(K_test) - (v ** 2).sum(dim=0)
        variance = variance + self.noise_variance
        
        return mean, variance


class UncertaintyAwareF1Strategy(nn.Module):
    """
    Complete F1 strategy system with uncertainty-aware decision making.
    """
    
    def __init__(
        self,
        state_dim: int = 18,
        action_dim: int = 10,
        hidden_dim: int = 256,
        uncertainty_method: str = 'bayesian',  # 'bayesian', 'ensemble', 'dropout'
        risk_sensitivity: float = 0.5,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.uncertainty_method = uncertainty_method
        self.risk_sensitivity = risk_sensitivity
        self.device = device
        
        # Create uncertainty-aware model
        if uncertainty_method == 'bayesian':
            self.model = BayesianF1Network(
                input_dim=state_dim,
                hidden_dim=hidden_dim,
                output_dim=action_dim,
                use_variational=True,
                device=device
            )
        elif uncertainty_method == 'ensemble':
            self.model = DeepEnsemble(
                base_model_class=self._create_base_model,
                n_models=5,
                model_kwargs={'input_dim': state_dim, 'output_dim': action_dim},
                device=device
            )
        elif uncertainty_method == 'dropout':
            self.model = BayesianF1Network(
                input_dim=state_dim,
                hidden_dim=hidden_dim,
                output_dim=action_dim,
                use_variational=False,
                dropout_rate=0.2,
                device=device
            )
        
        # Value network for risk-aware decisions
        self.value_network = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            MCDropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            MCDropout(0.1),
            nn.Linear(hidden_dim, 1)
        )
        
        # Risk assessment network
        self.risk_network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
        
        self.to(device)
    
    def _create_base_model(self, input_dim: int, output_dim: int) -> nn.Module:
        """Create base model for ensemble."""
        return nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, output_dim)
        )
    
    def make_decision(
        self,
        state: torch.Tensor,
        n_samples: int = 50
    ) -> Dict[str, torch.Tensor]:
        """
        Make risk-aware decision with uncertainty.
        
        Args:
            state: Current state
            n_samples: Number of uncertainty samples
        
        Returns:
            Dictionary with decision and uncertainty info
        """
        # Get prediction with uncertainty
        if hasattr(self.model, 'predict_with_uncertainty'):
            prediction = self.model.predict_with_uncertainty(state, n_samples)
        else:
            mean, var = self.model(state)
            prediction = UncertainPrediction(
                mean=mean,
                variance=var,
                epistemic_uncertainty=var,
                aleatoric_uncertainty=torch.zeros_like(var),
                confidence=1.0 / (1.0 + var.mean().item())
            )
        
        # Assess risk level
        risk_level = self.risk_network(state)
        
        # Risk-adjusted action selection
        if prediction.confidence < 0.5 or risk_level > 0.7:
            # High uncertainty or risk - choose conservative action
            action_logits = prediction.mean
            
            # Penalize risky actions based on uncertainty
            uncertainty_penalty = prediction.variance * self.risk_sensitivity
            action_logits = action_logits - uncertainty_penalty
            
            # Add exploration bonus for high uncertainty
            exploration_bonus = torch.sqrt(prediction.epistemic_uncertainty) * 0.1
            action_logits = action_logits + exploration_bonus
        else:
            # Low uncertainty - use mean prediction
            action_logits = prediction.mean
        
        # Sample action from distribution
        action_probs = F.softmax(action_logits, dim=-1)
        
        # Calculate value with uncertainty
        values = []
        for _ in range(min(n_samples, 10)):
            action_sample = Categorical(action_probs).sample()
            action_one_hot = F.one_hot(action_sample, self.action_dim).float()
            value_input = torch.cat([state, action_one_hot], dim=-1)
            value = self.value_network(value_input)
            values.append(value)
        
        values = torch.stack(values)
        value_mean = values.mean(dim=0)
        value_std = values.std(dim=0)
        
        return {
            'action_logits': action_logits,
            'action_probs': action_probs,
            'epistemic_uncertainty': prediction.epistemic_uncertainty,
            'aleatoric_uncertainty': prediction.aleatoric_uncertainty,
            'total_uncertainty': prediction.variance,
            'confidence': prediction.confidence,
            'risk_level': risk_level,
            'value_mean': value_mean,
            'value_std': value_std,
            'risk_adjusted_value': value_mean - self.risk_sensitivity * value_std
        }
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Standard forward pass."""
        if self.uncertainty_method == 'ensemble':
            mean, _ = self.model(state)
            return mean
        else:
            mean, _ = self.model(state, n_samples=1)
            return mean


class ActiveLearningF1(nn.Module):
    """
    Active learning for F1 strategy using uncertainty to guide data collection.
    """
    
    def __init__(
        self,
        model: UncertaintyAwareF1Strategy,
        acquisition_function: str = 'bald',  # 'bald', 'max_entropy', 'variance'
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.model = model
        self.acquisition_function = acquisition_function
        self.device = device
    
    def calculate_acquisition_score(
        self,
        state: torch.Tensor,
        n_samples: int = 50
    ) -> torch.Tensor:
        """
        Calculate acquisition score for active learning.
        
        Args:
            state: State to evaluate
            n_samples: Number of MC samples
        
        Returns:
            Acquisition score
        """
        decision = self.model.make_decision(state, n_samples)
        
        if self.acquisition_function == 'bald':
            # Bayesian Active Learning by Disagreement
            # High epistemic uncertainty = high acquisition score
            score = decision['epistemic_uncertainty'].mean()
            
        elif self.acquisition_function == 'max_entropy':
            # Maximum entropy
            probs = decision['action_probs']
            entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=-1)
            score = entropy.mean()
            
        elif self.acquisition_function == 'variance':
            # Maximum variance
            score = decision['total_uncertainty'].mean()
            
        else:
            raise ValueError(f"Unknown acquisition function: {self.acquisition_function}")
        
        return score
    
    def select_informative_states(
        self,
        candidate_states: torch.Tensor,
        n_select: int = 10
    ) -> torch.Tensor:
        """
        Select most informative states for training.
        
        Args:
            candidate_states: Pool of candidate states
            n_select: Number of states to select
        
        Returns:
            Indices of selected states
        """
        scores = []
        
        for state in candidate_states:
            score = self.calculate_acquisition_score(state.unsqueeze(0))
            scores.append(score)
        
        scores = torch.stack(scores)
        
        # Select top scoring states
        _, indices = torch.topk(scores, min(n_select, len(scores)))
        
        return indices


if __name__ == "__main__":
    # Example usage
    logger.info("Bayesian Deep Learning module loaded successfully")
    
    # Create uncertainty-aware F1 strategy
    strategy = UncertaintyAwareF1Strategy(
        state_dim=18,
        action_dim=10,
        uncertainty_method='bayesian'
    )
    
    logger.info(f"UncertaintyAwareF1Strategy created with {sum(p.numel() for p in strategy.parameters())} parameters")
    
    # Test decision making with uncertainty
    state = torch.randn(1, 18)
    decision = strategy.make_decision(state, n_samples=20)
    
    logger.info(f"Decision confidence: {decision['confidence']:.3f}")
    logger.info(f"Risk level: {decision['risk_level'].item():.3f}")
