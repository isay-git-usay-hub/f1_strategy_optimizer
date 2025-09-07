"""
Explainable AI Framework for F1 Strategy Optimization.

This module provides interpretability tools for understanding model decisions:
- SHAP (SHapley Additive exPlanations) for feature importance
- LIME (Local Interpretable Model-agnostic Explanations) for local explanations
- Attention visualization for transformer models
- Counterfactual explanations
- Decision tree surrogates
- Feature interaction analysis
- Temporal importance analysis
- Strategy decision paths
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Optional, Union, Callable
from dataclasses import dataclass
import logging
import shap
import lime
import lime.lime_tabular
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import warnings

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)


@dataclass
class ExplanationConfig:
    """Configuration for explanation methods."""
    use_shap: bool = True
    use_lime: bool = True
    use_attention: bool = True
    use_counterfactuals: bool = True
    use_surrogates: bool = True
    num_samples: int = 1000
    num_features: int = 10
    background_samples: int = 100
    confidence_threshold: float = 0.8


class F1FeatureNames:
    """Standard feature names for F1 strategy models."""
    STATE_FEATURES = [
        'speed', 'acceleration', 'tire_age', 'fuel_load',
        'brake_temperature', 'engine_temperature', 'track_position',
        'gap_ahead', 'gap_behind', 'lap_number', 'tire_compound',
        'weather_condition', 'track_temperature', 'air_temperature',
        'drs_available', 'ers_charge', 'damage_level', 'pit_window'
    ]
    
    ACTION_FEATURES = [
        'pit_now', 'tire_choice', 'fuel_mode', 'ers_mode',
        'brake_bias', 'diff_setting', 'wing_angle',
        'overtake_attempt', 'defend_position', 'save_tires'
    ]
    
    PHYSICS_FEATURES = [
        'grip_level', 'drag_force', 'downforce', 'tire_temp',
        'fuel_consumption_rate', 'ers_recovery_rate',
        'brake_wear', 'engine_wear'
    ]


class SHAPExplainer:
    """
    SHAP-based explanation for F1 strategy models.
    """
    
    def __init__(
        self,
        model: nn.Module,
        background_data: Optional[torch.Tensor] = None,
        feature_names: Optional[List[str]] = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        """
        Initialize SHAP explainer.
        
        Args:
            model: PyTorch model to explain
            background_data: Background dataset for SHAP
            feature_names: Names of input features
            device: Device to use
        """
        self.model = model
        self.device = device
        self.feature_names = feature_names or F1FeatureNames.STATE_FEATURES
        
        # Prepare model wrapper for SHAP
        self.model_wrapper = self._create_model_wrapper()
        
        # Initialize SHAP explainer
        if background_data is None:
            background_data = torch.randn(100, len(self.feature_names)).to(device)
        
        self.background_data = background_data.cpu().numpy()
        self.explainer = shap.DeepExplainer(
            self.model_wrapper,
            self.background_data
        )
    
    def _create_model_wrapper(self) -> Callable:
        """Create a wrapper for the PyTorch model compatible with SHAP."""
        def wrapper(x):
            if isinstance(x, np.ndarray):
                x = torch.FloatTensor(x).to(self.device)
            with torch.no_grad():
                output = self.model(x)
                if isinstance(output, dict):
                    output = output.get('action_logits', output.get('output', None))
            return output.cpu().numpy()
        return wrapper
    
    def explain_instance(
        self,
        instance: torch.Tensor,
        target_class: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Explain a single instance using SHAP.
        
        Args:
            instance: Input instance to explain
            target_class: Target class for explanation (if classification)
        
        Returns:
            Dictionary with SHAP values and visualizations
        """
        instance_np = instance.cpu().numpy()
        
        # Calculate SHAP values
        shap_values = self.explainer.shap_values(instance_np)
        
        # Handle multi-output case
        if isinstance(shap_values, list):
            if target_class is not None:
                shap_values = shap_values[target_class]
            else:
                shap_values = np.mean(shap_values, axis=0)
        
        # Calculate feature importance
        feature_importance = np.abs(shap_values).mean(axis=0)
        importance_df = pd.DataFrame({
            'feature': self.feature_names[:len(feature_importance)],
            'importance': feature_importance
        }).sort_values('importance', ascending=False)
        
        return {
            'shap_values': shap_values,
            'feature_importance': importance_df,
            'base_value': self.explainer.expected_value,
            'instance_values': instance_np
        }
    
    def explain_strategy_decision(
        self,
        state: torch.Tensor,
        decision: str
    ) -> Dict[str, Any]:
        """
        Explain a specific strategy decision.
        
        Args:
            state: Current race state
            decision: Strategy decision made (e.g., 'pit_now', 'stay_out')
        
        Returns:
            Explanation of why this decision was made
        """
        explanation = self.explain_instance(state)
        
        # Find key factors for this decision
        top_features = explanation['feature_importance'].head(5)
        
        # Create narrative explanation
        narrative = f"Decision: {decision}\n"
        narrative += "Key factors:\n"
        
        for _, row in top_features.iterrows():
            feature = row['feature']
            importance = row['importance']
            value = state[0, self.feature_names.index(feature)].item()
            
            if feature == 'tire_age' and importance > 0.1:
                narrative += f"- Tire age ({value:.1f} laps) significantly influenced the decision\n"
            elif feature == 'fuel_load' and importance > 0.1:
                narrative += f"- Fuel load ({value:.1f} kg) was a critical factor\n"
            elif feature == 'gap_ahead' and importance > 0.1:
                narrative += f"- Gap to car ahead ({value:.1f} seconds) affected strategy\n"
        
        return {
            'explanation': explanation,
            'narrative': narrative,
            'confidence': self._calculate_decision_confidence(state, decision)
        }
    
    def _calculate_decision_confidence(
        self,
        state: torch.Tensor,
        decision: str
    ) -> float:
        """Calculate confidence in a decision."""
        with torch.no_grad():
            output = self.model(state)
            if isinstance(output, dict):
                logits = output.get('action_logits', output.get('output', None))
            else:
                logits = output
            
            probs = F.softmax(logits, dim=-1)
            # Map decision to action index (simplified)
            action_idx = 0 if decision == 'pit_now' else 1
            confidence = probs[0, action_idx].item()
        
        return confidence


class LIMEExplainer:
    """
    LIME-based local explanation for F1 models.
    """
    
    def __init__(
        self,
        model: nn.Module,
        training_data: Optional[np.ndarray] = None,
        feature_names: Optional[List[str]] = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        """
        Initialize LIME explainer.
        
        Args:
            model: Model to explain
            training_data: Training data for LIME
            feature_names: Feature names
            device: Device to use
        """
        self.model = model
        self.device = device
        self.feature_names = feature_names or F1FeatureNames.STATE_FEATURES
        
        # Initialize training data if not provided
        if training_data is None:
            training_data = np.random.randn(1000, len(self.feature_names))
        
        # Create LIME explainer
        self.explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data,
            feature_names=self.feature_names,
            mode='classification',
            discretize_continuous=True
        )
        
        # Model wrapper
        self.model_wrapper = self._create_model_wrapper()
    
    def _create_model_wrapper(self) -> Callable:
        """Create model wrapper for LIME."""
        def wrapper(x):
            if isinstance(x, np.ndarray):
                x = torch.FloatTensor(x).to(self.device)
            with torch.no_grad():
                output = self.model(x)
                if isinstance(output, dict):
                    output = output.get('action_logits', output.get('output', None))
                probs = F.softmax(output, dim=-1)
            return probs.cpu().numpy()
        return wrapper
    
    def explain_instance(
        self,
        instance: np.ndarray,
        num_features: int = 10,
        num_samples: int = 5000
    ) -> Dict[str, Any]:
        """
        Explain instance using LIME.
        
        Args:
            instance: Instance to explain
            num_features: Number of features to show
            num_samples: Number of samples for LIME
        
        Returns:
            LIME explanation
        """
        # Get LIME explanation
        explanation = self.explainer.explain_instance(
            instance,
            self.model_wrapper,
            num_features=num_features,
            num_samples=num_samples
        )
        
        # Extract feature weights
        feature_weights = explanation.as_list()
        
        # Create DataFrame for better visualization
        weights_df = pd.DataFrame(feature_weights, columns=['condition', 'weight'])
        weights_df = weights_df.sort_values('weight', key=abs, ascending=False)
        
        return {
            'explanation': explanation,
            'feature_weights': weights_df,
            'local_prediction': explanation.local_pred,
            'score': explanation.score
        }
    
    def explain_lap_time_factors(
        self,
        state: torch.Tensor,
        predicted_lap_time: float
    ) -> Dict[str, Any]:
        """
        Explain factors affecting lap time prediction.
        
        Args:
            state: Current state
            predicted_lap_time: Predicted lap time
        
        Returns:
            Factors affecting lap time
        """
        state_np = state.cpu().numpy().flatten()
        explanation = self.explain_instance(state_np, num_features=8)
        
        # Interpret in racing context
        factors = []
        for condition, weight in explanation['feature_weights'].values:
            if 'tire_age' in condition and weight < 0:
                factors.append(f"Fresh tires improving lap time by ~{abs(weight):.2f}s")
            elif 'fuel_load' in condition and weight > 0:
                factors.append(f"Heavy fuel load costing ~{weight:.2f}s")
            elif 'track_temperature' in condition:
                temp_effect = "helping" if weight < 0 else "hurting"
                factors.append(f"Track temperature {temp_effect} by ~{abs(weight):.2f}s")
        
        return {
            'predicted_lap_time': predicted_lap_time,
            'key_factors': factors,
            'detailed_explanation': explanation
        }


class AttentionVisualizer:
    """
    Visualize attention mechanisms in transformer-based F1 models.
    """
    
    def __init__(
        self,
        model: nn.Module,
        layer_names: Optional[List[str]] = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        """
        Initialize attention visualizer.
        
        Args:
            model: Model with attention mechanisms
            layer_names: Names of attention layers to track
            device: Device to use
        """
        self.model = model
        self.device = device
        self.layer_names = layer_names or []
        self.attention_weights = {}
        
        # Register hooks for attention layers
        self._register_attention_hooks()
    
    def _register_attention_hooks(self):
        """Register forward hooks to capture attention weights."""
        def get_attention_hook(name):
            def hook(module, input, output):
                if isinstance(output, tuple) and len(output) > 1:
                    # Assuming attention weights are second output
                    self.attention_weights[name] = output[1].detach()
                elif hasattr(module, 'attention_weights'):
                    self.attention_weights[name] = module.attention_weights.detach()
            return hook
        
        # Find and hook attention layers
        for name, module in self.model.named_modules():
            if 'attention' in name.lower() or 'attn' in name.lower():
                module.register_forward_hook(get_attention_hook(name))
                if name not in self.layer_names:
                    self.layer_names.append(name)
    
    def visualize_attention(
        self,
        state: torch.Tensor,
        layer_name: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Visualize attention weights for given input.
        
        Args:
            state: Input state
            layer_name: Specific layer to visualize
        
        Returns:
            Attention visualization data
        """
        # Forward pass to collect attention weights
        with torch.no_grad():
            _ = self.model(state)
        
        if layer_name:
            if layer_name in self.attention_weights:
                weights = self.attention_weights[layer_name]
            else:
                logger.warning(f"Layer {layer_name} not found in attention weights")
                return {}
        else:
            # Use first available attention layer
            if self.attention_weights:
                layer_name = list(self.attention_weights.keys())[0]
                weights = self.attention_weights[layer_name]
            else:
                logger.warning("No attention weights captured")
                return {}
        
        # Process attention weights
        weights_np = weights.cpu().numpy()
        
        # Average over heads if multi-head attention
        if weights_np.ndim > 2:
            weights_np = weights_np.mean(axis=0)
        
        return {
            'layer_name': layer_name,
            'attention_weights': weights_np,
            'shape': weights_np.shape,
            'max_attention': np.max(weights_np),
            'min_attention': np.min(weights_np)
        }
    
    def explain_temporal_attention(
        self,
        sequence: torch.Tensor,
        timestamps: Optional[List[float]] = None
    ) -> Dict[str, Any]:
        """
        Explain temporal attention patterns in sequence data.
        
        Args:
            sequence: Sequence of states
            timestamps: Optional timestamps for each state
        
        Returns:
            Temporal attention analysis
        """
        attention_data = self.visualize_attention(sequence)
        
        if not attention_data:
            return {}
        
        weights = attention_data['attention_weights']
        
        # Analyze temporal patterns
        temporal_importance = weights.mean(axis=0)
        
        # Find critical moments
        threshold = np.percentile(temporal_importance, 75)
        critical_indices = np.where(temporal_importance > threshold)[0]
        
        critical_moments = []
        for idx in critical_indices:
            timestamp = timestamps[idx] if timestamps else idx
            importance = temporal_importance[idx]
            critical_moments.append({
                'timestamp': timestamp,
                'importance': float(importance),
                'context': self._interpret_moment(idx, sequence)
            })
        
        return {
            'temporal_importance': temporal_importance,
            'critical_moments': critical_moments,
            'attention_pattern': self._classify_attention_pattern(weights)
        }
    
    def _interpret_moment(self, idx: int, sequence: torch.Tensor) -> str:
        """Interpret what makes a moment critical."""
        # Simplified interpretation
        if idx < len(sequence) * 0.2:
            return "Race start phase"
        elif idx > len(sequence) * 0.8:
            return "Final stint"
        else:
            return "Mid-race strategic window"
    
    def _classify_attention_pattern(self, weights: np.ndarray) -> str:
        """Classify the type of attention pattern."""
        # Simple pattern classification
        diagonal_strength = np.mean(np.diag(weights))
        off_diagonal = np.mean(weights) - diagonal_strength
        
        if diagonal_strength > 0.7:
            return "Local/Sequential focus"
        elif off_diagonal > 0.3:
            return "Global/Distributed attention"
        else:
            return "Mixed attention pattern"


class CounterfactualExplainer:
    """
    Generate counterfactual explanations for F1 strategy decisions.
    """
    
    def __init__(
        self,
        model: nn.Module,
        feature_ranges: Optional[Dict[str, Tuple[float, float]]] = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        """
        Initialize counterfactual explainer.
        
        Args:
            model: Model to explain
            feature_ranges: Valid ranges for each feature
            device: Device to use
        """
        self.model = model
        self.device = device
        self.feature_ranges = feature_ranges or self._get_default_ranges()
    
    def _get_default_ranges(self) -> Dict[str, Tuple[float, float]]:
        """Get default F1 feature ranges."""
        return {
            'speed': (0, 350),
            'tire_age': (0, 50),
            'fuel_load': (0, 110),
            'gap_ahead': (0, 120),
            'lap_number': (0, 70),
            'tire_temperature': (60, 150),
            'brake_temperature': (200, 1000)
        }
    
    def generate_counterfactual(
        self,
        original_state: torch.Tensor,
        target_action: int,
        max_changes: int = 3,
        num_iterations: int = 100
    ) -> Dict[str, Any]:
        """
        Generate counterfactual explanation.
        
        Args:
            original_state: Original state
            target_action: Desired action
            max_changes: Maximum features to change
            num_iterations: Optimization iterations
        
        Returns:
            Counterfactual state and changes
        """
        counterfactual = original_state.clone().requires_grad_(True)
        optimizer = torch.optim.Adam([counterfactual], lr=0.01)
        
        original_output = self.model(original_state)
        if isinstance(original_output, dict):
            original_action = original_output['action_logits'].argmax().item()
        else:
            original_action = original_output.argmax().item()
        
        best_counterfactual = None
        best_loss = float('inf')
        
        for _ in range(num_iterations):
            optimizer.zero_grad()
            
            # Forward pass
            output = self.model(counterfactual)
            if isinstance(output, dict):
                logits = output['action_logits']
            else:
                logits = output
            
            # Loss: maximize target action probability
            action_loss = -F.log_softmax(logits, dim=-1)[0, target_action]
            
            # Sparsity constraint (minimize changes)
            change_loss = torch.norm(counterfactual - original_state, p=1)
            
            # Total loss
            loss = action_loss + 0.1 * change_loss
            
            if loss.item() < best_loss:
                best_loss = loss.item()
                best_counterfactual = counterfactual.clone()
            
            loss.backward()
            optimizer.step()
            
            # Clip to valid ranges
            with torch.no_grad():
                for i, (min_val, max_val) in enumerate(self.feature_ranges.values()):
                    if i < counterfactual.shape[1]:
                        counterfactual[0, i].clamp_(min_val, max_val)
        
        # Identify changes
        changes = self._identify_changes(original_state, best_counterfactual)
        
        return {
            'original_state': original_state,
            'counterfactual_state': best_counterfactual,
            'original_action': original_action,
            'target_action': target_action,
            'changes': changes,
            'success': self._verify_counterfactual(best_counterfactual, target_action)
        }
    
    def _identify_changes(
        self,
        original: torch.Tensor,
        counterfactual: torch.Tensor
    ) -> List[Dict[str, Any]]:
        """Identify feature changes between original and counterfactual."""
        changes = []
        feature_names = F1FeatureNames.STATE_FEATURES
        
        for i in range(min(original.shape[1], len(feature_names))):
            orig_val = original[0, i].item()
            cf_val = counterfactual[0, i].item()
            
            if abs(orig_val - cf_val) > 0.01:
                changes.append({
                    'feature': feature_names[i],
                    'original': orig_val,
                    'counterfactual': cf_val,
                    'change': cf_val - orig_val,
                    'relative_change': (cf_val - orig_val) / (abs(orig_val) + 1e-6)
                })
        
        return sorted(changes, key=lambda x: abs(x['change']), reverse=True)
    
    def _verify_counterfactual(
        self,
        counterfactual: torch.Tensor,
        target_action: int
    ) -> bool:
        """Verify if counterfactual achieves target action."""
        with torch.no_grad():
            output = self.model(counterfactual)
            if isinstance(output, dict):
                predicted = output['action_logits'].argmax().item()
            else:
                predicted = output.argmax().item()
        return predicted == target_action
    
    def what_if_analysis(
        self,
        state: torch.Tensor,
        scenarios: Dict[str, Dict[str, float]]
    ) -> Dict[str, Any]:
        """
        Perform what-if analysis for different scenarios.
        
        Args:
            state: Current state
            scenarios: Dictionary of scenarios with feature changes
        
        Returns:
            Analysis results for each scenario
        """
        results = {}
        
        for scenario_name, changes in scenarios.items():
            # Apply changes
            modified_state = state.clone()
            feature_names = F1FeatureNames.STATE_FEATURES
            
            for feature, value in changes.items():
                if feature in feature_names:
                    idx = feature_names.index(feature)
                    if idx < modified_state.shape[1]:
                        modified_state[0, idx] = value
            
            # Get prediction
            with torch.no_grad():
                output = self.model(modified_state)
                if isinstance(output, dict):
                    action = output['action_logits'].argmax().item()
                    confidence = F.softmax(output['action_logits'], dim=-1).max().item()
                else:
                    action = output.argmax().item()
                    confidence = F.softmax(output, dim=-1).max().item()
            
            results[scenario_name] = {
                'action': action,
                'confidence': confidence,
                'changes': changes
            }
        
        return results


class DecisionTreeSurrogate:
    """
    Create interpretable decision tree surrogates for complex models.
    """
    
    def __init__(
        self,
        model: nn.Module,
        max_depth: int = 5,
        min_samples_split: int = 20,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        """
        Initialize decision tree surrogate.
        
        Args:
            model: Complex model to approximate
            max_depth: Maximum tree depth
            min_samples_split: Minimum samples to split
            device: Device to use
        """
        self.model = model
        self.device = device
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.surrogate = None
        self.feature_names = F1FeatureNames.STATE_FEATURES
    
    def fit_surrogate(
        self,
        data: torch.Tensor,
        num_samples: int = 10000
    ) -> Dict[str, Any]:
        """
        Fit decision tree surrogate to model.
        
        Args:
            data: Sample data
            num_samples: Number of samples to generate
        
        Returns:
            Surrogate model and metrics
        """
        # Generate predictions from complex model
        X = data.cpu().numpy()
        
        with torch.no_grad():
            data_tensor = torch.FloatTensor(X).to(self.device)
            output = self.model(data_tensor)
            
            if isinstance(output, dict):
                y = output['action_logits'].argmax(dim=-1).cpu().numpy()
            else:
                y = output.argmax(dim=-1).cpu().numpy()
        
        # Fit decision tree
        self.surrogate = DecisionTreeClassifier(
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split
        )
        self.surrogate.fit(X, y)
        
        # Calculate fidelity
        surrogate_pred = self.surrogate.predict(X)
        fidelity = np.mean(surrogate_pred == y)
        
        # Extract rules
        rules = self._extract_rules()
        
        # Feature importance
        importance = pd.DataFrame({
            'feature': self.feature_names[:X.shape[1]],
            'importance': self.surrogate.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return {
            'surrogate': self.surrogate,
            'fidelity': fidelity,
            'rules': rules,
            'feature_importance': importance,
            'tree_depth': self.surrogate.get_depth()
        }
    
    def _extract_rules(self) -> List[str]:
        """Extract interpretable rules from decision tree."""
        if self.surrogate is None:
            return []
        
        tree = self.surrogate.tree_
        feature_names = self.feature_names[:tree.n_features]
        
        rules = []
        
        def recurse(node, path):
            if tree.feature[node] != -2:  # Not a leaf
                name = feature_names[tree.feature[node]]
                threshold = tree.threshold[node]
                
                # Left branch
                left_path = path + f" AND {name} <= {threshold:.2f}"
                recurse(tree.children_left[node], left_path)
                
                # Right branch
                right_path = path + f" AND {name} > {threshold:.2f}"
                recurse(tree.children_right[node], right_path)
            else:  # Leaf node
                class_id = np.argmax(tree.value[node])
                confidence = tree.value[node][0][class_id] / tree.value[node][0].sum()
                if confidence > 0.7 and path:
                    rule = f"IF {path[5:]} THEN action={class_id} (conf={confidence:.2f})"
                    rules.append(rule)
        
        recurse(0, "")
        return rules[:10]  # Return top 10 rules


class F1ExplainableAI:
    """
    Complete Explainable AI system for F1 strategy optimization.
    """
    
    def __init__(
        self,
        model: nn.Module,
        config: ExplanationConfig = ExplanationConfig(),
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        """
        Initialize complete XAI system.
        
        Args:
            model: Model to explain
            config: Configuration for explanations
            device: Device to use
        """
        self.model = model
        self.config = config
        self.device = device
        
        # Initialize explainers based on config
        self.explainers = {}
        
        if config.use_shap:
            self.explainers['shap'] = SHAPExplainer(model, device=device)
        
        if config.use_lime:
            self.explainers['lime'] = LIMEExplainer(model, device=device)
        
        if config.use_attention:
            self.explainers['attention'] = AttentionVisualizer(model, device=device)
        
        if config.use_counterfactuals:
            self.explainers['counterfactual'] = CounterfactualExplainer(model, device=device)
        
        if config.use_surrogates:
            self.explainers['surrogate'] = DecisionTreeSurrogate(model, device=device)
    
    def explain_decision(
        self,
        state: torch.Tensor,
        decision: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Provide comprehensive explanation for a decision.
        
        Args:
            state: Current state
            decision: Decision to explain (if None, use model prediction)
        
        Returns:
            Comprehensive explanation
        """
        explanations = {}
        
        # Get model prediction if decision not provided
        if decision is None:
            with torch.no_grad():
                output = self.model(state)
                if isinstance(output, dict):
                    decision = output['action_logits'].argmax().item()
                else:
                    decision = output.argmax().item()
        
        # SHAP explanation
        if 'shap' in self.explainers:
            explanations['shap'] = self.explainers['shap'].explain_instance(state)
        
        # LIME explanation
        if 'lime' in self.explainers:
            state_np = state.cpu().numpy().flatten()
            explanations['lime'] = self.explainers['lime'].explain_instance(state_np)
        
        # Attention visualization
        if 'attention' in self.explainers:
            explanations['attention'] = self.explainers['attention'].visualize_attention(state)
        
        # Counterfactual
        if 'counterfactual' in self.explainers:
            # Find alternative decision
            alt_decision = (decision + 1) % 10  # Simple alternative
            explanations['counterfactual'] = self.explainers['counterfactual'].generate_counterfactual(
                state, alt_decision
            )
        
        # Synthesize explanations
        synthesis = self._synthesize_explanations(explanations, state, decision)
        
        return {
            'decision': decision,
            'explanations': explanations,
            'synthesis': synthesis
        }
    
    def _synthesize_explanations(
        self,
        explanations: Dict[str, Any],
        state: torch.Tensor,
        decision: int
    ) -> str:
        """
        Synthesize multiple explanations into coherent narrative.
        
        Args:
            explanations: Dictionary of explanations
            state: Current state
            decision: Decision made
        
        Returns:
            Narrative explanation
        """
        narrative = f"Strategy Decision: {self._interpret_decision(decision)}\n\n"
        
        # Add SHAP insights
        if 'shap' in explanations and 'feature_importance' in explanations['shap']:
            top_features = explanations['shap']['feature_importance'].head(3)
            narrative += "Key Factors (SHAP):\n"
            for _, row in top_features.iterrows():
                narrative += f"- {row['feature']}: importance {row['importance']:.3f}\n"
            narrative += "\n"
        
        # Add LIME insights
        if 'lime' in explanations and 'feature_weights' in explanations['lime']:
            narrative += "Local Explanation (LIME):\n"
            weights = explanations['lime']['feature_weights'].head(3)
            for _, row in weights.iterrows():
                narrative += f"- {row['condition']}: weight {row['weight']:.3f}\n"
            narrative += "\n"
        
        # Add counterfactual insights
        if 'counterfactual' in explanations and explanations['counterfactual']['success']:
            changes = explanations['counterfactual']['changes'][:2]
            narrative += "What would change the decision:\n"
            for change in changes:
                narrative += f"- {change['feature']}: {change['original']:.2f} → {change['counterfactual']:.2f}\n"
        
        return narrative
    
    def _interpret_decision(self, decision: int) -> str:
        """Interpret decision index as strategy action."""
        decisions = [
            "Pit now for fresh tires",
            "Stay out and extend stint",
            "Switch to aggressive fuel mode",
            "Conserve fuel",
            "Attempt overtake",
            "Defend position",
            "Save tires for later",
            "Push hard on current tires",
            "Prepare for rain",
            "Box for damage repair"
        ]
        return decisions[decision % len(decisions)]
    
    def generate_race_report(
        self,
        race_states: List[torch.Tensor],
        decisions: List[int],
        lap_times: List[float]
    ) -> Dict[str, Any]:
        """
        Generate explainable race strategy report.
        
        Args:
            race_states: States throughout race
            decisions: Decisions made
            lap_times: Lap times achieved
        
        Returns:
            Comprehensive race report
        """
        report = {
            'summary': {},
            'key_decisions': [],
            'performance_analysis': {},
            'recommendations': []
        }
        
        # Analyze key decisions
        for i, (state, decision) in enumerate(zip(race_states, decisions)):
            if self._is_key_decision(i, decisions):
                explanation = self.explain_decision(state, decision)
                report['key_decisions'].append({
                    'lap': i,
                    'decision': self._interpret_decision(decision),
                    'explanation': explanation['synthesis']
                })
        
        # Performance analysis
        report['performance_analysis'] = {
            'average_lap_time': np.mean(lap_times),
            'fastest_lap': min(lap_times),
            'slowest_lap': max(lap_times),
            'consistency': np.std(lap_times)
        }
        
        # Generate recommendations
        report['recommendations'] = self._generate_recommendations(
            race_states, decisions, lap_times
        )
        
        return report
    
    def _is_key_decision(self, lap: int, decisions: List[int]) -> bool:
        """Identify if a decision is key/strategic."""
        # Simple heuristic: decision changes or pit stops
        if lap == 0:
            return True
        if lap < len(decisions) - 1:
            return decisions[lap] != decisions[lap-1] or decisions[lap] == 0  # 0 = pit
        return False
    
    def _generate_recommendations(
        self,
        states: List[torch.Tensor],
        decisions: List[int],
        lap_times: List[float]
    ) -> List[str]:
        """Generate strategic recommendations."""
        recommendations = []
        
        # Analyze patterns
        avg_lap_time = np.mean(lap_times)
        
        # Tire strategy
        pit_stops = [i for i, d in enumerate(decisions) if d == 0]
        if len(pit_stops) < 1:
            recommendations.append("Consider at least one pit stop for fresh tires")
        elif len(pit_stops) > 3:
            recommendations.append("Reduce pit stops to minimize time loss")
        
        # Pace management
        if np.std(lap_times) > 2.0:
            recommendations.append("Improve consistency for better tire management")
        
        return recommendations


if __name__ == "__main__":
    logger.info("Explainable AI framework loaded successfully")
    
    # Example usage
    class DummyF1Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(18, 10)
        
        def forward(self, x):
            return {'action_logits': self.fc(x)}
    
    model = DummyF1Model()
    xai = F1ExplainableAI(model)
    
    # Test explanation
    state = torch.randn(1, 18)
    explanation = xai.explain_decision(state)
    
    logger.info("Generated explanation for F1 strategy decision")
    logger.info(f"Decision: {explanation['decision']}")
    logger.info(f"Synthesis: {explanation['synthesis'][:200]}...")
