"""
Graph Neural Networks for F1 Strategy Optimization.

This module implements:
- Graph representation of car interactions
- GCN (Graph Convolutional Networks) for spatial modeling
- GAT (Graph Attention Networks) for dynamic relationships
- GraphSAGE for inductive learning
- Aerodynamic interaction modeling
- Track position graph dynamics
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Any, Optional, Union
from dataclasses import dataclass
import logging
from enum import Enum

# Try to import torch_geometric, provide fallback if not available
try:
    from torch_geometric.nn import GCNConv, GATConv, SAGEConv, global_mean_pool, global_max_pool
    from torch_geometric.data import Data, Batch
    from torch_geometric.utils import softmax, add_self_loops, degree
    TORCH_GEOMETRIC_AVAILABLE = True
except ImportError:
    TORCH_GEOMETRIC_AVAILABLE = False
    logging.warning("torch_geometric not available. Some GNN features will be limited.")

logger = logging.getLogger(__name__)


class EdgeType(Enum):
    """Types of edges in F1 racing graph."""
    PROXIMITY = "proximity"  # Cars near each other
    SLIPSTREAM = "slipstream"  # Aerodynamic benefit
    BLOCKING = "blocking"  # Defensive positioning
    TEAMMATE = "teammate"  # Same team relationship
    RIVAL = "rival"  # Championship rivalry
    OVERTAKING = "overtaking"  # Overtaking opportunity


@dataclass
class CarNode:
    """Represents a car as a node in the graph."""
    car_id: int
    position: int
    lap: int
    speed: float
    tire_age: int
    tire_compound: int
    fuel_load: float
    gap_ahead: float
    gap_behind: float
    drs_available: bool
    team_id: int
    driver_skill: float
    car_performance: float


class F1GraphBuilder:
    """Builds graph representation of F1 race state."""
    
    def __init__(
        self,
        n_cars: int = 20,
        proximity_threshold: float = 3.0,  # seconds
        slipstream_threshold: float = 1.0,  # seconds
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.n_cars = n_cars
        self.proximity_threshold = proximity_threshold
        self.slipstream_threshold = slipstream_threshold
        self.device = device
    
    def build_race_graph(
        self,
        car_states: List[CarNode],
        include_self_loops: bool = True
    ) -> 'Data':
        """
        Build graph from current race state.
        
        Args:
            car_states: List of car node states
            include_self_loops: Whether to add self-connections
        
        Returns:
            PyTorch Geometric Data object
        """
        n_cars = len(car_states)
        
        # Node features
        node_features = []
        for car in car_states:
            features = torch.tensor([
                car.position / n_cars,
                car.lap / 70,  # Normalized by typical race length
                car.speed / 350,  # Normalized by max speed
                car.tire_age / 30,
                car.tire_compound / 2,
                car.fuel_load / 100,
                car.gap_ahead / 10,
                car.gap_behind / 10,
                float(car.drs_available),
                car.driver_skill,
                car.car_performance
            ], dtype=torch.float32)
            node_features.append(features)
        
        x = torch.stack(node_features).to(self.device)
        
        # Build edges based on different relationships
        edge_index = []
        edge_attr = []
        edge_types = []
        
        for i, car_i in enumerate(car_states):
            for j, car_j in enumerate(car_states):
                if i == j and not include_self_loops:
                    continue
                
                # Proximity edges
                if abs(car_i.position - car_j.position) <= 2:
                    edge_index.append([i, j])
                    
                    # Calculate edge features
                    gap = car_j.gap_ahead if car_j.position == car_i.position - 1 else float('inf')
                    relative_speed = (car_i.speed - car_j.speed) / 350
                    position_diff = (car_i.position - car_j.position) / n_cars
                    
                    edge_features = torch.tensor([
                        gap / 10,
                        relative_speed,
                        position_diff,
                        float(car_i.team_id == car_j.team_id),
                        float(gap < self.slipstream_threshold),
                        float(car_i.drs_available and car_j.position == car_i.position - 1)
                    ], dtype=torch.float32)
                    
                    edge_attr.append(edge_features)
                    
                    # Determine edge type
                    if gap < self.slipstream_threshold and car_j.position == car_i.position - 1:
                        edge_types.append(EdgeType.SLIPSTREAM.value)
                    elif car_i.team_id == car_j.team_id:
                        edge_types.append(EdgeType.TEAMMATE.value)
                    elif gap < 0.5 and car_j.position == car_i.position + 1:
                        edge_types.append(EdgeType.BLOCKING.value)
                    else:
                        edge_types.append(EdgeType.PROXIMITY.value)
        
        if edge_index:
            edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous().to(self.device)
            edge_attr = torch.stack(edge_attr).to(self.device) if edge_attr else None
        else:
            # Create empty edge tensors if no edges
            edge_index = torch.empty((2, 0), dtype=torch.long).to(self.device)
            edge_attr = None
        
        # Create Data object
        if TORCH_GEOMETRIC_AVAILABLE:
            data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
            data.edge_types = edge_types
        else:
            # Fallback data structure
            data = {
                'x': x,
                'edge_index': edge_index,
                'edge_attr': edge_attr,
                'edge_types': edge_types
            }
        
        return data


# Fallback implementations for when torch_geometric is not available
if not TORCH_GEOMETRIC_AVAILABLE:
    class GCNConv(nn.Module):
        """Basic GCN convolution layer (fallback implementation)."""
        
        def __init__(self, in_channels: int, out_channels: int):
            super().__init__()
            self.linear = nn.Linear(in_channels, out_channels)
            self.bias = nn.Parameter(torch.zeros(out_channels))
        
        def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
            # Simplified GCN without proper graph convolution
            out = self.linear(x)
            return F.relu(out + self.bias)
    
    class GATConv(nn.Module):
        """Basic GAT convolution layer (fallback implementation)."""
        
        def __init__(self, in_channels: int, out_channels: int, heads: int = 1):
            super().__init__()
            self.heads = heads
            self.linear = nn.Linear(in_channels, out_channels * heads)
        
        def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
            return F.relu(self.linear(x))
    
    class SAGEConv(nn.Module):
        """Basic GraphSAGE convolution layer (fallback implementation)."""
        
        def __init__(self, in_channels: int, out_channels: int):
            super().__init__()
            self.linear = nn.Linear(in_channels * 2, out_channels)
        
        def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
            # Simplified aggregation
            mean_x = x.mean(dim=0, keepdim=True).expand_as(x)
            combined = torch.cat([x, mean_x], dim=-1)
            return F.relu(self.linear(combined))


class F1GCN(nn.Module):
    """
    Graph Convolutional Network for F1 race modeling.
    Models spatial relationships between cars.
    """
    
    def __init__(
        self,
        node_features: int = 11,
        edge_features: int = 6,
        hidden_dim: int = 256,
        output_dim: int = 10,
        n_layers: int = 3,
        dropout: float = 0.1,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.device = device
        
        # Node embedding
        self.node_embed = nn.Linear(node_features, hidden_dim)
        
        # GCN layers
        self.conv_layers = nn.ModuleList()
        for i in range(n_layers):
            in_dim = hidden_dim if i > 0 else hidden_dim
            out_dim = hidden_dim
            self.conv_layers.append(GCNConv(in_dim, out_dim))
        
        # Edge feature processing
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Output heads
        self.strategy_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim)
        )
        
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        self.position_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 20)  # Predict position among 20 cars
        )
        
        self.dropout = nn.Dropout(dropout)
        self.to(device)
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through GCN.
        
        Args:
            x: Node features
            edge_index: Edge connectivity
            edge_attr: Edge features
            batch: Batch vector for multiple graphs
        
        Returns:
            Dictionary with predictions
        """
        # Embed nodes
        x = self.node_embed(x)
        x = F.relu(x)
        
        # Apply GCN layers
        for conv in self.conv_layers:
            x_res = x
            x = conv(x, edge_index)
            x = F.relu(x)
            x = self.dropout(x)
            x = x + x_res  # Residual connection
        
        # Generate outputs
        strategy_logits = self.strategy_head(x)
        values = self.value_head(x)
        position_logits = self.position_predictor(x)
        
        return {
            'strategy_logits': strategy_logits,
            'values': values,
            'position_logits': position_logits,
            'node_embeddings': x
        }


class F1GAT(nn.Module):
    """
    Graph Attention Network for F1 race modeling.
    Uses attention mechanisms to weight car interactions dynamically.
    """
    
    def __init__(
        self,
        node_features: int = 11,
        hidden_dim: int = 256,
        output_dim: int = 10,
        n_heads: int = 8,
        n_layers: int = 3,
        dropout: float = 0.1,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.device = device
        
        # Node embedding
        self.node_embed = nn.Linear(node_features, hidden_dim)
        
        # GAT layers
        self.gat_layers = nn.ModuleList()
        for i in range(n_layers):
            in_dim = hidden_dim if i > 0 else hidden_dim
            out_dim = hidden_dim // n_heads if i < n_layers - 1 else hidden_dim
            
            if TORCH_GEOMETRIC_AVAILABLE:
                self.gat_layers.append(
                    GATConv(in_dim, out_dim, heads=n_heads, dropout=dropout)
                )
            else:
                self.gat_layers.append(
                    GATConv(in_dim, out_dim * n_heads, heads=1)
                )
        
        # Output heads
        self.strategy_head = nn.Sequential(
            nn.Linear(hidden_dim * (n_heads if TORCH_GEOMETRIC_AVAILABLE else 1), hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )
        
        self.overtake_predictor = nn.Sequential(
            nn.Linear(hidden_dim * (n_heads if TORCH_GEOMETRIC_AVAILABLE else 1), hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 2)  # Binary: overtake or not
        )
        
        self.interaction_classifier = nn.Sequential(
            nn.Linear(hidden_dim * (n_heads if TORCH_GEOMETRIC_AVAILABLE else 1), hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 6)  # 6 interaction types
        )
        
        self.dropout = nn.Dropout(dropout)
        self.to(device)
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        return_attention: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through GAT.
        
        Args:
            x: Node features
            edge_index: Edge connectivity
            edge_attr: Edge features
            return_attention: Whether to return attention weights
        
        Returns:
            Dictionary with predictions
        """
        # Embed nodes
        x = self.node_embed(x)
        x = F.relu(x)
        
        attention_weights = []
        
        # Apply GAT layers
        for i, gat in enumerate(self.gat_layers):
            if TORCH_GEOMETRIC_AVAILABLE and return_attention:
                x, (edge_index_out, alpha) = gat(x, edge_index, return_attention_weights=True)
                attention_weights.append(alpha)
            else:
                x = gat(x, edge_index)
            
            if i < len(self.gat_layers) - 1:
                x = F.elu(x)
                x = self.dropout(x)
        
        # Flatten if using multi-head in last layer
        if TORCH_GEOMETRIC_AVAILABLE and x.dim() == 3:
            x = x.view(x.size(0), -1)
        
        # Generate outputs
        strategy_logits = self.strategy_head(x)
        overtake_logits = self.overtake_predictor(x)
        interaction_logits = self.interaction_classifier(x)
        
        outputs = {
            'strategy_logits': strategy_logits,
            'overtake_logits': overtake_logits,
            'interaction_logits': interaction_logits,
            'node_embeddings': x
        }
        
        if return_attention and attention_weights:
            outputs['attention_weights'] = attention_weights
        
        return outputs


class F1GraphSAGE(nn.Module):
    """
    GraphSAGE for F1 race modeling.
    Inductive learning for unseen race configurations.
    """
    
    def __init__(
        self,
        node_features: int = 11,
        hidden_dim: int = 256,
        output_dim: int = 10,
        n_layers: int = 3,
        aggregator: str = 'mean',
        dropout: float = 0.1,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.device = device
        self.aggregator = aggregator
        
        # Node embedding
        self.node_embed = nn.Linear(node_features, hidden_dim)
        
        # GraphSAGE layers
        self.sage_layers = nn.ModuleList()
        for i in range(n_layers):
            in_dim = hidden_dim
            out_dim = hidden_dim
            self.sage_layers.append(SAGEConv(in_dim, out_dim))
        
        # Aggregation functions
        if aggregator == 'lstm':
            self.lstm_agg = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        elif aggregator == 'attention':
            self.attention_agg = nn.MultiheadAttention(hidden_dim, num_heads=4, batch_first=True)
        
        # Output heads
        self.strategy_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )
        
        self.pace_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 11)  # 11 pace levels
        )
        
        self.dropout = nn.Dropout(dropout)
        self.to(device)
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through GraphSAGE.
        
        Args:
            x: Node features
            edge_index: Edge connectivity
            edge_attr: Edge features
        
        Returns:
            Dictionary with predictions
        """
        # Embed nodes
        x = self.node_embed(x)
        x = F.relu(x)
        
        # Apply GraphSAGE layers
        for sage in self.sage_layers:
            x_res = x
            x = sage(x, edge_index)
            x = F.relu(x)
            x = self.dropout(x)
            x = x + x_res  # Residual connection
        
        # Additional aggregation if specified
        if self.aggregator == 'lstm' and hasattr(self, 'lstm_agg'):
            x_unsqueezed = x.unsqueeze(0) if x.dim() == 2 else x
            x, _ = self.lstm_agg(x_unsqueezed)
            x = x.squeeze(0) if x_unsqueezed.dim() == 3 else x
        elif self.aggregator == 'attention' and hasattr(self, 'attention_agg'):
            x_unsqueezed = x.unsqueeze(0) if x.dim() == 2 else x
            x, _ = self.attention_agg(x_unsqueezed, x_unsqueezed, x_unsqueezed)
            x = x.squeeze(0) if x_unsqueezed.dim() == 3 else x
        
        # Generate outputs
        strategy_logits = self.strategy_head(x)
        pace_logits = self.pace_predictor(x)
        
        return {
            'strategy_logits': strategy_logits,
            'pace_logits': pace_logits,
            'node_embeddings': x
        }


class AerodynamicInteractionGNN(nn.Module):
    """
    Specialized GNN for modeling aerodynamic interactions between F1 cars.
    Focuses on slipstream, dirty air, and DRS effects.
    """
    
    def __init__(
        self,
        node_features: int = 11,
        hidden_dim: int = 256,
        physics_dim: int = 64,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.device = device
        
        # Physics-aware node embedding
        self.aero_embed = nn.Sequential(
            nn.Linear(node_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, physics_dim)
        )
        
        # Slipstream modeling
        self.slipstream_net = nn.Sequential(
            nn.Linear(physics_dim * 2 + 3, hidden_dim),  # 2 cars + distance features
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),  # Slipstream benefit factor
            nn.Sigmoid()
        )
        
        # Dirty air modeling
        self.dirty_air_net = nn.Sequential(
            nn.Linear(physics_dim * 2 + 3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),  # Dirty air penalty factor
            nn.Sigmoid()
        )
        
        # DRS effect modeling
        self.drs_net = nn.Sequential(
            nn.Linear(physics_dim + 2, hidden_dim // 2),  # Car features + DRS status
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),  # DRS benefit
            nn.Sigmoid()
        )
        
        # Message passing for aerodynamic effects
        self.message_mlp = nn.Sequential(
            nn.Linear(physics_dim * 2 + 3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, physics_dim)
        )
        
        # Update function
        self.update_mlp = nn.Sequential(
            nn.Linear(physics_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, physics_dim)
        )
        
        # Output predictions
        self.speed_predictor = nn.Linear(physics_dim, 1)
        self.overtake_opportunity = nn.Linear(physics_dim, 2)
        
        self.to(device)
    
    def compute_aerodynamic_effects(
        self,
        node_i: torch.Tensor,
        node_j: torch.Tensor,
        distance: torch.Tensor,
        relative_position: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Compute aerodynamic effects between two cars.
        
        Args:
            node_i: Features of car i
            node_j: Features of car j
            distance: Distance between cars
            relative_position: Relative track position
        
        Returns:
            Dictionary of aerodynamic effects
        """
        # Prepare input
        combined = torch.cat([node_i, node_j, distance.unsqueeze(-1), relative_position.unsqueeze(-1)], dim=-1)
        
        # Compute effects
        slipstream = self.slipstream_net(combined)
        dirty_air = self.dirty_air_net(combined)
        
        # DRS effect (only for following car)
        drs_input = torch.cat([node_i, distance.unsqueeze(-1), relative_position.unsqueeze(-1)], dim=-1)
        drs_effect = self.drs_net(drs_input)
        
        return {
            'slipstream': slipstream,
            'dirty_air': dirty_air,
            'drs_effect': drs_effect
        }
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through aerodynamic GNN.
        
        Args:
            x: Node features
            edge_index: Edge connectivity
            edge_attr: Edge attributes (distances, positions)
        
        Returns:
            Dictionary with aerodynamic predictions
        """
        # Embed nodes with physics awareness
        x = self.aero_embed(x)
        
        # Message passing for aerodynamic interactions
        messages = []
        for i in range(edge_index.size(1)):
            src, dst = edge_index[:, i]
            src_features = x[src]
            dst_features = x[dst]
            
            # Extract edge attributes
            if edge_attr is not None and edge_attr.size(0) > i:
                edge_features = edge_attr[i, :3]  # Distance and position features
            else:
                edge_features = torch.zeros(3).to(self.device)
            
            # Compute message
            message_input = torch.cat([src_features, dst_features, edge_features])
            message = self.message_mlp(message_input)
            messages.append(message)
        
        if messages:
            messages = torch.stack(messages)
            
            # Aggregate messages for each node
            aggregated = torch.zeros_like(x)
            for i, (src, dst) in enumerate(edge_index.t()):
                aggregated[dst] += messages[i]
            
            # Update node features
            x_updated = self.update_mlp(torch.cat([x, aggregated], dim=-1))
            x = x + x_updated  # Residual connection
        
        # Predict aerodynamic outcomes
        speed_delta = self.speed_predictor(x)
        overtake_logits = self.overtake_opportunity(x)
        
        return {
            'speed_delta': speed_delta,
            'overtake_logits': overtake_logits,
            'aero_embeddings': x
        }


class TemporalGraphNetwork(nn.Module):
    """
    Temporal Graph Network for modeling race evolution over time.
    Combines GNN with temporal dynamics.
    """
    
    def __init__(
        self,
        node_features: int = 11,
        edge_features: int = 6,
        hidden_dim: int = 256,
        temporal_dim: int = 128,
        n_layers: int = 3,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.device = device
        
        # Spatial GNN (any of the above)
        self.spatial_gnn = F1GAT(
            node_features=node_features,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
            device=device
        )
        
        # Temporal modeling with LSTM
        self.temporal_lstm = nn.LSTM(
            hidden_dim * (8 if TORCH_GEOMETRIC_AVAILABLE else 1),
            temporal_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True
        )
        
        # Temporal attention
        self.temporal_attention = nn.MultiheadAttention(
            temporal_dim * 2,
            num_heads=4,
            batch_first=True
        )
        
        # Output heads
        self.strategy_evolution = nn.Sequential(
            nn.Linear(temporal_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 10)
        )
        
        self.race_outcome_predictor = nn.Sequential(
            nn.Linear(temporal_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 20)  # Final position prediction
        )
        
        self.to(device)
    
    def forward(
        self,
        graph_sequence: List[Dict[str, torch.Tensor]]
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through temporal graph network.
        
        Args:
            graph_sequence: List of graph snapshots over time
        
        Returns:
            Dictionary with temporal predictions
        """
        # Process each graph snapshot
        spatial_embeddings = []
        for graph in graph_sequence:
            spatial_out = self.spatial_gnn(
                graph['x'],
                graph['edge_index'],
                graph.get('edge_attr')
            )
            spatial_embeddings.append(spatial_out['node_embeddings'])
        
        # Stack temporal sequence
        temporal_sequence = torch.stack(spatial_embeddings, dim=1)  # (n_nodes, seq_len, features)
        
        # Apply temporal LSTM
        lstm_out, (h_n, c_n) = self.temporal_lstm(temporal_sequence)
        
        # Apply temporal attention
        attn_out, _ = self.temporal_attention(lstm_out, lstm_out, lstm_out)
        
        # Generate predictions for each time step
        strategy_logits = self.strategy_evolution(attn_out)
        
        # Use final hidden state for race outcome
        final_state = attn_out[:, -1, :]
        race_outcome = self.race_outcome_predictor(final_state)
        
        return {
            'strategy_logits': strategy_logits,
            'race_outcome': race_outcome,
            'temporal_embeddings': attn_out
        }


if __name__ == "__main__":
    # Example usage
    logger.info("Graph Neural Networks module loaded successfully")
    
    # Create example car states
    car_states = []
    for i in range(20):
        car = CarNode(
            car_id=i,
            position=i+1,
            lap=30,
            speed=280 + np.random.randn() * 20,
            tire_age=np.random.randint(0, 20),
            tire_compound=np.random.randint(0, 3),
            fuel_load=50 + np.random.randn() * 10,
            gap_ahead=np.random.uniform(0.5, 3.0),
            gap_behind=np.random.uniform(0.5, 3.0),
            drs_available=np.random.random() > 0.5,
            team_id=i // 2,
            driver_skill=np.random.uniform(0.9, 1.1),
            car_performance=np.random.uniform(0.95, 1.05)
        )
        car_states.append(car)
    
    # Build graph
    graph_builder = F1GraphBuilder()
    graph_data = graph_builder.build_race_graph(car_states)
    
    # Create GNN model
    if TORCH_GEOMETRIC_AVAILABLE:
        model = F1GAT(node_features=11, hidden_dim=256)
        logger.info(f"F1GAT model created with {sum(p.numel() for p in model.parameters())} parameters")
    else:
        logger.info("torch_geometric not available, using fallback implementations")
