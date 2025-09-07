"""
Transformer-based Models for F1 Strategy Optimization.

This module implements:
- Attention mechanisms for race history
- GPT-style autoregressive strategy prediction
- BERT-style bidirectional context understanding
- Cross-attention between weather, track, and car state
- Vision Transformer for telemetry analysis
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Any, Optional, Union
import math
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for transformer models."""
    
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input tensor."""
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention mechanism."""
    
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
        temperature: float = 1.0
    ):
        super().__init__()
        assert d_model % n_heads == 0
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.temperature = temperature
        
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_attention: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass of multi-head attention.
        
        Args:
            x: Input tensor (seq_len, batch, d_model)
            mask: Attention mask
            return_attention: Whether to return attention weights
        """
        seq_len, batch_size, _ = x.size()
        residual = x
        
        # Linear transformations and split into heads
        Q = self.W_q(x).view(seq_len, batch_size, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(seq_len, batch_size, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(seq_len, batch_size, self.n_heads, self.d_k).transpose(1, 2)
        
        # Attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (math.sqrt(self.d_k) * self.temperature)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        context = torch.matmul(attention_weights, V)
        
        # Concatenate heads
        context = context.transpose(1, 2).contiguous().view(
            seq_len, batch_size, self.d_model
        )
        
        # Output projection
        output = self.W_o(context)
        output = self.dropout(output)
        
        # Add & Norm
        output = self.layer_norm(output + residual)
        
        if return_attention:
            return output, attention_weights
        return output


class CrossAttention(nn.Module):
    """Cross-attention between different modalities."""
    
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1
    ):
        super().__init__()
        assert d_model % n_heads == 0
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)
    
    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Cross-attention between query and key-value pairs.
        
        Args:
            query: Query tensor (seq_len_q, batch, d_model)
            key_value: Key-value tensor (seq_len_kv, batch, d_model)
            mask: Attention mask
        """
        seq_len_q, batch_size, _ = query.size()
        seq_len_kv = key_value.size(0)
        
        residual = query
        
        # Linear transformations
        Q = self.W_q(query).view(seq_len_q, batch_size, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(key_value).view(seq_len_kv, batch_size, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(key_value).view(seq_len_kv, batch_size, self.n_heads, self.d_k).transpose(1, 2)
        
        # Attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention
        context = torch.matmul(attention_weights, V)
        context = context.transpose(1, 2).contiguous().view(
            seq_len_q, batch_size, self.d_model
        )
        
        # Output projection
        output = self.W_o(context)
        output = self.dropout(output)
        
        # Add & Norm
        output = self.layer_norm(output + residual)
        
        return output


class F1RaceTransformer(nn.Module):
    """
    Transformer model for F1 race strategy prediction.
    Processes sequential race data with attention mechanisms.
    """
    
    def __init__(
        self,
        state_dim: int = 18,
        action_dim: int = 10,
        d_model: int = 768,
        n_heads: int = 12,
        n_layers: int = 6,
        d_ff: int = 3072,
        max_seq_len: int = 100,
        dropout: float = 0.1,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.d_model = d_model
        self.device = device
        
        # Input embeddings
        self.state_embedding = nn.Linear(state_dim, d_model)
        self.action_embedding = nn.Linear(action_dim, d_model)
        self.lap_embedding = nn.Embedding(max_seq_len, d_model)
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(d_model, max_seq_len, dropout)
        
        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation='gelu',
            batch_first=False
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers,
            norm=nn.LayerNorm(d_model)
        )
        
        # Output heads
        self.strategy_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, action_dim)
        )
        
        self.value_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1)
        )
        
        self.pit_prediction_head = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.ReLU(),
            nn.Linear(d_model // 4, 2)  # Binary: pit or not
        )
        
        self.to(device)
    
    def forward(
        self,
        states: torch.Tensor,
        laps: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through race transformer.
        
        Args:
            states: Race states (seq_len, batch, state_dim)
            laps: Lap numbers (seq_len, batch)
            mask: Attention mask
        
        Returns:
            Dictionary with predictions
        """
        seq_len, batch_size = states.shape[:2]
        
        # Embed states
        state_embeds = self.state_embedding(states)
        
        # Add lap embeddings if provided
        if laps is not None:
            lap_embeds = self.lap_embedding(laps)
            state_embeds = state_embeds + lap_embeds
        
        # Add positional encoding
        x = self.pos_encoding(state_embeds)
        
        # Transform
        transformer_out = self.transformer_encoder(x, src_key_padding_mask=mask)
        
        # Generate outputs
        strategy_logits = self.strategy_head(transformer_out)
        values = self.value_head(transformer_out)
        pit_logits = self.pit_prediction_head(transformer_out)
        
        return {
            'strategy_logits': strategy_logits,
            'values': values,
            'pit_logits': pit_logits,
            'hidden_states': transformer_out
        }


class F1GPT(nn.Module):
    """
    GPT-style autoregressive model for F1 strategy generation.
    Generates strategies autoregressively based on race history.
    """
    
    def __init__(
        self,
        vocab_size: int = 100,  # Discretized action space
        context_length: int = 70,  # Max race laps
        d_model: int = 768,
        n_heads: int = 12,
        n_layers: int = 12,
        dropout: float = 0.1,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.d_model = d_model
        self.device = device
        
        # Token embeddings
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(context_length, d_model)
        
        # GPT blocks
        self.blocks = nn.ModuleList([
            GPTBlock(d_model, n_heads, dropout)
            for _ in range(n_layers)
        ])
        
        # Layer norm
        self.ln_f = nn.LayerNorm(d_model)
        
        # Output head
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        
        # Initialize weights
        self.apply(self._init_weights)
        
        self.to(device)
    
    def _init_weights(self, module):
        """Initialize weights."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass through GPT.
        
        Args:
            idx: Token indices (batch, seq_len)
            targets: Target tokens for training
        
        Returns:
            Logits and optional loss
        """
        batch_size, seq_len = idx.size()
        assert seq_len <= self.context_length, f"Sequence length {seq_len} exceeds context length {self.context_length}"
        
        # Token and position embeddings
        pos = torch.arange(0, seq_len, dtype=torch.long, device=self.device).unsqueeze(0)
        tok_emb = self.token_embedding(idx)
        pos_emb = self.position_embedding(pos)
        x = tok_emb + pos_emb
        
        # Forward through transformer blocks
        for block in self.blocks:
            x = block(x)
        
        # Final layer norm
        x = self.ln_f(x)
        
        # Language model head
        logits = self.lm_head(x)
        
        # Calculate loss if targets provided
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1
            )
        
        return logits, loss
    
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None
    ) -> torch.Tensor:
        """
        Generate tokens autoregressively.
        
        Args:
            idx: Initial context tokens
            max_new_tokens: Number of tokens to generate
            temperature: Sampling temperature
            top_k: Top-k sampling
        
        Returns:
            Generated token sequence
        """
        for _ in range(max_new_tokens):
            # Get predictions for last position
            idx_cond = idx if idx.size(1) <= self.context_length else idx[:, -self.context_length:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            
            # Apply top-k sampling if specified
            if top_k is not None:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = -float('Inf')
            
            # Sample from distribution
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            
            # Append to sequence
            idx = torch.cat((idx, idx_next), dim=1)
        
        return idx


class GPTBlock(nn.Module):
    """Single GPT transformer block."""
    
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            d_model,
            n_heads,
            dropout=dropout,
            batch_first=True
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through GPT block."""
        # Self-attention with causal mask
        seq_len = x.size(1)
        mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool().to(x.device)
        
        x_norm = self.ln1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm, attn_mask=mask)
        x = x + attn_out
        
        # MLP
        x = x + self.mlp(self.ln2(x))
        
        return x


class F1BERT(nn.Module):
    """
    BERT-style bidirectional model for F1 race understanding.
    Learns bidirectional representations of race sequences.
    """
    
    def __init__(
        self,
        state_dim: int = 18,
        action_dim: int = 10,
        d_model: int = 768,
        n_heads: int = 12,
        n_layers: int = 12,
        max_seq_len: int = 100,
        dropout: float = 0.1,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.state_dim = state_dim
        self.d_model = d_model
        self.device = device
        
        # Embeddings
        self.state_embedding = nn.Linear(state_dim, d_model)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        self.segment_embedding = nn.Embedding(3, d_model)  # Pre-race, race, post-race
        
        # BERT encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers
        )
        
        # Prediction heads
        self.mlm_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, state_dim)
        )
        
        self.strategy_classifier = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Tanh(),
            nn.Linear(d_model, 6)  # 6 strategy types
        )
        
        self.to(device)
    
    def forward(
        self,
        states: torch.Tensor,
        segments: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        masked_positions: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through F1-BERT.
        
        Args:
            states: Input states (batch, seq_len, state_dim)
            segments: Segment IDs (batch, seq_len)
            mask: Attention mask
            masked_positions: Positions for MLM task
        
        Returns:
            Dictionary with predictions
        """
        batch_size, seq_len = states.shape[:2]
        
        # Embed inputs
        x = self.state_embedding(states)
        
        # Add position embeddings
        positions = torch.arange(seq_len, device=self.device).unsqueeze(0).expand(batch_size, -1)
        x = x + self.position_embedding(positions)
        
        # Add segment embeddings if provided
        if segments is not None:
            x = x + self.segment_embedding(segments)
        
        # Encode
        encoded = self.encoder(x, src_key_padding_mask=mask)
        
        outputs = {'encoded': encoded}
        
        # MLM predictions if masked positions provided
        if masked_positions is not None:
            masked_encoded = encoded[masked_positions]
            mlm_predictions = self.mlm_head(masked_encoded)
            outputs['mlm_predictions'] = mlm_predictions
        
        # Strategy classification using [CLS] token
        cls_output = encoded[:, 0, :]
        strategy_logits = self.strategy_classifier(cls_output)
        outputs['strategy_logits'] = strategy_logits
        
        return outputs


class MultiModalF1Transformer(nn.Module):
    """
    Multi-modal transformer for F1 strategy.
    Combines telemetry, weather, and track information.
    """
    
    def __init__(
        self,
        telemetry_dim: int = 18,
        weather_dim: int = 8,
        track_dim: int = 12,
        action_dim: int = 10,
        d_model: int = 768,
        n_heads: int = 12,
        n_layers: int = 6,
        dropout: float = 0.1,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.d_model = d_model
        self.device = device
        
        # Modal-specific encoders
        self.telemetry_encoder = nn.Sequential(
            nn.Linear(telemetry_dim, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        self.weather_encoder = nn.Sequential(
            nn.Linear(weather_dim, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        self.track_encoder = nn.Sequential(
            nn.Linear(track_dim, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Cross-modal attention layers
        self.cross_attention_layers = nn.ModuleList([
            CrossModalAttentionBlock(d_model, n_heads, dropout)
            for _ in range(n_layers)
        ])
        
        # Global transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.global_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers // 2
        )
        
        # Output heads
        self.strategy_head = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, action_dim)
        )
        
        self.fusion_gate = nn.Sequential(
            nn.Linear(d_model * 3, d_model * 3),
            nn.Sigmoid()
        )
        
        self.to(device)
    
    def forward(
        self,
        telemetry: torch.Tensor,
        weather: torch.Tensor,
        track: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through multi-modal transformer.
        
        Args:
            telemetry: Telemetry data (batch, seq_len, telemetry_dim)
            weather: Weather data (batch, seq_len, weather_dim)
            track: Track data (batch, seq_len, track_dim)
        
        Returns:
            Dictionary with predictions and attention weights
        """
        batch_size = telemetry.size(0)
        
        # Encode each modality
        telemetry_encoded = self.telemetry_encoder(telemetry)
        weather_encoded = self.weather_encoder(weather)
        track_encoded = self.track_encoder(track)
        
        # Cross-modal attention
        for cross_attn in self.cross_attention_layers:
            telemetry_encoded, weather_encoded, track_encoded = cross_attn(
                telemetry_encoded, weather_encoded, track_encoded
            )
        
        # Concatenate modalities
        combined = torch.cat([telemetry_encoded, weather_encoded, track_encoded], dim=-1)
        
        # Gated fusion
        gate = self.fusion_gate(combined)
        fused = combined * gate
        
        # Global encoding
        if fused.dim() == 3:
            # Reshape for transformer: (batch * 3, seq_len, d_model)
            seq_len = fused.size(1)
            fused_reshaped = fused.view(batch_size, seq_len, 3, self.d_model)
            fused_reshaped = fused_reshaped.permute(0, 2, 1, 3).contiguous()
            fused_reshaped = fused_reshaped.view(batch_size * 3, seq_len, self.d_model)
            
            global_encoded = self.global_encoder(fused_reshaped)
            global_encoded = global_encoded.view(batch_size, 3, seq_len, self.d_model)
            global_encoded = global_encoded.permute(0, 2, 1, 3).contiguous()
            global_encoded = global_encoded.view(batch_size, seq_len, 3 * self.d_model)
        else:
            global_encoded = fused
        
        # Generate strategy
        strategy_logits = self.strategy_head(global_encoded)
        
        return {
            'strategy_logits': strategy_logits,
            'telemetry_features': telemetry_encoded,
            'weather_features': weather_encoded,
            'track_features': track_encoded,
            'fused_features': global_encoded
        }


class CrossModalAttentionBlock(nn.Module):
    """Cross-modal attention block for multi-modal fusion."""
    
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        
        # Cross-attention layers
        self.telemetry_weather_attn = CrossAttention(d_model, n_heads, dropout)
        self.telemetry_track_attn = CrossAttention(d_model, n_heads, dropout)
        self.weather_telemetry_attn = CrossAttention(d_model, n_heads, dropout)
        self.weather_track_attn = CrossAttention(d_model, n_heads, dropout)
        self.track_telemetry_attn = CrossAttention(d_model, n_heads, dropout)
        self.track_weather_attn = CrossAttention(d_model, n_heads, dropout)
        
        # Self-attention layers
        self.telemetry_self_attn = MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.weather_self_attn = MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.track_self_attn = MultiHeadSelfAttention(d_model, n_heads, dropout)
    
    def forward(
        self,
        telemetry: torch.Tensor,
        weather: torch.Tensor,
        track: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply cross-modal attention."""
        # Reshape for attention layers (seq_len, batch, d_model)
        if telemetry.dim() == 3 and telemetry.size(0) != telemetry.size(1):
            telemetry = telemetry.transpose(0, 1)
            weather = weather.transpose(0, 1)
            track = track.transpose(0, 1)
            needs_transpose = True
        else:
            needs_transpose = False
        
        # Self-attention
        telemetry = self.telemetry_self_attn(telemetry)
        weather = self.weather_self_attn(weather)
        track = self.track_self_attn(track)
        
        # Cross-attention
        telemetry_updated = telemetry + self.telemetry_weather_attn(telemetry, weather)
        telemetry_updated = telemetry_updated + self.telemetry_track_attn(telemetry_updated, track)
        
        weather_updated = weather + self.weather_telemetry_attn(weather, telemetry)
        weather_updated = weather_updated + self.weather_track_attn(weather_updated, track)
        
        track_updated = track + self.track_telemetry_attn(track, telemetry)
        track_updated = track_updated + self.track_weather_attn(track_updated, weather)
        
        # Transpose back if needed
        if needs_transpose:
            telemetry_updated = telemetry_updated.transpose(0, 1)
            weather_updated = weather_updated.transpose(0, 1)
            track_updated = track_updated.transpose(0, 1)
        
        return telemetry_updated, weather_updated, track_updated


class VisionTransformerF1(nn.Module):
    """
    Vision Transformer adapted for F1 telemetry visualization.
    Processes telemetry data as 'image patches' for pattern recognition.
    """
    
    def __init__(
        self,
        telemetry_channels: int = 18,
        patch_size: int = 5,  # Group 5 laps as a patch
        sequence_length: int = 70,  # Total laps
        d_model: int = 768,
        n_heads: int = 12,
        n_layers: int = 12,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.patch_size = patch_size
        self.n_patches = sequence_length // patch_size
        self.d_model = d_model
        self.device = device
        
        # Patch embedding
        self.patch_embed = nn.Linear(telemetry_channels * patch_size, d_model)
        
        # Class token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        
        # Position embeddings
        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_patches + 1, d_model))
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            ViTBlock(d_model, n_heads, mlp_ratio, dropout)
            for _ in range(n_layers)
        ])
        
        # Layer norm
        self.norm = nn.LayerNorm(d_model)
        
        # Classification head
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 10)  # 10 strategy classes
        )
        
        # Initialize weights
        torch.nn.init.trunc_normal_(self.pos_embed, std=0.02)
        torch.nn.init.trunc_normal_(self.cls_token, std=0.02)
        
        self.to(device)
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass through ViT.
        
        Args:
            x: Telemetry data (batch, sequence_length, telemetry_channels)
        
        Returns:
            Dictionary with predictions and features
        """
        batch_size, seq_len, channels = x.shape
        
        # Create patches
        x = x.view(batch_size, self.n_patches, self.patch_size * channels)
        x = self.patch_embed(x)
        
        # Add class token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        
        # Add position embeddings
        x = x + self.pos_embed
        
        # Apply transformer blocks
        for block in self.blocks:
            x = block(x)
        
        # Normalize
        x = self.norm(x)
        
        # Get class token output
        cls_output = x[:, 0]
        
        # Classification
        logits = self.head(cls_output)
        
        return {
            'logits': logits,
            'cls_token': cls_output,
            'patch_embeddings': x[:, 1:],
            'all_embeddings': x
        }


class ViTBlock(nn.Module):
    """Vision Transformer block."""
    
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            d_model,
            n_heads,
            dropout=dropout,
            batch_first=True
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, int(d_model * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(d_model * mlp_ratio), d_model),
            nn.Dropout(dropout)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through ViT block."""
        # Self-attention
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + attn_out
        
        # MLP
        x = x + self.mlp(self.norm2(x))
        
        return x


if __name__ == "__main__":
    # Example usage
    logger.info("Transformer models module loaded successfully")
    
    # Create F1 Race Transformer
    model = F1RaceTransformer(
        state_dim=18,
        action_dim=10,
        d_model=768,
        n_heads=12,
        n_layers=6
    )
    
    logger.info(f"F1RaceTransformer created with {sum(p.numel() for p in model.parameters())} parameters")
    
    # Test forward pass
    states = torch.randn(10, 2, 18)  # (seq_len, batch, state_dim)
    outputs = model(states)
    
    logger.info(f"Output shapes: strategy={outputs['strategy_logits'].shape}, values={outputs['values'].shape}")
