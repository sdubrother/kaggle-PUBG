#!/usr/bin/env python
# coding=utf-8
"""
Self-Attention Implementation in PyTorch

This module implements:
1. Scaled Dot-Product Attention
2. Multi-Head Self-Attention
3. Self-Attention Block with residual connection and layer normalization
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class ScaledDotProductAttention(nn.Module):
    """
    Scaled Dot-Product Attention mechanism.
    
    Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V
    """
    
    def __init__(self, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, query, key, value, mask=None):
        """
        Args:
            query: (batch_size, num_heads, seq_len, d_k)
            key: (batch_size, num_heads, seq_len, d_k)
            value: (batch_size, num_heads, seq_len, d_v)
            mask: (batch_size, 1, 1, seq_len) or (batch_size, 1, seq_len, seq_len)
        
        Returns:
            output: (batch_size, num_heads, seq_len, d_v)
            attention_weights: (batch_size, num_heads, seq_len, seq_len)
        """
        d_k = query.size(-1)
        
        # Q @ K^T / sqrt(d_k)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
        
        # Apply mask (for padding or causal attention)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        # Softmax to get attention weights
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Weighted sum of values
        output = torch.matmul(attention_weights, value)
        
        return output, attention_weights


class MultiHeadSelfAttention(nn.Module):
    """
    Multi-Head Self-Attention mechanism.
    
    MultiHead(Q, K, V) = Concat(head_1, ..., head_h) @ W_O
    where head_i = Attention(Q @ W_Q_i, K @ W_K_i, V @ W_V_i)
    """
    
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0):
        """
        Args:
            d_model: Model dimension (embedding size)
            num_heads: Number of attention heads
            dropout: Dropout probability
        """
        super().__init__()
        
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # Dimension per head
        
        # Linear projections for Q, K, V
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        
        # Output projection
        self.W_o = nn.Linear(d_model, d_model)
        
        self.attention = ScaledDotProductAttention(dropout)
        
    def forward(self, x, mask=None):
        """
        Args:
            x: Input tensor (batch_size, seq_len, d_model)
            mask: Optional mask tensor
        
        Returns:
            output: (batch_size, seq_len, d_model)
            attention_weights: (batch_size, num_heads, seq_len, seq_len)
        """
        batch_size, seq_len, _ = x.size()
        
        # Linear projections and reshape to (batch_size, num_heads, seq_len, d_k)
        Q = self.W_q(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        
        # Apply attention
        attn_output, attention_weights = self.attention(Q, K, V, mask)
        
        # Reshape back to (batch_size, seq_len, d_model)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        
        # Final linear projection
        output = self.W_o(attn_output)
        
        return output, attention_weights


class SelfAttentionBlock(nn.Module):
    """
    Complete Self-Attention Block with:
    - Multi-Head Self-Attention
    - Residual Connection
    - Layer Normalization
    - Feed-Forward Network (optional)
    """
    
    def __init__(
        self, 
        d_model: int, 
        num_heads: int, 
        d_ff: int = None,
        dropout: float = 0.1,
        pre_norm: bool = False
    ):
        """
        Args:
            d_model: Model dimension
            num_heads: Number of attention heads
            d_ff: Feed-forward hidden dimension (default: 4 * d_model)
            dropout: Dropout probability
            pre_norm: Use pre-normalization (like GPT-2) instead of post-normalization
        """
        super().__init__()
        
        self.pre_norm = pre_norm
        d_ff = d_ff or 4 * d_model
        
        self.attention = MultiHeadSelfAttention(d_model, num_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        
        # Feed-Forward Network
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(d_model)
        
    def forward(self, x, mask=None):
        """
        Args:
            x: Input tensor (batch_size, seq_len, d_model)
            mask: Optional attention mask
        
        Returns:
            output: (batch_size, seq_len, d_model)
            attention_weights: (batch_size, num_heads, seq_len, seq_len)
        """
        if self.pre_norm:
            # Pre-norm: Norm -> Attention -> Add
            normed = self.norm1(x)
            attn_out, attn_weights = self.attention(normed, mask)
            x = x + self.dropout1(attn_out)
            
            # Pre-norm: Norm -> FFN -> Add
            x = x + self.ffn(self.norm2(x))
        else:
            # Post-norm: Attention -> Add -> Norm
            attn_out, attn_weights = self.attention(x, mask)
            x = self.norm1(x + self.dropout1(attn_out))
            
            # Post-norm: FFN -> Add -> Norm
            x = self.norm2(x + self.ffn(x))
        
        return x, attn_weights


class SimpleSelfAttention(nn.Module):
    """
    A simplified single-head self-attention for educational purposes.
    """
    
    def __init__(self, embed_dim: int):
        super().__init__()
        self.embed_dim = embed_dim
        
        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)
        
    def forward(self, x):
        """
        Args:
            x: (batch_size, seq_len, embed_dim)
        Returns:
            output: (batch_size, seq_len, embed_dim)
        """
        Q = self.query(x)  # (B, L, D)
        K = self.key(x)    # (B, L, D)
        V = self.value(x)  # (B, L, D)
        
        # Compute attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.embed_dim)
        
        # Apply softmax
        attn_weights = F.softmax(scores, dim=-1)
        
        # Weighted sum
        output = torch.matmul(attn_weights, V)
        
        return output


def create_causal_mask(seq_len: int, device=None):
    """Create a causal (autoregressive) attention mask."""
    mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
    return (mask == 0).unsqueeze(0).unsqueeze(0)


def create_padding_mask(seq_lengths, max_len: int, device=None):
    """Create a padding mask from sequence lengths."""
    batch_size = len(seq_lengths)
    mask = torch.arange(max_len, device=device).expand(batch_size, max_len)
    mask = mask < torch.tensor(seq_lengths, device=device).unsqueeze(1)
    return mask.unsqueeze(1).unsqueeze(2)


# Example usage and testing
if __name__ == "__main__":
    # Set random seed for reproducibility
    torch.manual_seed(42)
    
    # Parameters
    batch_size = 2
    seq_len = 10
    d_model = 64
    num_heads = 8
    
    # Create random input
    x = torch.randn(batch_size, seq_len, d_model)
    
    print("=" * 50)
    print("Self-Attention Demo")
    print("=" * 50)
    print(f"Input shape: {x.shape}")
    print(f"d_model: {d_model}, num_heads: {num_heads}")
    print()
    
    # Test SimpleSelfAttention
    print("1. Simple Self-Attention (Single Head)")
    simple_attn = SimpleSelfAttention(d_model)
    output = simple_attn(x)
    print(f"   Output shape: {output.shape}")
    print()
    
    # Test MultiHeadSelfAttention
    print("2. Multi-Head Self-Attention")
    mh_attn = MultiHeadSelfAttention(d_model, num_heads)
    output, attn_weights = mh_attn(x)
    print(f"   Output shape: {output.shape}")
    print(f"   Attention weights shape: {attn_weights.shape}")
    print()
    
    # Test SelfAttentionBlock
    print("3. Self-Attention Block (with FFN)")
    attn_block = SelfAttentionBlock(d_model, num_heads)
    output, attn_weights = attn_block(x)
    print(f"   Output shape: {output.shape}")
    print(f"   Attention weights shape: {attn_weights.shape}")
    print()
    
    # Test with causal mask
    print("4. Multi-Head Self-Attention with Causal Mask")
    causal_mask = create_causal_mask(seq_len)
    output, attn_weights = mh_attn(x, mask=causal_mask)
    print(f"   Causal mask shape: {causal_mask.shape}")
    print(f"   Output shape: {output.shape}")
    print()
    
    # Print parameter counts
    print("5. Parameter Counts")
    print(f"   SimpleSelfAttention: {sum(p.numel() for p in simple_attn.parameters()):,}")
    print(f"   MultiHeadSelfAttention: {sum(p.numel() for p in mh_attn.parameters()):,}")
    print(f"   SelfAttentionBlock: {sum(p.numel() for p in attn_block.parameters()):,}")
