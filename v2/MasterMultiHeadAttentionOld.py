from torch import nn
from v2.CausalSelfAttention import CausalSelfAttention
import torch


class MasterMultiHeadAttentionOld(nn.Module):
  def __init__(self, embedding_dim, output_dim, context_length, num_heads, dropout_rate=0):
    super().__init__()
    self.heads = nn.ModuleList([
        CausalSelfAttention(embedding_dim=embedding_dim, output_dim=output_dim, context_length=context_length, dropout_rate=dropout_rate)
        for _ in range(num_heads)
    ])
    self.projection = nn.Linear(embedding_dim * num_heads, output_dim)

  def forward(self, x):
    # concatenate heads on the feature (last) dim, so it works with or without a batch dim
    return self.projection(torch.cat([head(x) for head in self.heads], dim=-1))
