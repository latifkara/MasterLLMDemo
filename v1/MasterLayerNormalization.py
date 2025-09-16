from torch import nn
import torch


class MasterLayerNormalization(nn.Module):
  def __init__(self, embedding_dim, epsilon=1e-5):
    super().__init__()
    self.epsilon = epsilon
    self.weight = nn.Parameter(torch.ones(embedding_dim))

  def forward(self, x):
    mean = x.mean(dim=-1, keepdim=True)
    variance = x.var(dim=-1, keepdim=True)
    return self.weight * (x - mean) / torch.sqrt(variance + self.epsilon)