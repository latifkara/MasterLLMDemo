from torch import nn
from v2.GELU import GELU

class MasterMLP(nn.Module):
  def __init__(self, embedding_dim, hidden_dim):
    super().__init__()
    self.gate_proj = nn.Linear(embedding_dim, hidden_dim)
    self.gelu = GELU()
    self.up_proj = nn.Linear(hidden_dim, embedding_dim)
    self.down_proj = nn.Linear(embedding_dim, embedding_dim)

  def forward(self, x):
    gate = self.gate_proj(x)
    gate = self.gelu(gate)
    up = self.up_proj(gate)
    fuse = gate * up
    return self.down_proj(fuse)