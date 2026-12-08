from torch import nn
from v2.MasterMultiHeadAttentionOld import MasterMultiHeadAttentionOld
from v2.MasterLayerNormalization import MasterLayerNormalization
from v2.MasterMLP import MasterMLP


class MasterDecoderBlock(nn.Module):
  def __init__(self, embedding_dim, num_heads, context_length):
    super().__init__()
    self.self_attention = MasterMultiHeadAttentionOld(
        embedding_dim=embedding_dim, output_dim=embedding_dim, context_length=context_length, num_heads=num_heads, dropout_rate=0.5
        )
    self.norm_1 = MasterLayerNormalization(embedding_dim=embedding_dim)
    self.mlp = MasterMLP(embedding_dim=embedding_dim, hidden_dim=embedding_dim)
    self.norm_2 = MasterLayerNormalization(embedding_dim=embedding_dim)

  def forward(self, x):

    residual = self.norm_1(x)
    x = self.self_attention(x)
    x = self.norm_2(x)
    x = x + residual

    residual = self.norm_1(x)
    x = self.mlp(x)
    x = self.norm_2(x)
    x = x + residual

    return x