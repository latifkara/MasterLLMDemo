from torch import nn
from v2.MasterMultiHeadAttentionOld import MasterMultiHeadAttentionOld
from v2.MasterLayerNormalization import MasterLayerNormalization
from v2.MasterMLP import MasterMLP


class MasterDecoderBlock(nn.Module):
  """Pre-norm decoder block (as in GPT-2 / LLaMA).

  v1 normalised the residual itself and reused norm_1/norm_2 for both
  sub-layers; here each sub-layer has its own norm and the residual path
  stays untouched:  x = x + attn(norm_1(x));  x = x + mlp(norm_2(x)).
  """

  def __init__(self, embedding_dim, num_heads, context_length, dropout_rate=0.1):
    super().__init__()
    self.norm_1 = MasterLayerNormalization(embedding_dim=embedding_dim)
    self.self_attention = MasterMultiHeadAttentionOld(
        embedding_dim=embedding_dim, output_dim=embedding_dim, context_length=context_length,
        num_heads=num_heads, dropout_rate=dropout_rate
        )
    self.norm_2 = MasterLayerNormalization(embedding_dim=embedding_dim)
    self.mlp = MasterMLP(embedding_dim=embedding_dim, hidden_dim=embedding_dim)
    self.dropout = nn.Dropout(dropout_rate)

  def forward(self, x):
    x = x + self.dropout(self.self_attention(self.norm_1(x)))
    x = x + self.dropout(self.mlp(self.norm_2(x)))
    return x
