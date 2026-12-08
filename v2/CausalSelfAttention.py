import torch
from torch import nn

class CausalSelfAttention(nn.Module):
  def __init__(self, embedding_dim, output_dim, context_length, dropout_rate=0):
    super().__init__()
    self.q_linear = torch.nn.Linear(embedding_dim, output_dim, bias=False)
    self.k_linear = torch.nn.Linear(embedding_dim, output_dim, bias=False)
    self.v_linear = torch.nn.Linear(embedding_dim, output_dim, bias=False)

    self.dropout = torch.nn.Dropout(dropout_rate)
    self.register_buffer("mask", torch.tril(torch.ones(context_length, context_length)))
    self.context_length = context_length

  def forward(self, x):
    number_of_tokens = x.shape[0]
    x = x[:self.context_length]

    q = self.q_linear(x)
    k = self.k_linear(x)
    v = self.v_linear(x)

    attention_scores = q @ k.T
    attention_scores = attention_scores.masked_fill(
        self.mask[:number_of_tokens, :number_of_tokens] == 0, -torch.inf
        )
    attention_scores = torch.softmax(attention_scores / k.shape[-1] ** 0.5, dim=1)
    attention_scores = self.dropout(attention_scores)

    return attention_scores @ v
