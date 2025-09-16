import torch
from torch import nn
from v1.MasterDecoderBlock import MasterDecoderBlock

def get_rotary_position_encoding(input: torch.tensor, base=10000, device="cuda"):
    # Input'u da doğru device'a al
    input = input.to(device)

    context_length, embedding_dim = input.shape
    half_dimension = embedding_dim // 2

    freq_indices = torch.arange(0, half_dimension, device=device, dtype=torch.float32)
    freq = 1.0 / (base ** (freq_indices / half_dimension))

    position_indices = torch.arange(0, context_length, device=device, dtype=torch.float32).unsqueeze(1)

    angles = position_indices * freq

    sin_angles = torch.sin(angles)
    cos_angles = torch.cos(angles)

    input_even = input[:, :half_dimension]
    input_odd = input[:, half_dimension:]

    input_even_rotated = input_even * cos_angles - input_odd * sin_angles
    input_odd_rotated = input_even * sin_angles + input_odd * cos_angles

    input_rotated = torch.empty_like(input)
    input_rotated[:, :half_dimension] = input_even_rotated
    input_rotated[:, half_dimension:] = input_odd_rotated

    return input_rotated


class MasterModel(nn.Module):
  def __init__(self, vocab_size, embedding_dim, num_heads, context_length, num_layers, device):
    super().__init__()
    self.device = device
    self.embeddings = torch.nn.Embedding(vocab_size, embedding_dim)
    self.get_pos = get_rotary_position_encoding
    self.layers = nn.Sequential(
        *[MasterDecoderBlock(embedding_dim=embedding_dim, num_heads=num_heads, context_length=context_length) for _ in range(num_layers)]
        )

    self.lm_head = nn.Linear(embedding_dim, vocab_size)
    # self.softmax = nn.Softmax(dim=-1)

  def forward(self, x):
    x = x.to(self.device)
    x = self.embeddings(x)
    # x = x + self.position_embedding(torch.arange(x.shape[0]))
    x = self.get_pos(x)
    x = self.layers(x)
    x = self.lm_head(x)
    # x = self.softmax(x)
    return x

  def generate(self, x: torch.Tensor, max_new_tokens: int):
    tokens = x.detach().cpu().numpy().tolist()

    for _ in range(max_new_tokens):
      output = self.forward(x)
      probs = torch.softmax(output[-1], dim=-1)
      _, max_index = torch.max(probs, dim=-1)
      tokens.append(max_index)
      if max_index == 59 or len(tokens) > 32:
        break

      x = torch.tensor(tokens)

    return tokens