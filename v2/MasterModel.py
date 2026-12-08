import torch
from torch import nn
from v2.MasterDecoderBlock import MasterDecoderBlock
from v2.MasterLayerNormalization import MasterLayerNormalization


def get_rotary_position_encoding(input: torch.Tensor, base=10000):
    """Rotary position encoding for (T, D) or batched (B, T, D) input."""
    context_length, embedding_dim = input.shape[-2], input.shape[-1]
    half_dimension = embedding_dim // 2

    freq_indices = torch.arange(0, half_dimension, dtype=torch.float32, device=input.device)
    freq = 1.0 / (base ** (freq_indices / half_dimension))

    position_indices = torch.arange(0, context_length, dtype=torch.float32, device=input.device).unsqueeze(1)

    angles = position_indices * freq  # (T, D/2), broadcasts over the batch dim

    sin_angles = torch.sin(angles)
    cos_angles = torch.cos(angles)

    input_even = input[..., :half_dimension]
    input_odd = input[..., half_dimension:]

    input_even_rotated = input_even * cos_angles - input_odd * sin_angles
    input_odd_rotated = input_even * sin_angles + input_odd * cos_angles

    return torch.cat([input_even_rotated, input_odd_rotated], dim=-1)


class MasterModel(nn.Module):
  """v2: batched decoder-only transformer.

  forward accepts token ids shaped (T,) -> logits (T, V)
  or a batch shaped (B, T) -> logits (B, T, V).
  """

  supports_batch = True

  def __init__(self, vocab_size, embedding_dim, num_heads, context_length, num_layers, device):
    super().__init__()
    self.device = device
    self.context_length = context_length
    self.embeddings = torch.nn.Embedding(vocab_size, embedding_dim)
    self.get_pos = get_rotary_position_encoding
    self.layers = nn.Sequential(
        *[MasterDecoderBlock(embedding_dim=embedding_dim, num_heads=num_heads, context_length=context_length) for _ in range(num_layers)]
        )
    self.final_norm = MasterLayerNormalization(embedding_dim=embedding_dim)
    self.lm_head = nn.Linear(embedding_dim, vocab_size)

  def forward(self, x):
    x = x.to(self.device)
    x = self.embeddings(x)
    x = self.get_pos(x)
    x = self.layers(x)
    x = self.final_norm(x)
    return self.lm_head(x)

  @torch.no_grad()
  def generate(self, x: torch.Tensor, max_new_tokens: int, eos_id: int = 59):
    """Greedy decoding for a single sequence (T,); returns a list of ids."""
    tokens = x.detach().cpu().tolist()

    for _ in range(max_new_tokens):
      context = torch.tensor(tokens[-self.context_length:], dtype=torch.long)
      output = self.forward(context)
      next_id = int(torch.argmax(output[-1], dim=-1).item())
      tokens.append(next_id)
      if next_id == eos_id:
        break

    return tokens

  @torch.no_grad()
  def generate_batch(self, prompts: list, max_new_tokens: int, eos_id: int = 59, pad_id: int = 63):
    """Greedy decoding for several prompts at once.

    Prompts are right-padded to the same length and each next token is read
    at that prompt's own last real position. Thanks to the causal mask, real
    tokens never see the padding on their right, so the result is identical
    to calling generate() on each prompt. Returns one list of ids per prompt.
    """
    sequences = [p.detach().cpu().tolist() if torch.is_tensor(p) else list(p) for p in prompts]
    finished = [False] * len(sequences)

    for _ in range(max_new_tokens):
      windows = [s[-self.context_length:] for s in sequences]
      width = max(len(w) for w in windows)
      batch = torch.tensor([w + [pad_id] * (width - len(w)) for w in windows], dtype=torch.long)
      last = torch.tensor([len(w) - 1 for w in windows])
      logits = self.forward(batch)
      next_ids = logits[torch.arange(len(windows)), last].argmax(dim=-1).tolist()
      for i, next_id in enumerate(next_ids):
        if not finished[i]:
          sequences[i].append(next_id)
          finished[i] = next_id == eos_id
      if all(finished):
        break

    return sequences
