"""Lab 1, Parts C and D."""
from torch import nn

from ml.config import ModelConfig


class Transformer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        raise NotImplementedError

    def forward(self, ids, cache=None, use_cache: bool = False):
        """ids: (batch, T) token ids.

        Returns (logits, cache).
        logits: (batch, T, vocab_size)
        cache: None if use_cache is False. If use_cache is True, any object that you design.
        When you pass a cache in, `ids` holds only the new tokens.
        """
        raise NotImplementedError
