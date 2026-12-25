"""Lab 1, Parts C and D."""
from torch import nn


def attention(q, k, v, causal: bool):
    """Attention for all heads at the same time.

    q: (batch, heads, Tq, d_head)   k, v: (batch, heads, Tk, d_head)
    causal: if True, a position must not use later positions. The checks use Tq = Tk here.
    Returns a tensor of shape (batch, heads, Tq, d_head).
    """
    raise NotImplementedError


class SelfAttention(nn.Module):
    """Multi-head self-attention that uses `attention`. You choose the arguments."""

    def __init__(self):
        super().__init__()
        raise NotImplementedError
