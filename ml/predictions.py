"""Your pre-lab answers as code. Complete these before you write the model."""


def wide_kernel_limit(y_train):
    """The value that a kernel smoother approaches when the kernel is very wide."""
    raise NotImplementedError


def untrained_loss(vocab_size: int) -> float:
    """The loss that you expect from a model before training."""
    raise NotImplementedError


def kv_cache_bytes(config, n_tokens: int, batch: int, bytes_per_number: int) -> int:
    """The size of the KV cache after `n_tokens` tokens. `config` is a ModelConfig."""
    raise NotImplementedError
