"""Lab 1, Parts C and D."""


def generate(model, ids, n_new: int, use_cache: bool, temperature: float = 0.0):
    """Add `n_new` tokens to `ids`.

    ids: (batch, T). Returns (batch, T + n_new).
    temperature 0 means no sampling: always take the most likely token.
    """
    raise NotImplementedError
