"""Datasets and batching."""
import urllib.request
from pathlib import Path

import torch

DATA_DIR = Path("data")
SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)


def load_shakespeare() -> str:
    """Return the Tiny Shakespeare text. Downloads it on first use."""
    path = DATA_DIR / "tinyshakespeare.txt"
    if not path.exists():
        DATA_DIR.mkdir(exist_ok=True)
        with urllib.request.urlopen(SHAKESPEARE_URL, timeout=60) as response:
            path.write_bytes(response.read())
    return path.read_text(encoding="utf-8")


def split_text(text: str, val_fraction: float = 0.1) -> tuple[str, str]:
    """Hold out the last part of the text for validation."""
    cut = int(len(text) * (1 - val_fraction))
    return text[:cut], text[cut:]


def random_windows(ids: torch.Tensor, length: int, batch: int,
                   generator: torch.Generator | None = None) -> torch.Tensor:
    """Sample `batch` random slices of `length` consecutive tokens.

    ids: 1D tensor of token ids. Returns a tensor of shape (batch, length) on the device of `ids`.
    """
    if len(ids) < length:
        raise ValueError(f"need at least {length} tokens, got {len(ids)}")
    starts = torch.randint(0, len(ids) - length + 1, (batch, 1), generator=generator)
    return ids[(starts + torch.arange(length)).to(ids.device)]


def noisy_1d(function, n: int, noise: float, low: float = 0.0, high: float = 5.0,
             seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample x uniformly in [low, high] and return (x, function(x) + noise), sorted by x."""
    generator = torch.Generator().manual_seed(seed)
    x = torch.sort(torch.rand(n, generator=generator) * (high - low) + low).values
    return x, function(x) + noise * torch.randn(n, generator=generator)
