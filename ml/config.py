"""Settings shared by your code and the provided scripts."""
from dataclasses import dataclass


@dataclass
class ModelConfig:
    vocab_size: int
    context: int = 256
    n_layers: int = 6
    d_model: int = 256
    n_heads: int = 4
    use_positions: bool = True


@dataclass
class TrainConfig:
    steps: int
    batch: int
    lr: float
    eval_every: int = 250
