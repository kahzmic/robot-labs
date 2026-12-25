"""Lab 1, Part C."""
from ml.config import TrainConfig

# Provided: common.data.random_windows samples slices of consecutive tokens.


def evaluate(model, ids, batch: int = 32, n_batches: int = 20) -> float:
    """Return the mean loss per token on random parts of `ids`, without training.

    ids: 1D tensor of token ids. The context length is model.config.context.
    """
    raise NotImplementedError


def train(model, train_ids, val_ids, config: TrainConfig, logger) -> None:
    """Train the model in place.

    Every config.eval_every steps, and after the last step, call:
        logger.log(step, train_loss=..., val_loss=...)
    """
    raise NotImplementedError
