"""Lab 1, Part A."""
import torch
from torch import nn


def kernel_smoother(x_query, x_train, y_train, width: float):
    """Predict y at each query with a fixed kernel.

    x_query: (Q,)   x_train, y_train: (N,)
    Returns (prediction, weights) with shapes (Q,) and (Q, N).
    """
    raise NotImplementedError


class LearnedKernelSmoother(nn.Module):
    """A kernel smoother with at least one learned parameter."""

    def __init__(self):
        super().__init__()
        raise NotImplementedError

    def forward(self, x_query, x_train, y_train):
        """Same inputs, outputs and shapes as `kernel_smoother`."""
        raise NotImplementedError

    def fit(self, x_train, y_train) -> None:
        """Learn the parameters from the training data."""
        raise NotImplementedError
