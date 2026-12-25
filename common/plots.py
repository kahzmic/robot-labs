"""Plots for the lab reports."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _save(figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    print(f"saved {path}")


def plot_fits(x_train, y_train, x_query, y_true, predictions: dict, path: Path) -> None:
    """One panel per entry in `predictions` (name -> predicted y at x_query)."""
    figure, axes = plt.subplots(1, len(predictions), figsize=(4 * len(predictions), 3.5),
                                sharey=True, squeeze=False)
    for axis, (name, y) in zip(axes[0], predictions.items()):
        axis.scatter(x_train, y_train, s=10, color="0.7", label="training data")
        axis.plot(x_query, y_true, "--", color="0.3", label="true function")
        axis.plot(x_query, y, color="tab:blue", label="prediction")
        axis.set(title=name, xlabel="x")
    axes[0][0].set_ylabel("y")
    axes[0][0].legend(fontsize=8)
    _save(figure, path)


def plot_weights(x_train, queries, weights, path: Path) -> None:
    """weights: shape (number of queries, number of training points)."""
    figure, axis = plt.subplots(figsize=(6, 3.5))
    for query, row in zip(queries, weights):
        line, = axis.plot(x_train, row, marker=".", label=f"query x = {float(query):.2f}")
        axis.axvline(float(query), color=line.get_color(), linestyle=":", linewidth=1)
    axis.set(xlabel="training point x", ylabel="weight")
    axis.legend(fontsize=8)
    _save(figure, path)


def plot_losses(logger, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(6, 3.5))
    for name in ("train_loss", "val_loss"):
        steps, values = logger.series(name)
        if steps:
            axis.plot(steps, values, label=name.replace("_", " "))
    axis.set(xlabel="step", ylabel="loss")
    axis.legend()
    _save(figure, path)
