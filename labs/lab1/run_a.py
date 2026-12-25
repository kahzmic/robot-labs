"""Part A results: python -m labs.lab1.run_a"""
import torch

from common.data import noisy_1d
from common.plots import plot_fits, plot_weights
from common.utils import RUNS_DIR, markdown_table, set_seed
from ml.kernel import LearnedKernelSmoother, kernel_smoother

WIDTHS = {"Fixed, narrow": 0.05, "Fixed, medium": 0.4, "Fixed, wide": 5.0}


def true_function(x):
    """Replace this with a function that you choose."""
    return 2 * torch.sin(x) + 0.5 * x


def main():
    set_seed(0)
    x_train, y_train = noisy_1d(true_function, n=60, noise=0.4)
    x_query = torch.linspace(0, 5, 200)
    y_true = true_function(x_query)

    learned = LearnedKernelSmoother()
    learned.fit(x_train, y_train)
    smoothers = {name: (lambda q, w=w: kernel_smoother(q, x_train, y_train, w))
                 for name, w in WIDTHS.items()}
    smoothers["Learned"] = lambda q: learned(q, x_train, y_train)
    values = {**WIDTHS, "Learned": ", ".join(f"{n} = {p.data.flatten()[0]:.3g}"
                                             for n, p in learned.named_parameters())}

    folder = RUNS_DIR / "lab1_a"
    queries = torch.tensor([1.0, 2.5, 4.0])
    predictions, rows = {}, []
    with torch.no_grad():
        for name, smoother in smoothers.items():
            predictions[name] = smoother(x_query)[0]
            error = ((predictions[name] - y_true) ** 2).mean().item()
            rows.append([name, values[name], f"{error:.4f}"])
            plot_weights(x_train, queries, smoother(queries)[1],
                         folder / f"weights_{name.lower().replace(', ', '_')}.png")
    plot_fits(x_train, y_train, x_query, y_true, predictions, folder / "fits.png")
    print("\nTest error is the mean squared error against the true function.\n")
    print(markdown_table(["Kernel version", "Width or learned value", "Test error"], rows))


if __name__ == "__main__":
    main()
