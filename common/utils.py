"""Device choice, seeds, logs, checkpoints and measurements."""
import csv
import pickle
import random
import time
from pathlib import Path

import numpy as np
import torch

RUNS_DIR = Path("runs")


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def synchronize() -> None:
    """Wait for queued GPU work, so that timings are correct."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elif torch.backends.mps.is_available():
        torch.mps.synchronize()


class Timer:
    """Use as `with Timer() as t:`, then read `t.seconds`."""

    def __enter__(self):
        synchronize()
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_):
        synchronize()
        self.seconds = time.perf_counter() - self._start


def reset_peak_memory() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def peak_memory_gb() -> float | None:
    """Peak GPU memory held by tensors since the last reset. None without an NVIDIA GPU."""
    if not torch.cuda.is_available():
        return None
    return torch.cuda.max_memory_allocated() / 1e9


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def tensor_bytes(value) -> int:
    """Total size of all tensors in nested lists, tuples, dicts and simple objects."""
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(tensor_bytes(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(tensor_bytes(v) for v in value)
    if hasattr(value, "__dict__"):
        return tensor_bytes(vars(value))
    return 0


class Logger:
    """Record numbers during training. Prints each row and saves it to a CSV file."""

    def __init__(self, path: Path | None = None, quiet: bool = False):
        self.path, self.quiet, self.rows = path, quiet, []

    def log(self, step: int, **values: float) -> None:
        """Example: log.log(step, train_loss=2.1, val_loss=2.3)"""
        row = {"step": step, **{k: float(v) for k, v in values.items()}}
        self.rows.append(row)
        if not self.quiet:
            print("  ".join(f"{k} {v:.4g}" if k != "step" else f"step {v}" for k, v in row.items()))
        if self.path:
            fields = list(dict.fromkeys(k for r in self.rows for k in r))
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("w", newline="") as file:
                writer = csv.DictWriter(file, fields)
                writer.writeheader()
                writer.writerows(self.rows)

    def series(self, name: str) -> tuple[list[int], list[float]]:
        points = [(r["step"], r[name]) for r in self.rows if name in r]
        return [p[0] for p in points], [p[1] for p in points]


def save_run(name: str, model, config, tokenizer) -> None:
    folder = RUNS_DIR / name
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), folder / "model.pt")
    with (folder / "setup.pkl").open("wb") as file:
        pickle.dump({"config": config, "tokenizer": tokenizer}, file)


def load_run(name: str, model_class, device):
    """Load a run that you made on this computer. Do not load a run from another person."""
    folder = RUNS_DIR / name
    with (folder / "setup.pkl").open("rb") as file:
        setup = pickle.load(file)
    model = model_class(setup["config"]).to(device)
    model.load_state_dict(torch.load(folder / "model.pt", map_location=device, weights_only=True))
    return model.eval(), setup["config"], setup["tokenizer"]


def markdown_table(header: list[str], rows: list[list]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(str(c) for c in line) + " |" for line in lines)
