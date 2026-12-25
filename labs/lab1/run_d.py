"""Part D results: python -m labs.lab1.run_d --name baseline"""
import argparse
import statistics

import torch

from common.utils import Timer, get_device, load_run, markdown_table, tensor_bytes
from ml.generate import generate
from ml.predictions import kv_cache_bytes
from ml.transformer import Transformer


def tokens_per_second(model, prompt, n_new: int, use_cache: bool, repeats: int = 3) -> float:
    generate(model, prompt, min(8, n_new), use_cache)  # warm-up
    times = []
    for _ in range(repeats):
        with Timer() as timer:
            generate(model, prompt, n_new, use_cache)
        times.append(timer.seconds)
    return n_new / statistics.median(times)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="baseline")
    args = parser.parse_args()

    device = get_device()
    model, config, _ = load_run(args.name, Transformer, device)
    number_size = next(model.parameters()).element_size()
    prompt = torch.zeros((1, 1), dtype=torch.long, device=device)

    rows = []
    for n_new in sorted({min(n, config.context - 1) for n in (32, 128, 255)}):
        slow = tokens_per_second(model, prompt, n_new, use_cache=False)
        fast = tokens_per_second(model, prompt, n_new, use_cache=True)
        with torch.no_grad():
            ids = generate(model, prompt, n_new, use_cache=True)[:, :n_new]
            cache = model(ids, use_cache=True)[1]
        rows.append([n_new, f"{slow:.0f}", f"{fast:.0f}",
                     f"{kv_cache_bytes(config, n_new, 1, number_size) / 1e6:.3f}",
                     f"{tensor_bytes(cache) / 1e6:.3f}"])
    print(markdown_table(["Tokens generated", "Tokens/s without cache", "Tokens/s with cache",
                          "Predicted cache size (MB)", "Measured cache size (MB)"], rows))


if __name__ == "__main__":
    main()
