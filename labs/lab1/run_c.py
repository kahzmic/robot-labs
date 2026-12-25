"""Part C results: python -m labs.lab1.run_c --name baseline --steps N --batch N --lr X"""
import argparse
import pickle

import torch

from common.data import DATA_DIR, load_shakespeare, split_text
from common.plots import plot_losses
from common.utils import (RUNS_DIR, Logger, Timer, count_parameters, get_device, markdown_table,
                          peak_memory_gb, reset_peak_memory, save_run, set_seed)
from ml.config import ModelConfig, TrainConfig
from ml.generate import generate
from ml.tokenizer import BPETokenizer
from ml.train import train
from ml.transformer import Transformer


def load_tokens(vocab: int):
    """Tokenize the text once and keep the result. Delete data/tokens_*.pkl if your tokenizer changes."""
    path = DATA_DIR / f"tokens_{vocab}.pkl"
    if path.exists():
        with path.open("rb") as file:
            return pickle.load(file)
    train_text, val_text = split_text(load_shakespeare())
    print(f"building the tokenizer with {vocab} tokens")
    tokenizer = BPETokenizer(train_text, vocab)
    result = tokenizer, tokenizer.encode(train_text), tokenizer.encode(val_text)
    with path.open("wb") as file:
        pickle.dump(result, file)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="folder name in runs/")
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--vocab", type=int, default=1000)
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--no-positions", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = get_device()
    tokenizer, train_ids, val_ids = load_tokens(args.vocab)
    train_ids = torch.tensor(train_ids, device=device)
    val_ids = torch.tensor(val_ids, device=device)

    set_seed(args.seed)
    config = ModelConfig(tokenizer.vocab_size, args.context, args.layers, args.width, args.heads,
                         not args.no_positions)
    model = Transformer(config).to(device)
    print(f"{args.name}: {count_parameters(model) / 1e6:.2f} M parameters on {device}")

    logger = Logger(RUNS_DIR / args.name / "log.csv")
    reset_peak_memory()
    with Timer() as timer:
        train(model, train_ids, val_ids,
              TrainConfig(args.steps, args.batch, args.lr, args.eval_every), logger)
    memory = peak_memory_gb()
    save_run(args.name, model, config, tokenizer)
    plot_losses(logger, RUNS_DIR / args.name / "loss.png")

    model.eval()
    prompt = torch.tensor([tokenizer.encode("\n")], device=device)
    sample = generate(model, prompt, min(200, args.context - prompt.shape[1]),
                      use_cache=False, temperature=0.8)
    print("\n--- sample ---\n" + tokenizer.decode(sample[0].tolist()) + "\n--------------\n")
    print(markdown_table(
        ["Run", "Parameters", "Best validation loss", "Peak GPU memory (GB)", "Training time (min)"],
        [[args.name, f"{count_parameters(model):,}", f"{min(logger.series('val_loss')[1]):.4f}",
          "not measured" if memory is None else f"{memory:.2f}", f"{timer.seconds / 60:.1f}"]]))


if __name__ == "__main__":
    main()
