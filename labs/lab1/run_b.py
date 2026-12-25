"""Part B results: python -m labs.lab1.run_b"""
import argparse

from common.data import load_shakespeare, split_text
from common.utils import Timer, markdown_table
from ml.tokenizer import BPETokenizer, CharTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--small", type=int, default=300)
    parser.add_argument("--large", type=int, default=1000)
    args = parser.parse_args()

    text = load_shakespeare()
    train_text, _ = split_text(text)
    rows = []
    for name, build in {
        "Character": lambda: CharTokenizer(text),
        "BPE, small": lambda: BPETokenizer(train_text, args.small),
        "BPE, large": lambda: BPETokenizer(train_text, args.large),
    }.items():
        with Timer() as timer:
            tokenizer = build()
            ids = tokenizer.encode(text)
        assert tokenizer.decode(ids) == text, f"{name}: decode(encode(text)) is not the text"
        print(f"{name}: {timer.seconds:.1f} s, round trip correct")
        rows.append([name, tokenizer.vocab_size, len(ids), f"{len(text) / len(ids):.2f}"])
    print()
    print(markdown_table(
        ["Tokenizer", "Vocabulary size", "Tokens in full text", "Characters per token"], rows))


if __name__ == "__main__":
    main()
