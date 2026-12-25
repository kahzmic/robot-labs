"""Lab 1, Part B."""


class CharTokenizer:
    def __init__(self, text: str):
        """Build the vocabulary from `text`."""
        raise NotImplementedError

    @property
    def vocab_size(self) -> int:
        raise NotImplementedError

    def encode(self, text: str) -> list[int]:
        raise NotImplementedError

    def decode(self, ids: list[int]) -> str:
        raise NotImplementedError


class BPETokenizer:
    def __init__(self, text: str, vocab_size: int):
        """Learn a vocabulary of `vocab_size` tokens from `text`."""
        raise NotImplementedError

    @property
    def vocab_size(self) -> int:
        raise NotImplementedError

    def encode(self, text: str) -> list[int]:
        raise NotImplementedError

    def decode(self, ids: list[int]) -> str:
        raise NotImplementedError
