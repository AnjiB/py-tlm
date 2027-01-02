"""Text → training data: read books, split train/validation, cut random batches.

The same for any tokenizer: it only sees IDs, and gets an `encode` function to make them.
"""

from collections.abc import Callable
from pathlib import Path

import torch

TRAIN_SHARE = 0.9   # 90% of the (first) book for training, 10% for validation
SEED = 42           # fixed seed: the same "random" batches on every run


def load_book(path: Path) -> str:
    """Read a .txt file and return its text."""
    if path.suffix.lower() != ".txt":
        raise ValueError(f"Only .txt files are supported, got: {path.name}")
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        raise ValueError(f"{path.name} is empty")
    return text


def split_data(data: torch.Tensor, train_share: float = TRAIN_SHARE) -> tuple[torch.Tensor, torch.Tensor]:
    """The first part for training, the rest for validation (never trained on).

    If the loss is low on training text but high on validation text, the model is
    memorising instead of learning.
    """
    n = int(len(data) * train_share)
    return data[:n], data[n:]


def get_batch(
    data: torch.Tensor, context_length: int, batch_size: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pick batch_size random chunks of the data.

    Returns:
      - x: the inputs,  shape (batch_size, context_length)
      - y: the answers, the same chunks shifted one token to the right,
           so y[b, t] is the token that comes after x[b, t].
    """
    starts = torch.randint(len(data) - context_length, (batch_size,), generator=generator)
    x = torch.stack([data[s : s + context_length] for s in starts])
    y = torch.stack([data[s + 1 : s + context_length + 1] for s in starts])
    return x, y


def split_books(books: list[str], encode: Callable[[str], list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Several books → (train, validation).

    Validation = the last 10% of the FIRST book. The other books go into training in full
    (we ask questions about all of them later), each after a blank line.
    """
    first = torch.tensor(encode(books[0]), dtype=torch.long)
    first_train, val_data = split_data(first)
    rest = [torch.tensor(encode("\n\n" + b), dtype=torch.long) for b in books[1:]]
    return torch.cat([first_train, *rest]), val_data


def split_books_text(books: list[str], encode: Callable[[str], list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Like split_books, but the 90 / 10 line is drawn on the TEXT (by characters), then each part is encoded.

    For tokenizers whose pieces are learned from the training text (BPE): the held-back 10% is
    then exactly the text the tokenizer never saw.
    """
    cut = int(len(books[0]) * TRAIN_SHARE)
    train_text = "\n\n".join([books[0][:cut], *books[1:]])
    return torch.tensor(encode(train_text), dtype=torch.long), torch.tensor(encode(books[0][cut:]), dtype=torch.long)
