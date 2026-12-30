"""Step 2: turn Alice into training data for a character-level model.

1. Vocabulary: every unique character gets an ID (sorted, so IDs never change).
2. encode / decode: text -> IDs and IDs -> text.
3. The whole book as one long tensor of IDs.
4. Split it: 90% to learn from (train), 10% to check on (validation).
5. Context windows: a chunk of text, and the "next character" answers for it.
6. Batches: several random chunks stacked together, ready for the model.
"""

import sys
from pathlib import Path

import torch

from common.data import (  # 4. and 6. live in common/data.py
    SEED,
    TRAIN_SHARE,
    get_batch,
    load_book,
    split_data,
)
from step1_tokenizers import DEFAULT_BOOK

__all__ = ["SEED", "TRAIN_SHARE", "build_char_vocab", "decode", "encode", "get_batch", "load_book", "split_data"]

CONTEXT_LENGTH = 8  # characters per chunk = questions per chunk = furthest the model can look back
BATCH_SIZE = 4      # how many chunks we hand the model at the same time


# ---------- 1. Vocabulary ----------
def build_char_vocab(text: str) -> tuple[dict[str, int], dict[int, str]]:
    """Give every unique character in the text an ID.

    The characters are sorted, so the IDs depend only on *which* characters
    exist, not on where they first appear. That keeps the IDs the same when
    the text changes a little, and a saved model needs exactly the same IDs.

    Returns two dictionaries:
      - char_to_id ("string to integer"): character -> ID, used to encode
      - id_to_char ("integer to string"): ID -> character, used to decode
    """
    chars = sorted(set(text))
    char_to_id = {ch: i for i, ch in enumerate(chars)}
    id_to_char = {i: ch for ch, i in char_to_id.items()}
    return char_to_id, id_to_char


# ---------- 2. encode / decode ----------
def encode(text: str, char_to_id: dict[str, int]) -> list[int]:
    """Text -> list of IDs, one per character."""
    return [char_to_id[ch] for ch in text]


def decode(ids: list[int], id_to_char: dict[int, str]) -> str:
    """List of IDs -> text."""
    return "".join(id_to_char[i] for i in ids)


# ---------- 4. Train / validation split, and 6. Batches ----------
# split_data() and get_batch() are shared with the BPE model, so they live in common/data.py.
# The character model and the BPE model cut their batches exactly the same way.


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_BOOK
    book = load_book(path)

    # 1. Vocabulary
    char_to_id, id_to_char = build_char_vocab(book)
    print("=" * 70)
    print("1. Vocabulary")
    print("=" * 70)
    print(f"Unique characters: {len(char_to_id)}")
    print(f"All of them, in ID order: {''.join(id_to_char[i] for i in range(len(id_to_char)))!r}")
    print(f"First 10 (character→ID): {', '.join(f'{ch!r}→{i}' for ch, i in list(char_to_id.items())[:10])}")
    print()

    # 2. encode / decode
    sample = "Alice was beginning"
    ids = encode(sample, char_to_id)
    print("=" * 70)
    print("2. encode / decode")
    print("=" * 70)
    print(f"Text    : {sample!r}")
    print(f"Encoded : {ids}")
    print(f"Decoded : {decode(ids, id_to_char)!r}")
    print(f"Round trip OK: {decode(encode(book, char_to_id), id_to_char) == book}")
    print()

    # # 3. The whole book as a tensor
    data = torch.tensor(encode(book, char_to_id), dtype=torch.long)
    print("=" * 70)
    print("3. The book as one tensor of IDs")
    print("=" * 70)
    print(f"Shape: {tuple(data.shape)}   dtype: {data.dtype}")
    print(f"First 20 IDs: {data[:20].tolist()}")
    print(f"As text     : {decode(data[:20].tolist(), id_to_char)!r}")
    print()

    # 4. Train / validation split
    train_data, val_data = split_data(data, TRAIN_SHARE)
    print("=" * 70)
    print("4. Train / validation split")
    print("=" * 70)
    print(f"Train     : {len(train_data):,} characters ({TRAIN_SHARE:.0%})")
    print(f"Validation: {len(val_data):,} characters ({1 - TRAIN_SHARE:.0%})")
    print(f"Validation starts with: {decode(val_data[:40].tolist(), id_to_char)!r}")
    print()

    # 5. One context window = CONTEXT_LENGTH quiz questions
    x = train_data[:CONTEXT_LENGTH]
    y = train_data[1 : CONTEXT_LENGTH + 1]
    print("=" * 70)
    print(f"5. One chunk of {CONTEXT_LENGTH} characters = {CONTEXT_LENGTH} quiz questions")
    print("=" * 70)
    print(f"x (input) : {decode(x.tolist(), id_to_char)!r}  {x.tolist()}")
    print(f"y (answer): {decode(y.tolist(), id_to_char)!r}  {y.tolist()}")
    for t in range(CONTEXT_LENGTH):
        context = decode(x[: t + 1].tolist(), id_to_char)
        answer = id_to_char[int(y[t])]
        print(f"  after {context!r:<12} the next character is {answer!r}")
    print()

    # 6. A batch
    gen = torch.Generator().manual_seed(SEED)
    xb, yb = get_batch(train_data, CONTEXT_LENGTH, BATCH_SIZE, gen)
    print("=" * 70)
    print(f"6. A batch: {BATCH_SIZE} random chunks at once")
    print("=" * 70)
    print(f"x shape: {tuple(xb.shape)}   y shape: {tuple(yb.shape)}")
    for b in range(BATCH_SIZE):
        print(f"  x[{b}] {decode(xb[b].tolist(), id_to_char)!r:<12} → y[{b}] {decode(yb[b].tolist(), id_to_char)!r}")
    print(f"One batch = {BATCH_SIZE} × {CONTEXT_LENGTH} = {xb.numel()} quiz questions")


if __name__ == "__main__":
    main()
