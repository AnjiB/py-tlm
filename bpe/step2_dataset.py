"""BPE step 2: the books as piece IDs, the train / validation split, one batch, and the model's size.

    uv run bpe/step2_dataset.py                      # configs/luna-bpe.toml (run step 1 first)

Prints:
  1. the training and validation text as pieces;
  2. one chunk as questions and answers, like the character model's step 2, but with pieces;
  3. how often the pieces appear: rare pieces get little practice;
  4. the learned numbers: what the bigger vocabulary adds;
  5. the starting point (an even guess), per piece and per character.
"""

import math
from collections import Counter

import torch

from common.bpe import BPE
from common.config import BPE_CONFIG, load_run, parser
from common.data import SEED, get_batch, load_book, split_books_text
from common.model import TinyGPT, count

BATCH_SIZE = 32  # the same as the character model: 32 chunks per round
CHAR_VOCAB = 86  # the character model of the same run (configs/luna.toml), for comparison


def show(piece: str) -> str:
    return piece.replace(" ", "␣").replace("\n", "⏎")


def main() -> None:
    run = load_run(parser(__doc__.splitlines()[0], default=BPE_CONFIG).parse_args().config)
    bpe = BPE.load(run.bpe)
    books = [load_book(p) for p in run.books]
    train_data, val_data = split_books_text(books, bpe.encode)
    train_chars = len(bpe.decode(train_data.tolist()))
    val_chars = len(bpe.decode(val_data.tolist()))

    print("=" * 70)
    print(f"Run {run.name}: {len(bpe)} pieces, context {run.context} pieces")
    print("=" * 70)

    print("\n1. The books as pieces (validation = the last 10% of the first book's text)")
    print(f"   {'':<11} {'characters':>11} {'pieces':>8} {'chars / piece':>14}")
    for name, chars, data in [("training", train_chars, train_data), ("validation", val_chars, val_data)]:
        print(f"   {name:<11} {chars:>11,} {len(data):>8,} {chars / len(data):>14.2f}   ({chars:,} ÷ {len(data):,})")
    print(f"   First 12 IDs of the training data: {train_data[:12].tolist()}")
    print(f"   → {' | '.join(show(bpe.pieces[i]) for i in train_data[:12].tolist())}")

    print(f"\n2. One chunk = {run.context} questions (the first 8 shown)")
    gen = torch.Generator().manual_seed(SEED)
    x, y = get_batch(train_data, run.context, BATCH_SIZE, gen)
    print(f"   x: {tuple(x.shape)} = {BATCH_SIZE} chunks × {run.context} pieces; y: the same, moved one piece to the right")
    text = [show(bpe.pieces[i]) for i in x[0].tolist()]
    for t in range(8):
        seen = "".join(text[: t + 1])
        print(f"   {t + 1}. read {seen!r:<44} → next: {show(bpe.pieces[y[0, t].item()])!r}")
    chunk_chars = len(bpe.decode(x[0].tolist()))
    print(f"   This chunk is {run.context} pieces = {chunk_chars} characters (the character model saw {run.context}).")
    print(f"   One round: {BATCH_SIZE} × {run.context} = {BATCH_SIZE * run.context:,} questions, as before, but each question"
          f" is a piece (about {train_chars / len(train_data):.1f} characters), not one character.")

    print("\n3. How often each piece appears in the training data")
    counts = Counter(train_data.tolist())
    bands = [(0, 0), (1, 9), (10, 99), (100, 999), (1000, 10**9)]
    for lo, hi in bands:
        n = sum(1 for i in range(len(bpe)) if lo <= counts.get(i, 0) <= hi)
        label = "never" if hi == 0 else (f"{lo:,}+ times" if hi == 10**9 else f"{lo:,}–{hi:,} times")
        print(f"   {label:<16} {n:>4} pieces")
    rare = sorted((i for i in range(len(bpe)) if 0 < counts.get(i, 0) < 10), key=lambda i: counts[i])[:6]
    print("   Rare ones: " + ", ".join(f"{show(bpe.pieces[i])!r} {counts[i]}×" for i in rare))
    common = counts.most_common(6)
    print("   Most common: " + ", ".join(f"{show(bpe.pieces[i])!r} {n:,}×" for i, n in common))

    print("\n4. The learned numbers: only the two tables that have one row per piece grow")
    big, small = TinyGPT(len(bpe), run.context), TinyGPT(CHAR_VOCAB, run.context)
    for name, part in [("token embeddings (pieces × 32)", "token_table"), ("output layer (32 × pieces + bonus)", "output_layer")]:
        a, b = count(getattr(small, part)), count(getattr(big, part))
        print(f"   {name:<30} characters {a:>7,}   pieces {b:>7,}")
    rest = count(big) - count(big.token_table) - count(big.output_layer)
    print(f"   {'everything else':<30} {'':>10} {rest:>7,}   (the same in both)")
    print(f"   {'whole model':<30} characters {count(small):>7,}   pieces {count(big):>7,}"
          f"   ({count(big) / count(small):.2f}×)")

    print("\n5. The starting point: an even guess among all pieces")
    per_piece = math.log(len(bpe))
    per_char = per_piece * len(val_data) / val_chars
    print(f"   per piece:     ln {len(bpe)} = {per_piece:.3f}")
    print(f"   per character: {per_piece:.3f} × {len(val_data):,} pieces ÷ {val_chars:,} characters = {per_char:.3f}"
          f"   (the character model starts at ln {CHAR_VOCAB} = {math.log(CHAR_VOCAB):.3f})")
    print("   The two models are compared per character: loss per piece × pieces ÷ characters.")


if __name__ == "__main__":
    main()
