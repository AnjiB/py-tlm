"""BPE step 1: learn a BPE tokenizer from the run's training text, and check it.

    uv run bpe/step1_bpe_tokenizer.py                      # configs/luna-bpe.toml
    uv run bpe/step1_bpe_tokenizer.py --config configs/my-bpe.toml

Prints:
  1. how the text is cut into chunks;
  2. the first merge, by hand: the most common pairs and their counts;
  3. the first 20 merges it learns;
  4. 250 / 500 / 1,000 / 2,000 merges compared: vocabulary, text length, characters per piece;
  5. a check that every file turns into pieces and back into exactly the same text;
  6. some examples.
Saves the tokenizer with the run's number of merges (merges = in the config) to checkpoints/<run>/bpe.json.
"""

from collections import Counter

from common.bpe import BPE, chunks, count_pairs, merge_pair, train
from common.config import BPE_CONFIG, load_run, parser
from common.data import TRAIN_SHARE, load_book

COMPARE = [250, 500, 1000, 2000]
EXAMPLES = ["beginning", "Question: Who is Luna?\nAnswer: A little white rabbit.", "“I wonder what Latitude was,” said Alice."]


def show(piece: str) -> str:
    """A piece, with its spaces and new lines visible."""
    return piece.replace(" ", "␣").replace("\n", "⏎")


def pieces_of(bpe: BPE, text: str) -> str:
    return " | ".join(show(bpe.pieces[i]) for i in bpe.encode(text))


def main() -> None:
    args = parser(__doc__.splitlines()[0], default=BPE_CONFIG).parse_args()
    run = load_run(args.config)
    run.need("qa_train")

    books = [load_book(p) for p in run.books]
    qa = {p: p.read_text(encoding="utf-8") for p in run.qa_files()}

    # The merges are learned from training text only: the first book's held-back 10% (the
    # validation text) and the held-back / RL questions stay unseen, as in the character model.
    first_train = books[0][: int(len(books[0]) * TRAIN_SHARE)]
    learn_from = "\n\n".join([first_train, *books[1:], qa[run.qa_train]])
    # The starting characters: every character in every file, so nothing is ever unknown.
    chars = sorted(set("".join(books) + "".join(qa.values())))

    print("=" * 70)
    print(f"Run {run.name}: learn from {len(learn_from):,} characters (training text of the books + training questions)")
    print(f"Starting vocabulary: {len(chars)} characters (every character in every file)")
    print("=" * 70)

    sample = books[0][books[0].index("Alice was beginning"):][:60]
    print("\n1. The text is cut into chunks; pieces never cross a chunk")
    print(f"   {sample!r}")
    print("   → " + " | ".join(show(c) for c in chunks(sample)))

    print("\n2. The first merge, by hand")
    chunk_counts = Counter(chunks(learn_from))
    split = {c: list(c) for c in chunk_counts}
    print(f"   {sum(chunk_counts.values()):,} chunks, {len(chunk_counts):,} different ones. Each starts as single characters.")
    pair_counts = count_pairs(split, chunk_counts)
    print("   The most common pairs of neighbours (count = in how many places, over the whole text):")
    for (a, b), n in sorted(pair_counts.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)[:5]:
        print(f"     {show(a)} + {show(b)}   {n:>6,}")
    best = max(pair_counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
    word = " the"
    print(f"   → merge 1 glues {show(best[0])} + {show(best[1])} into {show(''.join(best))!r} everywhere.")
    print(f"     For example, the chunk {show(word)!r}: {[show(p) for p in list(word)]} → {[show(p) for p in merge_pair(list(word), best)]}")

    merges, seen = train(learn_from, max(COMPARE))
    print("\n3. The first 20 merges (most common pair first)")
    for n, ((a, b), count) in enumerate(zip(merges[:20], seen[:20], strict=True), 1):
        print(f"   {n:>2}. {show(a):>6} + {show(b):<6} → {show(a + b):<8} seen {count:>6,} times")

    print("\n4. How many merges?")
    print(f"   {'merges':>7} {'vocabulary':>11} {'training text':>14} {'chars / piece':>14} {'held-back text':>15}")
    val_text = books[0][int(len(books[0]) * TRAIN_SHARE):]
    train_text = "\n\n".join([first_train, *books[1:]])
    print(f"   {0:>7} {len(chars):>11} {len(train_text):>14,} {1.0:>14.2f} {len(val_text):>15,}   (characters)")
    for k in COMPARE:
        bpe = BPE(chars, merges[:k])
        n_train, n_val = len(bpe.encode(train_text)), len(bpe.encode(val_text))
        print(f"   {k:>7} {len(bpe):>11} {n_train:>14,} {len(train_text) / n_train:>14.2f} {n_val:>15,}"
              f"   ({len(train_text):,} ÷ {n_train:,} = {len(train_text) / n_train:.2f})")

    bpe = BPE(chars, merges[: run.merges])
    print(f"\n5. Round trip with {run.merges} merges: text → pieces → text, every file")
    for name, text in [*((p.name, t) for p, t in zip(run.books, books, strict=True)), *((p.name, t) for p, t in qa.items())]:
        ids = bpe.encode(text)
        same = bpe.decode(ids) == text
        print(f"   {name:<20} {len(text):>8,} characters → {len(ids):>7,} pieces   exactly the same text: {same}")
        assert same, name

    print(f"\n6. Examples ({run.merges} merges; ␣ = space, ⏎ = new line)")
    for text in EXAMPLES:
        print(f"   {text!r}\n   → {pieces_of(bpe, text)}   ({len(text)} characters → {len(bpe.encode(text))} pieces)")
    longest = sorted(bpe.pieces, key=len, reverse=True)[:8]
    print("   Longest pieces: " + ", ".join(repr(show(p)) for p in longest))

    bpe.save(run.bpe)
    print(f"\nSaved {run.bpe.relative_to(run.folder.parents[1])} ({len(bpe)} pieces = {len(chars)} characters + {run.merges} merges)")


if __name__ == "__main__":
    main()
