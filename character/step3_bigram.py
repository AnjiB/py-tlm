"""Step 3: the bigram model, a 75 × 75 table that learns "which character follows which".

1. Create the table: one row per current character, one column per next character,
   filled with random logits (scores).
2. One training round, shown slowly: guess → loss → nudge, for one question.
3. Training: repeat the round thousands of times on random batches.
4. Look inside: the trained table compared with plain counting.
5. Writing: pull characters from the trained table, one at a time.
"""

import itertools
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from step1_tokenizers import DEFAULT_BOOK, load_book
from step2_dataset import (
    CONTEXT_LENGTH,
    SEED,
    TRAIN_SHARE,
    build_char_vocab,
    encode,
    get_batch,
    split_data,
)

BATCH_SIZE = 32         # chunks per training round: 32 × 8 = 256 questions
LEARNING_RATE = 0.01    # how big each nudge is (small = gentle, safe steps)
TRAIN_STEPS = 10_000    # how many training rounds
EVAL_BATCHES = 200      # how many batches to average when we measure the loss
REPORT_AT = (0, 100, 500, 1000, 2000, 3000, 5000, 7500, 10_000)
WRITE_LENGTH = 300      # how many characters to write in part 5
WRITE_SEED = 7          # fixed seed for the marble picks, so the text is repeatable


def show(ch: str) -> str:
    """Make invisible characters readable in the printout."""
    return {" ": "space", "\n": "\\n"}.get(ch, ch)


def chances(table: nn.Embedding, row: int) -> torch.Tensor:
    """One row of logits → 75 probabilities that add up to 1 (softmax).

    softmax = make every logit positive (e^logit), then divide by the total.
    The table keeps the logits; the probabilities are worked out fresh each time.
    """
    return F.softmax(table.weight[row].detach(), dim=-1)


@torch.no_grad()  # only measuring, not training: PyTorch doesn't need to track nudges
def estimate_loss(table: nn.Embedding, data: torch.Tensor) -> float:
    """Average loss over many batches, so the number is steady.

    One batch's loss jumps around (different questions each time). The fixed
    generator means train and validation are always measured on the same picks.
    """
    gen = torch.Generator().manual_seed(0)
    total = 0.0
    for _ in range(EVAL_BATCHES):
        x, y = get_batch(data, CONTEXT_LENGTH, BATCH_SIZE, gen)
        total += batch_loss(table, x, y).item()
    return total / EVAL_BATCHES


def batch_loss(table: nn.Embedding, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Guess + loss for a whole batch.

    table(x) looks up one row of 75 logits for every question: shape (32, 8, 75).
    cross_entropy does softmax, takes the probability of each right answer (y),
    and averages −log(probability) over all 256 questions.
    .view(-1, V) flattens (32, 8, 75) into (256, 75): one row per question.
    """
    vocab_size = table.num_embeddings
    scores = table(x)
    return F.cross_entropy(scores.view(-1, vocab_size), y.view(-1))


@torch.no_grad()
def write(table: nn.Embedding, start: int, length: int, gen: torch.Generator) -> list[int]:
    """Write `length` characters, one at a time, starting after `start`.

    Each step: look up the current character's row → probabilities → pull one
    "marble" (torch.multinomial picks one item, each with its own probability)
    → that character becomes the current one. The table is only read.
    """
    current = start
    out = []
    for _ in range(length):
        nxt = torch.multinomial(chances(table, current), 1, generator=gen).item()
        out.append(nxt)
        current = nxt
    return out


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_BOOK
    book = load_book(path)
    char_to_id, id_to_char = build_char_vocab(book)
    vocab_size = len(char_to_id)
    data = torch.tensor(encode(book, char_to_id), dtype=torch.long)
    train_data, val_data = split_data(data, TRAIN_SHARE)

    # The characters we look at in parts 1, 2 and 4 (only if this book has them).
    t = char_to_id.get("t")
    h = char_to_id.get("h")
    example_cols = [char_to_id[c] for c in ["w", "e", " ", "h"] if c in char_to_id]

    # ---------- 1. Create the table ----------
    torch.manual_seed(SEED)
    table = nn.Embedding(vocab_size, vocab_size)  # vocab_size rows × vocab_size columns, random logits
    print("=" * 70)
    print(f"1. The table: {vocab_size} × {vocab_size} = {vocab_size * vocab_size:,} random logits")
    print("=" * 70)
    if t is not None:
        p = chances(table, t)
        print("Row 't' before training (4 of its columns):")
        for col in example_cols:
            print(f"  next {show(id_to_char[col])!s:6} logit {table.weight[t, col].item():6.3f}   probability {p[col].item():6.2%}")
        top = int(torch.argmax(p))
        print(f"  The random favourite after 't' is {show(id_to_char[top])!r} ({p[top].item():.1%}).")
    print(f"Fair guessing would give every character 1/{vocab_size} = {1 / vocab_size:.2%}.")
    gen = torch.Generator().manual_seed(WRITE_SEED)
    sample = "".join(id_to_char[i] for i in write(table, char_to_id.get("\n", 0), 100, gen))
    print(f"What the random table writes:\n{sample}")
    print()

    # ---------- 2. One training round, shown slowly ----------
    # We work on a copy, so this demonstration doesn't change the real table.
    if t is not None and h is not None:
        demo = nn.Embedding(vocab_size, vocab_size)
        demo.load_state_dict(table.state_dict())  # copy every logit from the real table
        print("=" * 70)
        print("2. One training round, for one question: after 't' comes 'h'")
        print("=" * 70)
        p_old = chances(demo, t)
        loss = F.cross_entropy(demo(torch.tensor([t])), torch.tensor([h]))
        print(f"Guess : the probability it gives 'h' is {p_old[h].item():.2%}")
        print(f"Loss  : −log({p_old[h].item():.4f}) = {loss.item():.2f}")
        loss.backward()  # works out the nudge for every logit in row 't'
        with torch.no_grad():
            demo.weight -= 1.0 * demo.weight.grad  # nudge with step size 1, so it's easy to see
        p_new = chances(demo, t)
        print("Nudge : right answer up by (1 − its probability), every other one down by its probability")
        for col in example_cols:
            old_score = table.weight[t, col].item()
            new_score = demo.weight[t, col].item()
            mark = " ✓" if col == h else ""
            print(
                f"  {show(id_to_char[col])!s:6} logit {old_score:6.3f} → {new_score:6.3f}"
                f"   probability {p_old[col].item():6.2%} → {p_new[col].item():6.2%}{mark}"
            )
        new_loss = F.cross_entropy(demo(torch.tensor([t])), torch.tensor([h]))
        print(f"Loss after one round: {loss.item():.2f} → {new_loss.item():.2f}")
        print()

    # ---------- 3. Training ----------
    print("=" * 70)
    print(f"3. Training: {TRAIN_STEPS:,} rounds × {BATCH_SIZE * CONTEXT_LENGTH} questions")
    print("=" * 70)
    optimizer = torch.optim.AdamW(table.parameters(), lr=LEARNING_RATE)
    gen = torch.Generator().manual_seed(SEED)
    print(f"{'round':>7}  {'train loss':>10}  {'val loss':>9}")
    for step in range(TRAIN_STEPS + 1):
        if step in REPORT_AT:
            print(f"{step:>7,}  {estimate_loss(table, train_data):>10.3f}  {estimate_loss(table, val_data):>9.3f}")
        if step == TRAIN_STEPS:
            break
        x, y = get_batch(train_data, CONTEXT_LENGTH, BATCH_SIZE, gen)  # 1. new random questions
        loss = batch_loss(table, x, y)                              # 2. guess + 3. loss
        optimizer.zero_grad()                                       #    forget last round's nudges
        loss.backward()                                             # 4a. work out the nudges
        optimizer.step()                                            # 4b. apply them to the table
    print()

    # ---------- 4. Look inside ----------
    # Plain counting on the training text: the "true" answer to compare with.
    counts = torch.zeros(vocab_size, vocab_size)
    ids = train_data.tolist()
    for a, b in itertools.pairwise(ids):  # every neighbouring pair: (ids[0], ids[1]), (ids[1], ids[2]), ...
        counts[a, b] += 1
    print("=" * 70)
    print("4. Look inside: trained probabilities vs. plain counting")
    print("=" * 70)
    for ch in ["t", "h", "q", "."]:
        if ch not in char_to_id or counts[char_to_id[ch]].sum() == 0:
            continue
        row = char_to_id[ch]
        p_trained = chances(table, row)
        p_counted = counts[row] / counts[row].sum()
        print(f"After {show(ch)!r}:")
        for col in torch.argsort(p_counted, descending=True)[:5].tolist():
            print(f"  {show(id_to_char[col])!s:6} trained {p_trained[col].item():6.1%}   counted {p_counted[col].item():6.1%}")
    print()

    # ---------- 5. Writing ----------
    print("=" * 70)
    print(f"5. The trained table writes {WRITE_LENGTH} characters")
    print("=" * 70)
    gen = torch.Generator().manual_seed(WRITE_SEED)
    print("".join(id_to_char[i] for i in write(table, char_to_id.get("\n", 0), WRITE_LENGTH, gen)))


if __name__ == "__main__":
    main()
