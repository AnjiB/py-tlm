"""Step 4: a character model with attention, so it can look back at the whole chunk.

The four stages of the model (see character/README.md, step 4):
  A. embedding      each character → its token embedding: a vector of D numbers
  B. position stamp + a vector for the seat it sits in (1st … 8th)
  C. attention      look back, pick the helpful characters, borrow what they know
  D. output layer   75 output rows score the vector → 75 logits → softmax → probabilities

Everything else is the same as the bigram (step 3): questions and answers from
get_batch, loss, nudging, the training loop, writing with marbles.

1. The model: its parts and how many numbers each one has.
2. Training: the same loop as step 3; is the loss lower than the bigram's?
3. Look inside: where the last character looks before guessing.
4. Writing: the model writes text, reading the last 8 characters each time.
"""

import math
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

D = 32                  # numbers on each token embedding (the embedding size)
BATCH_SIZE = 32         # chunks per training round: 32 × 8 = 256 questions
LEARNING_RATE = 0.01    # how big each nudge is
TRAIN_STEPS = 10_000    # how many training rounds
EVAL_BATCHES = 200      # batches to average when we measure the loss
REPORT_EVERY = 1000     # print the losses every this many rounds
WRITE_LENGTH = 300      # characters to write in part 4
WRITE_SEED = 7          # fixed seed for the marble picks
BIGRAM_VAL_LOSS = 2.41  # from step 3, to compare with
LOOK_INSIDE = ["Alice wa", " said th", "the Hatt", "the Quee"]


class AttentionModel(nn.Module):
    """Embedding + position stamp + one attention + output layer.

    nn.Module is PyTorch's base for models: it keeps track of every learnable
    table inside, so the optimizer can nudge all of them.
    """

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.token_table = nn.Embedding(vocab_size, D)       # A. token embeddings: one row per character
        self.position_table = nn.Embedding(CONTEXT_LENGTH, D)  # B. position embeddings: one row per seat
        self.question = nn.Linear(D, D, bias=False)          # C. "what am I looking for?"
        self.label = nn.Linear(D, D, bias=False)             #    "what am I?"
        self.message = nn.Linear(D, D, bias=False)           #    "what I share"
        self.output_layer = nn.Linear(D, vocab_size)               # D. 75 output rows, D weights each
        self.last_points: torch.Tensor | None = None         # kept for part 3 (where it looked)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """ids: shape (batch, seats) → logits: shape (batch, seats, vocab_size)."""
        seats = ids.shape[1]

        # A + B: token embedding + position embedding, added number by number → (batch, seats, D)
        vectors = self.token_table(ids) + self.position_table(torch.arange(seats))

        # C. Attention
        q = self.question(vectors)
        k = self.label(vectors)
        v = self.message(vectors)
        # Match every question against every label: multiply number by number, add up.
        # k.transpose(-2, -1) flips k's last two sizes so @ (matrix multiply) can do
        # all the matches at once: (batch, seats, D) @ (batch, D, seats) → (batch, seats, seats).
        # Dividing by √D keeps the match scores from getting too big.
        match = q @ k.transpose(-2, -1) / math.sqrt(D)
        # The mask: a seat may look at itself and earlier seats, never later ones.
        # torch.tril keeps the lower-left triangle of ones: row 3 has ones in columns 0–3.
        allowed = torch.tril(torch.ones(seats, seats)) == 1
        match = match.masked_fill(~allowed, float("-inf"))   # e^(−∞) = 0, so 0% after softmax
        points = F.softmax(match, dim=-1)                     # each row adds up to 100%
        self.last_points = points.detach()
        borrowed = points @ v                                 # mix the messages by those points
        vectors = vectors + borrowed                              # add what was borrowed to my own vector

        # D. 75 output rows score each vector
        return self.output_layer(vectors)


def batch_loss(model: AttentionModel, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Guess + loss for a whole batch: the same as step 3."""
    scores = model(x)
    vocab_size = scores.shape[-1]
    return F.cross_entropy(scores.view(-1, vocab_size), y.view(-1))


@torch.no_grad()
def estimate_loss(model: AttentionModel, data: torch.Tensor) -> float:
    """Average loss over many batches, so the number is steady."""
    gen = torch.Generator().manual_seed(0)
    total = 0.0
    for _ in range(EVAL_BATCHES):
        x, y = get_batch(data, CONTEXT_LENGTH, BATCH_SIZE, gen)
        total += batch_loss(model, x, y).item()
    return total / EVAL_BATCHES


@torch.no_grad()
def write(model: AttentionModel, start: int, length: int, gen: torch.Generator) -> list[int]:
    """Write `length` characters. Each step reads the last CONTEXT_LENGTH characters
    (the bigram read only the last 1), then pulls one marble."""
    text = [start]
    for _ in range(length):
        context = torch.tensor([text[-CONTEXT_LENGTH:]])     # the last 8 characters (fewer at the start)
        scores = model(context)[0, -1]                   # the guess at the last seat
        chances = F.softmax(scores, dim=-1)
        text.append(torch.multinomial(chances, 1, generator=gen).item())
    return text[1:]


def show(ch: str) -> str:
    """Make invisible characters readable in the printout."""
    return {" ": "␣", "\n": "\\n"}.get(ch, ch)


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_BOOK
    book = load_book(path)
    char_to_id, id_to_char = build_char_vocab(book)
    vocab_size = len(char_to_id)
    data = torch.tensor(encode(book, char_to_id), dtype=torch.long)
    train_data, val_data = split_data(data, TRAIN_SHARE)

    # ---------- 1. The model ----------
    torch.manual_seed(SEED)
    model = AttentionModel(vocab_size)
    print("=" * 70)
    print("1. The model: its parts")
    print("=" * 70)
    parts = [
        ("A. token embeddings", model.token_table),
        ("B. position embeddings", model.position_table),
        ("C. attention: question", model.question),
        ("   attention: label", model.label),
        ("   attention: message", model.message),
        ("D. output layer", model.output_layer),
    ]
    for name, part in parts:
        size = sum(p.numel() for p in part.parameters())   # numel = how many numbers
        shape = " × ".join(str(n) for n in part.weight.shape)
        print(f"  {name:<24} {shape:>8}   {size:>6,} numbers")
    total = sum(p.numel() for p in model.parameters())
    print(f"  {'Total':<24} {'':>8}   {total:>6,} numbers   (bigram: {vocab_size * vocab_size:,})")
    print()

    # ---------- 2. Training ----------
    print("=" * 70)
    print(f"2. Training: {TRAIN_STEPS:,} rounds × {BATCH_SIZE * CONTEXT_LENGTH} questions")
    print("=" * 70)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    gen = torch.Generator().manual_seed(SEED)
    print(f"{'round':>7}  {'train loss':>10}  {'val loss':>9}")
    for step in range(TRAIN_STEPS + 1):
        if step % REPORT_EVERY == 0:
            print(f"{step:>7,}  {estimate_loss(model, train_data):>10.3f}  {estimate_loss(model, val_data):>9.3f}")
        if step == TRAIN_STEPS:
            break
        x, y = get_batch(train_data, CONTEXT_LENGTH, BATCH_SIZE, gen)
        loss = batch_loss(model, x, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print(f"Bigram (step 3) validation loss: {BIGRAM_VAL_LOSS}")
    print()

    # ---------- 3. Look inside ----------
    print("=" * 70)
    print("3. Look inside: where the last character looks before guessing")
    print("=" * 70)
    for phrase in LOOK_INSIDE:
        if phrase not in book:
            continue
        with torch.no_grad():
            scores = model(torch.tensor([encode(phrase, char_to_id)]))[0, -1]
        points = model.last_points[0, -1]
        chances = F.softmax(scores, dim=-1)
        looks = "  ".join(f"{show(ch)} {p:.0%}" for ch, p in zip(phrase, points.tolist()))
        top = torch.argsort(chances, descending=True)[:3].tolist()
        guesses = ", ".join(f"{show(id_to_char[i])} {chances[i].item():.0%}" for i in top)
        print(f"{phrase!r}")
        print(f"  looks at: {looks}")
        print(f"  guesses : {guesses}")
    print()

    # ---------- 4. Writing ----------
    print("=" * 70)
    print(f"4. The model writes {WRITE_LENGTH} characters")
    print("=" * 70)
    gen = torch.Generator().manual_seed(WRITE_SEED)
    print("".join(id_to_char[i] for i in write(model, char_to_id.get("\n", 0), WRITE_LENGTH, gen)))


if __name__ == "__main__":
    main()
