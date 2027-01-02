"""Step 5: the tiny GPT, with every upgrade from step 4.7 in one model.

  A. token embedding + position embedding       (step 4.2, 4.3), now 64 seats   (4.7d longer context)
  B. 4 blocks, each one:                                       (4.7c stacking)
       rescale → 4 heads look back and borrow → add to vector     (4.7a heads, 4.7e layer norm)
       rescale → thinking layer                → add to vector     (4.7b, 4.7e)
  C. rescale → output layer (75 rows) → softmax → probabilities  (4.5)
  Dropout switches off 10% of the numbers in training rounds    (4.7f)

It reads the books of the run (configs/luna.toml: Alice + Luna). The last 10% of the
FIRST book is kept back for validation; every other book is read in full, because in
step 6 we ask questions about all of it.

    uv run character/step5_tiny_gpt.py                                   # configs/luna.toml
    uv run character/step5_tiny_gpt.py --config configs/luna-ctx128.toml # 128 characters, for vLLM

The model itself (heads, blocks, output layer) is in common/model.py, shared with the BPE model.
See character/README.md, step 5.

0. The text: the books, the vocabulary, training and validation.
1. The model: its parts and how many numbers each one has.
2. Training: 20,000 rounds (takes several minutes).
3. Guesses: what it thinks comes next after a few phrases.
4. Writing: the model writes text, starting from "Alice wa" and "Luna hop".
5. Saving: the trained model goes to checkpoints/<run>/pretrained.pt, for later steps.
"""

import time

import torch
import torch.nn.functional as F
from torch import nn

from common.config import Run, load_run, parser
from common.data import SEED, get_batch, load_book, split_books
from common.model import BLOCKS, TinyGPT, batch_loss, count, save_checkpoint
from step2_dataset import build_char_vocab, encode

BATCH_SIZE = 32         # chunks per round: 32 × 64 = 2,048 questions
LEARNING_RATE = 0.01    # how big each nudge is
EVAL_BATCHES = 200      # batches to average when we measure the loss
REPORT_EVERY = 2000     # print the losses every this many rounds
WRITE_LENGTH = 300      # characters to write in part 4
WRITE_SEED = 7          # fixed seed for the marble picks
WRITE_STARTS = ["Alice wa", "Luna hop"]           # used if the books contain them
LOOK_INSIDE = ["Alice wa", " said th", "the Hatt", "said the Mock ", "Nana Bunn", "said Celes"]


@torch.no_grad()
def estimate_loss(model: TinyGPT, data: torch.Tensor) -> float:
    """Average loss over many batches, with dropout off (model.eval())."""
    model.eval()
    gen = torch.Generator().manual_seed(0)
    total = 0.0
    for _ in range(EVAL_BATCHES):
        x, y = get_batch(data, model.context_length, BATCH_SIZE, gen)
        total += batch_loss(model, x, y).item()
    model.train()                                   # dropout back on for training
    return total / EVAL_BATCHES


@torch.no_grad()
def write(model: TinyGPT, start: list[int], length: int, gen: torch.Generator) -> list[int]:
    """Write `length` characters after `start`, reading the last 64 (the context) each time."""
    model.eval()
    text = list(start)
    for _ in range(length):
        scores = model(torch.tensor([text[-model.context_length:]]))[0, -1]
        chances = F.softmax(scores, dim=-1)
        text.append(torch.multinomial(chances, 1, generator=gen).item())
    return text


def show(ch: str) -> str:
    return {" ": "␣", "\n": "\\n"}.get(ch, ch)


def load_text(run: Run):
    """Read the run's books, build one vocabulary, and split.

    The vocabulary also takes every character of the run's Q&A files, so a question in
    step 6 or 7 never meets a character the model has no ID for.
    Returns char_to_id, id_to_char, train_data, val_data. Validation = the last 10% of the first book.
    """
    books = [load_book(p) for p in run.books]
    extra = [p.read_text(encoding="utf-8") for p in run.qa_files()]
    char_to_id, id_to_char = build_char_vocab("\n\n".join(books + extra))
    train_data, val_data = split_books(books, lambda text: encode(text, char_to_id))
    return char_to_id, id_to_char, train_data, val_data


def main() -> None:
    run = load_run(parser("Step 5: pretrain the tiny GPT on the run's books.").parse_args().config)
    char_to_id, id_to_char, train_data, val_data = load_text(run)
    vocab_size = len(char_to_id)
    first = run.books[0].name

    # ---------- 0. The text ----------
    print("=" * 70)
    print(f"0. The text ({run.config.name}: run {run.name!r}, context {run.context})")
    print("=" * 70)
    for p in run.books:
        print(f"  {p.name:<12} {len(load_book(p)):>8,} characters")
    print(f"  vocabulary   {vocab_size:>8} different characters")
    print(f"  training     {len(train_data):>8,}   (90% of {first} + all of the rest)")
    print(f"  validation   {len(val_data):>8,}   (the last 10% of {first})")
    print()

    # ---------- 1. The model ----------
    torch.manual_seed(SEED)
    model = TinyGPT(vocab_size, run.context)
    block = model.blocks[0]
    print("=" * 70)
    print("1. The model: its parts")
    print("=" * 70)
    parts = [
        ("token embeddings", model.token_table, 1),
        ("position embeddings", model.position_table, 1),
        ("per block: heads (q, k, v)", block.heads, BLOCKS),
        ("per block: projection", block.projection, BLOCKS),
        ("per block: thinking layer", block.thinking, BLOCKS),
        ("per block: 2 rescales", nn.ModuleList([block.rescale1, block.rescale2]), BLOCKS),
        ("final rescale", model.rescale_final, 1),
        ("output layer", model.output_layer, 1),
    ]
    for name, part, times in parts:
        each = count(part)
        note = f"× {times} blocks = {each * times:,}" if times > 1 else ""
        print(f"  {name:<28} {each:>6,} numbers   {note}")
    print(f"  {'Total':<28} {count(model):>6,} numbers")
    print()

    # ---------- 2. Training ----------
    print("=" * 70)
    print(f"2. Training: {run.pretrain_rounds:,} rounds × {BATCH_SIZE * run.context:,} questions")
    print("=" * 70)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    gen = torch.Generator().manual_seed(SEED)
    start_time = time.time()
    print(f"{'round':>7}  {'train loss':>10}  {'val loss':>9}  {'gap':>5}  {'minutes':>7}")
    for step in range(run.pretrain_rounds + 1):
        if step % REPORT_EVERY == 0:
            train_loss = estimate_loss(model, train_data)
            val_loss = estimate_loss(model, val_data)
            minutes = (time.time() - start_time) / 60
            print(f"{step:>7,}  {train_loss:>10.3f}  {val_loss:>9.3f}  {val_loss - train_loss:>5.2f}  {minutes:>7.1f}")
        if step == run.pretrain_rounds:
            break
        x, y = get_batch(train_data, run.context, BATCH_SIZE, gen)
        loss = batch_loss(model, x, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print()

    # ---------- 3. Guesses ----------
    print("=" * 70)
    print("3. Guesses: what comes next?")
    print("=" * 70)
    model.eval()
    for phrase in [p for p in LOOK_INSIDE if all(c in char_to_id for c in p)]:
        with torch.no_grad():
            scores = model(torch.tensor([encode(phrase, char_to_id)]))[0, -1]
        chances = F.softmax(scores, dim=-1)
        top = torch.argsort(chances, descending=True)[:3].tolist()
        guesses = ", ".join(f"{show(id_to_char[i])} {chances[i].item():.0%}" for i in top)
        print(f"  {phrase!r:<18} → {guesses}")
    print()

    # ---------- 4. Writing ----------
    print("=" * 70)
    print(f"4. The model writes {WRITE_LENGTH} characters after each start")
    print("=" * 70)
    book_text = "".join(load_book(p) for p in run.books)
    for start in [s for s in WRITE_STARTS if s in book_text] or [load_book(run.books[0])[:8]]:
        gen = torch.Generator().manual_seed(WRITE_SEED)
        ids = write(model, encode(start, char_to_id), WRITE_LENGTH, gen)
        print("".join(id_to_char[i] for i in ids))
        print()

    # ---------- 5. Saving ----------
    save_checkpoint(run.pretrained, model, char_to_id=char_to_id)
    print("=" * 70)
    print(f"5. Saved the trained model to {run.pretrained.relative_to(run.folder.parents[1])}")
    print("=" * 70)


if __name__ == "__main__":
    main()
