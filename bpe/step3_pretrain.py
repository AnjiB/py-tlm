"""BPE step 3: pretrain the same tiny GPT (common/model.py) on BPE pieces.

    uv run bpe/step3_pretrain.py                      # configs/luna-bpe.toml (run step 1 first)

Everything is the same as the character model's step 5 (4 blocks, 4 heads, vectors of 32,
dropout 0.1, 20,000 rounds of 32 chunks, learning rate 0.01, 64 seats), except that each
seat holds a BPE piece instead of one character, so there are 586 token embeddings and 586 output rows.

1. The text and the model.
2. Training, with the loss per piece AND per character (the fair number).
3. The fair comparison with the character model of configs/luna.toml, on the same held-back text.
4. Guesses: the next piece after a few phrases.
5. Writing: 120 pieces after "Alice was" and "Luna hop".
6. Saving to checkpoints/<run>/pretrained.pt (with the tokenizer inside).
"""

import time

import torch
import torch.nn.functional as F

from common.bpe import BPE
from common.config import BPE_CONFIG, DEFAULT_CONFIG, load_run, parser
from common.data import SEED, get_batch, load_book, split_books, split_books_text
from common.model import TinyGPT, batch_loss, count, load_checkpoint, save_checkpoint

BATCH_SIZE = 32
LEARNING_RATE = 0.01
EVAL_BATCHES = 200
REPORT_EVERY = 2000
WRITE_PIECES = 120
WRITE_SEED = 7
WRITE_STARTS = ["Alice was", "Luna hop"]
LOOK_INSIDE = ["Alice was", " said the", "the Mad", "said the Mock", "Nana", "said Celeste"]


@torch.no_grad()
def estimate_loss(model: TinyGPT, data: torch.Tensor) -> float:
    """Average loss per piece over many batches, with dropout off (the same as step 5)."""
    model.eval()
    gen = torch.Generator().manual_seed(0)
    total = 0.0
    for _ in range(EVAL_BATCHES):
        x, y = get_batch(data, model.context_length, BATCH_SIZE, gen)
        total += batch_loss(model, x, y).item()
    model.train()
    return total / EVAL_BATCHES


@torch.no_grad()
def write(model: TinyGPT, start: list[int], length: int, gen: torch.Generator) -> list[int]:
    model.eval()
    ids = list(start)
    for _ in range(length):
        scores = model(torch.tensor([ids[-model.context_length:]]))[0, -1]
        ids.append(torch.multinomial(F.softmax(scores, dim=-1), 1, generator=gen).item())
    return ids


def show(piece: str) -> str:
    return piece.replace(" ", "␣").replace("\n", "⏎")


def main() -> None:
    run = load_run(parser(__doc__.splitlines()[0], default=BPE_CONFIG).parse_args().config)
    bpe = BPE.load(run.bpe)
    books = [load_book(p) for p in run.books]
    train_data, val_data = split_books_text(books, bpe.encode)
    val_chars = len(bpe.decode(val_data.tolist()))
    per_char = len(val_data) / val_chars  # pieces per character of the held-back text

    print("=" * 70)
    print(f"1. Run {run.name}: {len(bpe)} pieces, context {run.context} pieces")
    print("=" * 70)
    torch.manual_seed(SEED)
    model = TinyGPT(len(bpe), run.context)
    print(f"  training     {len(train_data):>8,} pieces")
    print(f"  validation   {len(val_data):>8,} pieces = {val_chars:,} characters"
          f"  → {len(val_data):,} ÷ {val_chars:,} = {per_char:.4f} pieces per character")
    print(f"  model        {count(model):>8,} learned numbers")
    print("  Loss per character = loss per piece × pieces ÷ characters = loss per piece × "
          f"{per_char:.4f}\n")

    print("=" * 70)
    print(f"2. Training: {run.pretrain_rounds:,} rounds × {BATCH_SIZE * run.context:,} questions")
    print("=" * 70)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    gen = torch.Generator().manual_seed(SEED)
    start_time = time.time()
    print(f"{'round':>7}  {'train / piece':>13}  {'val / piece':>11}  {'gap':>5}  {'val / character':>15}  {'minutes':>7}")
    for step in range(run.pretrain_rounds + 1):
        if step % REPORT_EVERY == 0:
            tr, va = estimate_loss(model, train_data), estimate_loss(model, val_data)
            print(f"{step:>7,}  {tr:>13.3f}  {va:>11.3f}  {va - tr:>5.2f}  {va * per_char:>15.3f}"
                  f"  {(time.time() - start_time) / 60:>7.1f}", flush=True)
        if step == run.pretrain_rounds:
            break
        x, y = get_batch(train_data, run.context, BATCH_SIZE, gen)
        loss = batch_loss(model, x, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    bpe_val = estimate_loss(model, val_data)
    print()

    print("=" * 70)
    print("3. The fair comparison: the same held-back text, loss per character")
    print("=" * 70)
    char_run = load_run(DEFAULT_CONFIG)
    if char_run.pretrained.exists():
        char_model, saved = load_checkpoint(char_run.pretrained)
        char_to_id = saved["char_to_id"]
        _, char_val_data = split_books([load_book(p) for p in char_run.books], lambda t: [char_to_id[c] for c in t])
        char_val = estimate_loss(char_model, char_val_data)
        print(f"  character model ({char_run.name}, {count(char_model):,} numbers, sees 64 characters)")
        print(f"     {char_val:.3f} per character")
        print(f"  BPE model ({run.name}, {count(model):,} numbers, sees {run.context} pieces ≈ "
              f"{run.context / per_char:.0f} characters)")
        print(f"     {bpe_val:.3f} per piece × {per_char:.4f} = {bpe_val * per_char:.3f} per character")
        better = "BPE" if bpe_val * per_char < char_val else "character"
        print(f"  → lower is better: the {better} model")
    else:
        print(f"  (no {char_run.pretrained}: train the character model first to compare)")
    print()

    print("=" * 70)
    print("4. Guesses: the next piece")
    print("=" * 70)
    model.eval()
    for phrase in LOOK_INSIDE:
        with torch.no_grad():
            chances = F.softmax(model(torch.tensor([bpe.encode(phrase)]))[0, -1], dim=-1)
        top = torch.argsort(chances, descending=True)[:3].tolist()
        pieces = " | ".join(show(bpe.pieces[i]) for i in bpe.encode(phrase))
        guesses = ", ".join(f"{show(bpe.pieces[i])!r} {chances[i].item():.0%}" for i in top)
        print(f"  {phrase!r:<16} ({pieces}) → {guesses}")
    print()

    print("=" * 70)
    print(f"5. The model writes {WRITE_PIECES} pieces after each start")
    print("=" * 70)
    for start in WRITE_STARTS:
        gen = torch.Generator().manual_seed(WRITE_SEED)
        ids = write(model, bpe.encode(start), WRITE_PIECES, gen)
        print(bpe.decode(ids))
        print(f"  ({WRITE_PIECES} pieces = {len(bpe.decode(ids)) - len(start)} characters)\n")

    save_checkpoint(run.pretrained, model, bpe={"chars": bpe.chars, "merges": bpe.merges})
    print("=" * 70)
    print(f"6. Saved {run.pretrained.relative_to(run.folder.parents[1])}")
    print("=" * 70)


if __name__ == "__main__":
    main()
