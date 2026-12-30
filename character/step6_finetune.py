"""Step 6: fine-tuning. Teach the trained tiny GPT (step 5) to answer questions.

Post-training, see character/README.md, "Step 6: Fine-tuning".

    uv run character/step6_finetune.py                                   # configs/luna.toml
    uv run character/step6_finetune.py --config configs/luna-ctx128.toml

The model and the training loop are the same as step 5. What changes:
  - it starts from the trained model in checkpoints/<run>/pretrained.pt, not from random numbers
  - it practises on the run's qa_train file, e.g. data/luna_qa.txt (Question: … / Answer: … / blank line)
  - the loss only counts the ANSWER characters, not the question characters  (6.3)
  - every round also includes a little book text, so it doesn't forget the book (6.3)
  - dropout is off: it has to recall exact answers                            (6.3)

1. Before: how the step-5 model answers (it doesn't).
2. Fine-tuning: 6,000 rounds; answer loss, book loss and questions answered right.
3. After: the held-back questions (never trained on), right or wrong.
4. Saving: checkpoints/<run>/finetuned.pt, for chat() in 6.4.
"""

import time

import torch
import torch.nn.functional as F

from common.config import load_run, parser
from common.data import SEED, get_batch
from common.model import (
    TinyGPT,
    batch_loss,
    dropout_off,
    load_checkpoint,
    save_checkpoint,
)
from common.qa import END, START, prompt, read_pairs
from step2_dataset import encode
from step5_tiny_gpt import load_text

LEARNING_RATE = 0.003   # step 5 used 0.01
QA_CHUNKS = 32          # question/answer chunks per round
BOOK_CHUNKS = 8         # book chunks per round, so it doesn't forget the book
EVAL_BATCHES = 100
REPORT_EVERY = 1000
SHOW_EXTRA = ["Who is Luna?", "What is an atom?", "Who is Alice?"]


def answer_mask(text: str) -> torch.Tensor:
    """True for every character that belongs to an answer (including its blank line).

    Only those characters count in the loss: the question is given, the model
    shouldn't spend its effort guessing it.
    """
    mask = torch.zeros(len(text), dtype=torch.bool)
    i = 0
    while (j := text.find("\n" + START, i)) >= 0:
        first = j + 1 + len(START)
        last = text.find(END, first) + len(END)
        mask[first:last] = True
        i = last
    return mask


def masked_batch(data: torch.Tensor, mask: torch.Tensor, chunks: int, gen: torch.Generator, context: int):
    """Like get_batch, plus `keep`: which answers (targets) count in the loss."""
    starts = torch.randint(len(data) - context, (chunks,), generator=gen)
    x = torch.stack([data[s : s + context] for s in starts])
    y = torch.stack([data[s + 1 : s + context + 1] for s in starts])
    keep = torch.stack([mask[s + 1 : s + context + 1] for s in starts])
    return x, y, keep


@torch.no_grad()
def answer_loss(model: TinyGPT, data: torch.Tensor, mask: torch.Tensor) -> float:
    """Average loss on answer characters only."""
    model.eval()
    gen = torch.Generator().manual_seed(0)
    total = 0.0
    for _ in range(EVAL_BATCHES):
        x, y, keep = masked_batch(data, mask, 32, gen, model.context_length)
        total += F.cross_entropy(model(x)[keep], y[keep]).item()
    return total / EVAL_BATCHES


@torch.no_grad()
def book_loss(model: TinyGPT, data: torch.Tensor) -> float:
    model.eval()
    gen = torch.Generator().manual_seed(0)
    total = sum(batch_loss(model, *get_batch(data, model.context_length, 32, gen)).item() for _ in range(EVAL_BATCHES))
    return total / EVAL_BATCHES


@torch.no_grad()
def answer(model: TinyGPT, question: str, char_to_id: dict[str, int], id_to_char: dict[int, str], limit: int = 80) -> str:
    """Write an answer: always pick the MOST likely next character (no marbles),
    and stop at the blank line."""
    model.eval()
    ids = encode(prompt(question), char_to_id)
    out = ""
    for _ in range(limit):
        scores = model(torch.tensor([ids[-model.context_length:]]))[0, -1]
        next_id = scores.argmax().item()
        ids.append(next_id)
        out += id_to_char[next_id]
        if out.endswith(END):
            break
    return out.strip()


def count_right(model, pairs, char_to_id, id_to_char) -> int:
    return sum(answer(model, q, char_to_id, id_to_char) == a for q, a in pairs)


def main() -> None:
    run = load_run(parser("Step 6: fine-tune the pretrained model on the run's questions.").parse_args().config)
    run.need("qa_train", "qa_test")
    model, saved = load_checkpoint(run.pretrained)
    char_to_id = saved["char_to_id"]
    id_to_char = {i: ch for ch, i in char_to_id.items()}
    dropout_off(model)                      # fine-tuning recalls exact answers

    qa_train_text = run.qa_train.read_text(encoding="utf-8")
    qa_test_text = run.qa_test.read_text(encoding="utf-8")
    qa_train, qa_test = (torch.tensor(encode(t, char_to_id)) for t in (qa_train_text, qa_test_text))
    train_mask, test_mask = answer_mask(qa_train_text), answer_mask(qa_test_text)
    train_pairs, test_pairs = read_pairs(qa_train_text), read_pairs(qa_test_text)
    book_char_to_id, _, book_train, book_val = load_text(run)               # the same text as step 5
    assert book_char_to_id == char_to_id, "the run's files changed since step 5: run step 5 again"
    rounds = run.finetune_rounds
    count_right_at = {0, rounds // 3, 2 * rounds // 3, rounds}       # slow, so only sometimes

    # ---------- 1. Before ----------
    print("=" * 70)
    print("1. Before fine-tuning: the step-5 model")
    print("=" * 70)
    print(f"  {len(train_pairs)} training examples, {len(test_pairs)} held back")
    print(f"  answer characters: {int(train_mask.sum()):,} of {len(qa_train_text):,} (only these count in the loss)")
    for q in SHOW_EXTRA:
        print(f"  {q!r:<22} → {answer(model, q, char_to_id, id_to_char)[:60]!r}")
    print()

    # ---------- 2. Fine-tuning ----------
    print("=" * 70)
    print(f"2. Fine-tuning: {rounds:,} rounds × ({QA_CHUNKS} Q&A + {BOOK_CHUNKS} book chunks)")
    print("=" * 70)
    torch.manual_seed(SEED)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    gen = torch.Generator().manual_seed(SEED)
    start_time = time.time()
    print(f"{'round':>6}  {'answer loss':>11}  {'held-back':>9}  {'book loss':>9}  {'right':>7}  {'held-back':>9}  {'min':>4}")
    for step in range(rounds + 1):
        if step % REPORT_EVERY == 0:
            right = right_test = ""
            if step in count_right_at:
                right = f"{count_right(model, train_pairs, char_to_id, id_to_char)}/{len(train_pairs)}"
                right_test = f"{count_right(model, test_pairs, char_to_id, id_to_char)}/{len(test_pairs)}"
            print(
                f"{step:>6,}  {answer_loss(model, qa_train, train_mask):>11.3f}  "
                f"{answer_loss(model, qa_test, test_mask):>9.3f}  {book_loss(model, book_val):>9.3f}  "
                f"{right:>7}  {right_test:>9}  {(time.time() - start_time) / 60:>4.1f}"
            )
        if step == rounds:
            break
        model.train()
        x, y, keep = masked_batch(qa_train, train_mask, QA_CHUNKS, gen, run.context)
        loss = F.cross_entropy(model(x)[keep], y[keep])                      # answers only
        bx, by = get_batch(book_train, run.context, BOOK_CHUNKS, gen)
        loss = loss + batch_loss(model, bx, by)                              # + a little book
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print()

    # ---------- 3. After ----------
    print("=" * 70)
    print("3. After: the held-back questions (never trained on)")
    print("=" * 70)
    for q, want in test_pairs:
        got = answer(model, q, char_to_id, id_to_char)
        mark = "✓" if got == want else "✗"
        print(f"  {mark} {q:<42} → {got}" + ("" if got == want else f"   (want: {want})"))
    print()
    for q in SHOW_EXTRA:
        print(f"  {q!r:<22} → {answer(model, q, char_to_id, id_to_char)!r}")
    print()

    # ---------- 4. Saving ----------
    save_checkpoint(run.finetuned, model, char_to_id=char_to_id)
    print("=" * 70)
    print(f"4. Saved the fine-tuned model to {run.finetuned.relative_to(run.folder.parents[1])}")
    print("=" * 70)


if __name__ == "__main__":
    main()
