"""BPE step 4: fine-tuning. Teach the pretrained BPE model (step 3) to answer questions.

    uv run bpe/step4_finetune.py                      # configs/luna-bpe.toml (run step 3 first)

The same recipe as the character model's step 6: start from the pretrained model, practise
on the run's qa_train file, count the loss on the ANSWER pieces only, add a little book
text every round, dropout off, learning rate 0.003, 6,000 rounds of 32 Q&A + 8 book chunks.

One BPE detail: in the training text the space after "Answer:" belongs to the answer's first
piece (" A", " In", " Three"). So the prompt ends at "Answer:" (no space), the model writes
" A little white rabbit." and the space is stripped. Ending the prompt with a lone space would
show the model a piece it never saw in that place.

1. Before: the pretrained model doesn't answer.
2. Fine-tuning, with questions answered right (exact match, best guess).
3. After: the held-back questions.
4. Saving: checkpoints/<run>/finetuned.pt.
"""

import time

import torch
import torch.nn.functional as F

from common.bpe import BPE
from common.config import BPE_CONFIG, load_run, parser
from common.data import SEED, get_batch, load_book, split_books_text
from common.model import (
    TinyGPT,
    batch_loss,
    dropout_off,
    load_checkpoint,
    save_checkpoint,
)
from common.qa import END, read_pairs

LEARNING_RATE = 0.003
QA_CHUNKS = 32
BOOK_CHUNKS = 8
EVAL_BATCHES = 100
REPORT_EVERY = 1000
ANSWER_PREFIX = "Answer:"  # the prompt ends here; the answer's first piece brings its own space
SHOW_EXTRA = ["Who is Luna?", "What is an atom?", "Who is Alice?"]


def bpe_prompt(question: str) -> str:
    return f"Question: {question}\n{ANSWER_PREFIX}"


def encode_with_mask(bpe: BPE, text: str) -> tuple[torch.Tensor, torch.Tensor]:
    """The Q&A text as piece IDs, and True for every piece that belongs to an answer.

    A piece is part of the answer if it starts at or after the space following "Answer:",
    up to and including the blank line that ends the answer.
    """
    in_answer = torch.zeros(len(text), dtype=torch.bool)
    i = 0
    while (j := text.find("\n" + ANSWER_PREFIX, i)) >= 0:
        first = j + 1 + len(ANSWER_PREFIX)           # the space before the answer
        last = text.find(END, first) + len(END)
        in_answer[first:last] = True
        i = last
    ids = bpe.encode(text)
    mask, pos = [], 0
    for piece_id in ids:
        mask.append(bool(in_answer[pos]))
        pos += len(bpe.pieces[piece_id])
    return torch.tensor(ids), torch.tensor(mask)


def masked_batch(data, mask, chunks, gen, context):
    starts = torch.randint(len(data) - context, (chunks,), generator=gen)
    x = torch.stack([data[s : s + context] for s in starts])
    y = torch.stack([data[s + 1 : s + context + 1] for s in starts])
    keep = torch.stack([mask[s + 1 : s + context + 1] for s in starts])
    return x, y, keep


@torch.no_grad()
def answer_loss(model: TinyGPT, data, mask) -> float:
    model.eval()
    gen = torch.Generator().manual_seed(0)
    total = 0.0
    for _ in range(EVAL_BATCHES):
        x, y, keep = masked_batch(data, mask, 32, gen, model.context_length)
        total += F.cross_entropy(model(x)[keep], y[keep]).item()
    return total / EVAL_BATCHES


@torch.no_grad()
def book_loss(model: TinyGPT, data) -> float:
    model.eval()
    gen = torch.Generator().manual_seed(0)
    return sum(batch_loss(model, *get_batch(data, model.context_length, 32, gen)).item()
               for _ in range(EVAL_BATCHES)) / EVAL_BATCHES


@torch.no_grad()
def answer(model: TinyGPT, bpe: BPE, question: str, limit: int = 40) -> str:
    """Best guess, piece by piece, until the blank line."""
    model.eval()
    ids = bpe.encode(bpe_prompt(question))
    out = ""
    for _ in range(limit):
        next_id = model(torch.tensor([ids[-model.context_length:]]))[0, -1].argmax().item()
        ids.append(next_id)
        out += bpe.pieces[next_id]
        if END in out:
            out = out[: out.index(END)]
            break
    return out.strip()


def count_right(model, bpe, pairs) -> int:
    return sum(answer(model, bpe, q) == a for q, a in pairs)


def main() -> None:
    run = load_run(parser(__doc__.splitlines()[0], default=BPE_CONFIG).parse_args().config)
    run.need("qa_train", "qa_test")
    model, saved = load_checkpoint(run.pretrained)
    bpe = BPE(saved["bpe"]["chars"], saved["bpe"]["merges"])
    dropout_off(model)

    qa_train_text = run.qa_train.read_text(encoding="utf-8")
    qa_test_text = run.qa_test.read_text(encoding="utf-8")
    qa_train, train_mask = encode_with_mask(bpe, qa_train_text)
    qa_test, test_mask = encode_with_mask(bpe, qa_test_text)
    train_pairs, test_pairs = read_pairs(qa_train_text), read_pairs(qa_test_text)
    book_train, book_val = split_books_text([load_book(p) for p in run.books], bpe.encode)
    rounds = run.finetune_rounds
    count_right_at = {0, rounds // 3, 2 * rounds // 3, rounds}

    print("=" * 70)
    print("1. Before fine-tuning: the pretrained BPE model")
    print("=" * 70)
    print(f"  {len(train_pairs)} training examples, {len(test_pairs)} held back")
    print(f"  answer pieces: {int(train_mask.sum()):,} of {len(qa_train):,} pieces (only these count in the loss)")
    example = bpe.encode(qa_train_text[: qa_train_text.index(END) + len(END)])
    marks = train_mask[: len(example)].tolist()
    print("  first example, [answer pieces] in brackets:")
    print("   " + " ".join(f"[{bpe.pieces[i]!r}]" if m else repr(bpe.pieces[i]) for i, m in zip(example, marks, strict=True)))
    for q in SHOW_EXTRA:
        print(f"  {q!r:<22} → {answer(model, bpe, q)[:60]!r}")
    print()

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
                right = f"{count_right(model, bpe, train_pairs)}/{len(train_pairs)}"
                right_test = f"{count_right(model, bpe, test_pairs)}/{len(test_pairs)}"
            print(f"{step:>6,}  {answer_loss(model, qa_train, train_mask):>11.3f}  "
                  f"{answer_loss(model, qa_test, test_mask):>9.3f}  {book_loss(model, book_val):>9.3f}  "
                  f"{right:>7}  {right_test:>9}  {(time.time() - start_time) / 60:>4.1f}", flush=True)
        if step == rounds:
            break
        model.train()
        x, y, keep = masked_batch(qa_train, train_mask, QA_CHUNKS, gen, run.context)
        loss = F.cross_entropy(model(x)[keep], y[keep])
        bx, by = get_batch(book_train, run.context, BOOK_CHUNKS, gen)
        loss = loss + batch_loss(model, bx, by)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print()

    print("=" * 70)
    print("3. After: the held-back questions (never trained on)")
    print("=" * 70)
    for q, want in test_pairs:
        got = answer(model, bpe, q)
        mark = "✓" if got == want else "✗"
        print(f"  {mark} {q:<42} → {got}" + ("" if got == want else f"   (want: {want})"))
    print()
    for q in SHOW_EXTRA:
        print(f"  {q!r:<22} → {answer(model, bpe, q)!r}")
    print()

    save_checkpoint(run.finetuned, model, bpe=saved["bpe"])
    print("=" * 70)
    print(f"4. Saved {run.finetuned.relative_to(run.folder.parents[1])}")
    print("=" * 70)


if __name__ == "__main__":
    main()
