"""BPE step 5: RL with checkable answers, on BPE pieces.

    uv run bpe/step5_rl.py                      # configs/luna-bpe.toml (run step 4 first)

The same recipe as the character model's step 7: start from the fine-tuned model; every round
pick 8 RL questions, write 8 tries for each by pulling marbles, score each try 1 (exactly right)
or 0, advantage = score − the group's average, loss = −average(advantage × average log(probability)
of the try's pieces) + the usual loss on 8 book chunks; learning rate 0.0003, 300 rounds.

What changes: a try is pieces, up to 25 (about 60 characters, the character model's limit).
It is right if it reaches the blank line and the text before it is exactly the right answer.

1. Before: one question, 8 tries, scores and advantages.
2. RL, with right answers (best guess) on the RL, held-back and trained questions.
3. After: what changed on the RL questions, and the held-back questions.
4. Saving: checkpoints/<run>/rl.pt
"""

import time

import torch
import torch.nn.functional as F

from common.bpe import BPE
from common.config import BPE_CONFIG, load_run, parser
from common.data import SEED, get_batch, load_book, split_books_text
from common.model import batch_loss, dropout_off, load_checkpoint, save_checkpoint
from common.qa import END, read_pairs_file
from step4_finetune import answer, book_loss, bpe_prompt

LEARNING_RATE = 0.0003
QUESTIONS = 8
TRIES = 8
MAX_PIECES = 25
BOOK_CHUNKS = 8
REPORT_EVERY = 50
SHOW = "What color is the secret gate?"


def write_tries(model, bpe: BPE, question: str, gen: torch.Generator) -> tuple[list[int], list[list[int]]]:
    """TRIES answers to one question, pulling marbles, as piece IDs. Each stops at the blank line."""
    start = bpe.encode(bpe_prompt(question))
    rows = torch.tensor([start] * TRIES)
    pieces: list[list[int]] = [[] for _ in range(TRIES)]
    done = [False] * TRIES
    with torch.no_grad():
        for _ in range(MAX_PIECES):
            chances = F.softmax(model(rows[:, -model.context_length:])[:, -1], dim=-1)
            next_ids = torch.multinomial(chances, 1, generator=gen)
            rows = torch.cat([rows, next_ids], dim=1)
            for i in range(TRIES):
                if not done[i]:
                    pieces[i].append(next_ids[i, 0].item())
                    done[i] = END in bpe.decode(pieces[i])
            if all(done):
                break
    return start, pieces


def text_of(bpe: BPE, piece_ids: list[int]) -> str:
    return bpe.decode(piece_ids)


def score(text: str, right: str) -> float:
    """1 if the try reached the blank line and the text before it is exactly the right answer."""
    return 1.0 if END in text and text[: text.index(END)].strip() == right else 0.0


def average_log_chances(model, tries: list[tuple[list[int], list[int]]]) -> torch.Tensor:
    """Each try's average log(probability) of its pieces, WITH gradients, each piece predicted
    from (at most) the 64 pieces before it, exactly as when it was written."""
    windows: dict[int, list] = {}
    for k, (start, piece_ids) in enumerate(tries):
        ids = start + piece_ids
        for t in range(len(start), len(ids)):
            w = ids[max(0, t - model.context_length) : t]
            windows.setdefault(len(w), []).append((w, ids[t], k))
    per_try: list[list[torch.Tensor]] = [[] for _ in tries]
    for group in windows.values():
        x = torch.tensor([w for w, _, _ in group])
        targets = torch.tensor([c for _, c, _ in group])
        log_chances = F.log_softmax(model(x)[:, -1], dim=-1)[torch.arange(len(group)), targets]
        for (_, _, k), lc in zip(group, log_chances, strict=True):
            per_try[k].append(lc)
    return torch.stack([torch.stack(lcs).mean() for lcs in per_try])


def count_right(model, bpe, pairs) -> int:
    return sum(answer(model, bpe, q) == a for q, a in pairs)


def main() -> None:
    run = load_run(parser(__doc__.splitlines()[0], default=BPE_CONFIG).parse_args().config)
    run.need("qa_train", "qa_test", "rl")
    model, saved = load_checkpoint(run.finetuned)
    bpe = BPE(saved["bpe"]["chars"], saved["bpe"]["merges"])
    dropout_off(model)
    model.eval()

    rl_pairs, test_pairs, train_pairs = (read_pairs_file(p) for p in (run.rl, run.qa_test, run.qa_train))
    book_train, book_val = split_books_text([load_book(p) for p in run.books], bpe.encode)
    right_answer = dict(rl_pairs)
    show = SHOW if SHOW in right_answer else rl_pairs[0][0]
    gen = torch.Generator().manual_seed(SEED)
    torch.manual_seed(SEED)
    rounds = run.rl_rounds

    print("=" * 70)
    print(f"1. Before RL: {TRIES} tries for one question")
    print("=" * 70)
    _, tries = write_tries(model, bpe, show, gen)
    texts = [text_of(bpe, t) for t in tries]
    scores = [score(t, right_answer[show]) for t in texts]
    avg = sum(scores) / TRIES
    print(f"  {show!r}   right answer: {right_answer[show]!r}")
    for t, p, s in zip(texts, tries, scores, strict=True):
        print(f"  score {s:.0f}   advantage {s:.0f} − {avg:.3f} = {s - avg:+.3f}   {len(p):>2} pieces  {t.strip()[:50]!r}")
    print(f"  average = {' + '.join(f'{s:.0f}' for s in scores)} = {sum(scores):.0f} ÷ {TRIES} = {avg:.3f}")
    print()

    print("=" * 70)
    print(f"2. RL: {rounds} rounds × {QUESTIONS} questions × {TRIES} tries (+ {BOOK_CHUNKS} book chunks)")
    print("=" * 70)
    before = {q: answer(model, bpe, q) for q, _ in rl_pairs}
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    start_time = time.time()
    round_scores: list[float] = []
    print(f"{'round':>6}  {'RL qs':>7}  {'held-back':>9}  {'trained':>7}  {'book loss':>9}  {'avg try score':>13}  {'min':>4}")
    for rnd in range(rounds + 1):
        if rnd % REPORT_EVERY == 0:
            model.eval()
            recent = f"{sum(round_scores) / len(round_scores):.2f}" if round_scores else ""
            print(f"{rnd:>6}  {count_right(model, bpe, rl_pairs):>3}/{len(rl_pairs)}  "
                  f"{count_right(model, bpe, test_pairs):>6}/{len(test_pairs)}  "
                  f"{count_right(model, bpe, train_pairs):>3}/{len(train_pairs)}  "
                  f"{book_loss(model, book_val):>9.3f}  {recent:>13}  {(time.time() - start_time) / 60:>4.1f}", flush=True)
            round_scores = []
        if rnd == rounds:
            break
        picks = torch.randint(len(rl_pairs), (QUESTIONS,), generator=gen).tolist()
        chosen, advantages = [], []
        for i in picks:
            question, right = rl_pairs[i]
            start, tries = write_tries(model, bpe, question, gen)
            scores = torch.tensor([score(text_of(bpe, t), right) for t in tries])
            round_scores.append(scores.mean().item())
            for t, adv in zip(tries, scores - scores.mean(), strict=True):
                if adv != 0:
                    chosen.append((start, t))
                    advantages.append(adv)
        loss = torch.tensor(0.0)
        if chosen:
            loss = -(torch.stack(advantages) * average_log_chances(model, chosen)).sum() / (QUESTIONS * TRIES)
        bx, by = get_batch(book_train, run.context, BOOK_CHUNKS, gen)
        loss = loss + batch_loss(model, bx, by)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print()

    model.eval()
    print("=" * 70)
    print("3. After: what changed on the RL questions")
    print("=" * 70)
    for q, want in rl_pairs:
        now = answer(model, bpe, q)
        if (before[q] == want) != (now == want):
            print(f"  {'fixed ' if now == want else 'broken'} {q:<44} {before[q]!r} → {now!r}")
    print()
    print("Held-back questions (never used in RL):")
    for q, want in test_pairs:
        got = answer(model, bpe, q)
        print(f"  {'✓' if got == want else '✗'} {q:<44} → {got}")
    print()

    save_checkpoint(run.rl_model, model, bpe=saved["bpe"])
    print("=" * 70)
    print(f"4. Saved {run.rl_model.relative_to(run.folder.parents[1])}")
    print("=" * 70)


if __name__ == "__main__":
    main()
