"""Step 7: RL (reinforcement learning) with checkable answers.

Post-training, see character/README.md, "Step 7".

    uv run character/step7_rl.py                                   # configs/luna.toml
    uv run character/step7_rl.py --config configs/luna-ctx128.toml

Starts from the fine-tuned model (step 6). The model is never shown an answer:
every round it writes its own answers (tries), a score-checker gives each one 1 (exactly
right) or 0, and the model is nudged toward the tries that beat their group's average.

Every round:
  1. pick 8 RL questions; the model writes 8 tries for each, pulling marbles
  2. score every try: 1 if it is exactly the right answer, 0 if not
  3. advantage = score − the average score of that question's 8 tries
  4. loss = −average(advantage × average log(probability) of the try's characters)
     (+ the usual loss on 8 book chunks, so it doesn't forget the book)
  5. backward + optimizer step, with a small nudge size

1. Before: one question, 8 tries, scores and advantages.
2. RL: 300 rounds (rl_rounds); right answers (best guess) on the RL, held-back and trained questions.
3. After: what changed on the RL questions, and the held-back questions.
4. Saving: checkpoints/<run>/rl.pt
"""

import time

import torch
import torch.nn.functional as F

from common.config import load_run, parser
from common.data import SEED, get_batch
from common.model import batch_loss, dropout_off, load_checkpoint, save_checkpoint
from common.qa import END, prompt, read_pairs_file
from step2_dataset import encode
from step5_tiny_gpt import load_text
from step6_finetune import answer, book_loss

LEARNING_RATE = 0.0003  # 10× smaller than fine-tuning: a big nudge wipes out other answers (7.2)
QUESTIONS = 8           # questions per round
TRIES = 8               # tries per question (the group size)
MAX_CHARS = 60          # a try stops at the blank line, or after this many characters
BOOK_CHUNKS = 8
REPORT_EVERY = 50
SHOW = "What color is the secret gate?"   # part 1 shows its tries (or the first RL question)


def write_tries(model, question, char_to_id, id_to_char, gen):
    """The model writes TRIES answers to one question, pulling marbles. No gradients: fast."""
    start = encode(prompt(question), char_to_id)
    rows = torch.tensor([start] * TRIES)          # same prompt, so same length: one batch
    texts, done = [""] * TRIES, [False] * TRIES
    with torch.no_grad():
        for _ in range(MAX_CHARS):
            chances = F.softmax(model(rows[:, -model.context_length:])[:, -1], dim=-1)
            next_ids = torch.multinomial(chances, 1, generator=gen)
            rows = torch.cat([rows, next_ids], dim=1)
            for i in range(TRIES):
                if not done[i]:
                    texts[i] += id_to_char[next_ids[i, 0].item()]
                    done[i] = texts[i].endswith(END)
            if all(done):
                break
    return start, texts


def score(text: str, right: str) -> float:
    """The score-checker: 1 if the try is exactly the right answer (and stopped), else 0."""
    return 1.0 if text == right + END else 0.0


def average_log_chances(model, tries, char_to_id):
    """For each (prompt, text) try: the average log(probability) of its characters, WITH gradients.

    Each character is predicted from (at most) the 64 characters before it, exactly as
    when it was written. All windows of the same length, from all tries, run as one batch.
    """
    windows = {}                                     # window length → [(window, next char, try number)]
    for k, (start, text) in enumerate(tries):
        ids = start + [char_to_id[c] for c in text]
        for t in range(len(start), len(ids)):
            w = ids[max(0, t - model.context_length) : t]
            windows.setdefault(len(w), []).append((w, ids[t], k))
    per_try = [[] for _ in tries]
    for group in windows.values():
        x = torch.tensor([w for w, _, _ in group])
        targets = torch.tensor([c for _, c, _ in group])
        log_chances = F.log_softmax(model(x)[:, -1], dim=-1)[torch.arange(len(group)), targets]
        for (_, _, k), lc in zip(group, log_chances):
            per_try[k].append(lc)
    return torch.stack([torch.stack(lcs).mean() for lcs in per_try])


def count_right(model, pairs, char_to_id, id_to_char) -> int:
    return sum(answer(model, q, char_to_id, id_to_char) == a for q, a in pairs)


def main() -> None:
    run = load_run(parser("Step 7: RL on the run's RL questions, scored 1 or 0.").parse_args().config)
    run.need("qa_train", "qa_test", "rl")
    model, saved = load_checkpoint(run.finetuned)
    char_to_id = saved["char_to_id"]
    id_to_char = {i: ch for ch, i in char_to_id.items()}
    dropout_off(model)                      # as in fine-tuning
    model.eval()

    rl_pairs = read_pairs_file(run.rl)
    test_pairs = read_pairs_file(run.qa_test)
    train_pairs = read_pairs_file(run.qa_train)
    book_char_to_id, _, book_train, book_val = load_text(run)
    assert book_char_to_id == char_to_id, "the run's files changed since step 5: run steps 5 and 6 again"
    right_answer = dict(rl_pairs)
    show = SHOW if SHOW in right_answer else rl_pairs[0][0]
    gen = torch.Generator().manual_seed(SEED)
    torch.manual_seed(SEED)
    rounds = run.rl_rounds

    # ---------- 1. Before ----------
    print("=" * 70)
    print(f"1. Before RL: {TRIES} tries for one question")
    print("=" * 70)
    _, texts = write_tries(model, show, char_to_id, id_to_char, gen)
    scores = [score(t, right_answer[show]) for t in texts]
    avg = sum(scores) / TRIES
    print(f"  {show!r}   right answer: {right_answer[show]!r}")
    for t, s in zip(texts, scores):
        print(f"  score {s:.0f}   advantage {s:.0f} − {avg:.3f} = {s - avg:+.3f}   {t.strip()[:50]!r}")
    print(f"  average = {' + '.join(f'{s:.0f}' for s in scores)} = {sum(scores):.0f} ÷ {TRIES} = {avg:.3f}")
    print()

    # ---------- 2. RL ----------
    print("=" * 70)
    print(f"2. RL: {rounds} rounds × {QUESTIONS} questions × {TRIES} tries (+ {BOOK_CHUNKS} book chunks)")
    print("=" * 70)
    before = {q: answer(model, q, char_to_id, id_to_char) for q, _ in rl_pairs}
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    start_time = time.time()
    round_scores = []
    print(f"{'round':>6}  {'RL qs':>7}  {'held-back':>9}  {'trained':>7}  {'book loss':>9}  {'avg try score':>13}  {'min':>4}")
    for rnd in range(rounds + 1):
        if rnd % REPORT_EVERY == 0:
            model.eval()
            recent = f"{sum(round_scores) / len(round_scores):.2f}" if round_scores else ""
            print(
                f"{rnd:>6}  {count_right(model, rl_pairs, char_to_id, id_to_char):>3}/{len(rl_pairs)}  "
                f"{count_right(model, test_pairs, char_to_id, id_to_char):>6}/{len(test_pairs)}  "
                f"{count_right(model, train_pairs, char_to_id, id_to_char):>3}/{len(train_pairs)}  "
                f"{book_loss(model, book_val):>9.3f}  {recent:>13}  {(time.time() - start_time) / 60:>4.1f}",
                flush=True,
            )
            round_scores = []
        if rnd == rounds:
            break
        picks = torch.randint(len(rl_pairs), (QUESTIONS,), generator=gen).tolist()
        tries, advantages = [], []
        for i in picks:
            question, right = rl_pairs[i]
            start, texts = write_tries(model, question, char_to_id, id_to_char, gen)        # 1. write
            scores = torch.tensor([score(t, right) for t in texts])             # 2. score
            round_scores.append(scores.mean().item())
            for t, adv in zip(texts, scores - scores.mean()):                   # 3. advantage
                if adv != 0:                                                    # 0: no push, skip
                    tries.append((start, t))
                    advantages.append(adv)
        loss = torch.tensor(0.0)
        if tries:
            log_chances = average_log_chances(model, tries, char_to_id)
            loss = -(torch.stack(advantages) * log_chances).sum() / (QUESTIONS * TRIES)
        bx, by = get_batch(book_train, run.context, BOOK_CHUNKS, gen)
        loss = loss + batch_loss(model, bx, by)                                 # 4. + a little book
        optimizer.zero_grad()
        loss.backward()                                                         # 5. nudge
        optimizer.step()
    print()

    # ---------- 3. After ----------
    model.eval()
    print("=" * 70)
    print("3. After: what changed on the RL questions")
    print("=" * 70)
    for q, want in rl_pairs:
        now = answer(model, q, char_to_id, id_to_char)
        if (before[q] == want) != (now == want):
            mark = "fixed " if now == want else "broken"
            print(f"  {mark} {q:<44} {before[q]!r} → {now!r}")
    print()
    print("Held-back questions (never used in RL):")
    for q, want in test_pairs:
        got = answer(model, q, char_to_id, id_to_char)
        print(f"  {'✓' if got == want else '✗'} {q:<44} → {got}")
    print()

    # ---------- 4. Saving ----------
    save_checkpoint(run.rl_model, model, char_to_id=char_to_id)
    print("=" * 70)
    print(f"4. Saved the RL model to {run.rl_model.relative_to(run.folder.parents[1])}")
    print("=" * 70)


if __name__ == "__main__":
    main()
