"""Step 7.4: pretraining vs fine-tuning vs RL, side by side on the same questions.

Post-training, see character/README.md, "7.4".

    uv run character/step7_compare.py                                   # configs/luna.toml
    uv run character/step7_compare.py --config configs/luna-ctx128.toml

Loads the run's three saved models (same vocabulary, same numbers, different values):
  pretrained   checkpoints/<run>/pretrained.pt   step 5: read the books, never saw a question
  fine-tuned   checkpoints/<run>/finetuned.pt    step 6: copied the right answers
  RL           checkpoints/<run>/rl.pt           step 7: practised the RL questions, scored 1 or 0

1. Right answers (best guess) on the three question sets, and the book loss.
2. How each RL question moved from fine-tuned to RL (stayed right, fixed, broke, stayed wrong).
3. The same questions, all three answers.
4. One question, character by character: the probability each model gives the right answer.
"""

import math

import torch
import torch.nn.functional as F

from common.config import load_run, parser
from common.model import load_checkpoint
from common.qa import END, prompt, read_pairs_file
from step2_dataset import encode
from step5_tiny_gpt import load_text
from step6_finetune import answer, book_loss

SHOW = [                                     # Luna questions; another run shows its own first ones
    "What color is the secret gate?",
    "What do the Comfort Flowers do?",
    "How many squirrels were there?",
    "How do trees grow?",
    "How do Comfort Flowers help?",
    "How many squirrels were crying?",
]
EXPLAIN = "What color is the secret gate?"


@torch.no_grad()
def char_chances(model, question, right, char_to_id):
    """The probability the model gives each character of the right answer (+ the blank line),
    each one predicted from the question and the right characters before it."""
    start = encode(prompt(question), char_to_id)
    ids = start + encode(right + END, char_to_id)
    rows = []
    for t in range(len(start), len(ids)):
        probs = F.softmax(model(torch.tensor([ids[max(0, t - model.context_length) : t]]))[0, -1], dim=-1)
        rows.append((probs[ids[t]].item(), probs.argmax().item() == ids[t]))
    return rows


def main() -> None:
    run = load_run(parser("Step 7.4: pretrained vs fine-tuned vs RL on the same questions.").parse_args().config)
    run.need("qa_train", "qa_test", "rl")
    models, char_to_id = {}, None
    for name, path in {"pretrained": run.pretrained, "fine-tuned": run.finetuned, "RL": run.rl_model}.items():
        models[name], saved = load_checkpoint(path)
        assert char_to_id is None or saved["char_to_id"] == char_to_id, f"{path.name} has a different vocabulary"
        char_to_id = saved["char_to_id"]
    id_to_char = {i: ch for ch, i in char_to_id.items()}
    sets = {
        "trained (step 6)": read_pairs_file(run.qa_train),
        "RL practice (step 7)": read_pairs_file(run.rl),
        "held-back (never trained)": read_pairs_file(run.qa_test),
    }
    _, _, _, book_val = load_text(run)
    every = {q for pairs in sets.values() for q, _ in pairs}
    show = [q for q in SHOW if q in every] or [pairs[0][0] for pairs in sets.values()]
    explain = EXPLAIN if EXPLAIN in every else show[0]

    # ---------- 1. Right answers ----------
    print("=" * 70)
    print("1. Right answers (best guess, exact match)")
    print("=" * 70)
    answers = {m: {s: [answer(model, q, char_to_id, id_to_char) for q, _ in pairs] for s, pairs in sets.items()}
               for m, model in models.items()}
    print(f"{'question set':28}" + "".join(f"{m:>14}" for m in models))
    for s, pairs in sets.items():
        cells = [f"{sum(a == r for a, (_, r) in zip(answers[m][s], pairs))}/{len(pairs)}" for m in models]
        print(f"{s:28}" + "".join(f"{c:>14}" for c in cells))
    print(f"{'book loss (held back)':28}" + "".join(f"{book_loss(model, book_val):>14.3f}" for model in models.values()))

    # ---------- 2. RL questions: fine-tuned → RL ----------
    print("\n" + "=" * 70)
    print(f"2. The {len(sets['RL practice (step 7)'])} RL questions: fine-tuned → RL")
    print("=" * 70)
    s = "RL practice (step 7)"
    moves = {"✓ → ✓ stayed right": [], "✗ → ✓ fixed": [], "✓ → ✗ broke": [], "✗ → ✗ stayed wrong": []}
    for (q, r), a_ft, a_rl in zip(sets[s], answers["fine-tuned"][s], answers["RL"][s]):
        key = {(True, True): 0, (False, True): 1, (True, False): 2, (False, False): 3}[(a_ft == r, a_rl == r)]
        moves[list(moves)[key]].append(q)
    for k, qs in moves.items():
        print(f"  {k:22} {len(qs):3}")

    # ---------- 3. The same questions ----------
    print("\n" + "=" * 70)
    print("3. The same questions, three models")
    print("=" * 70)
    right = {q: r for pairs in sets.values() for q, r in pairs}
    where = {q: s for s, pairs in sets.items() for q, _ in pairs}
    for q in show:
        print(f"\nQ: {q}   [{where[q]}]")
        print(f"   {'right answer':12} {right[q]}")
        for m, model in models.items():
            a = answer(model, q, char_to_id, id_to_char)
            print(f"   {m:12} {a!r:60} {'✓' if a == right[q] else '✗'}")

    # ---------- 4. One question, character by character ----------
    print("\n" + "=" * 70)
    print(f"4. {explain!r}: probability of each right character")
    print("=" * 70)
    r = right[explain]
    chars = [repr(c) for c in r] + ["'\\n'", "'\\n'"]
    table = {m: char_chances(model, explain, r, char_to_id) for m, model in models.items()}
    print(f"{'char':6}" + "".join(f"{m:>20}" for m in models))
    for i, c in enumerate(chars):
        print(f"{c:6}" + "".join(f"{table[m][i][0]:>17.4f} {'✓' if table[m][i][1] else '✗'} " for m in models))
    for m in models:
        logs = [math.log(p) for p, _ in table[m]]
        avg = sum(logs) / len(logs)
        print(f"{m:12} sum of log(probability) {sum(logs):8.3f} ÷ {len(logs)} = {avg:7.3f}"
              f"   e^{avg:.3f} = {math.exp(avg):.4f}   top pick every time: {all(ok for _, ok in table[m])}")


if __name__ == "__main__":
    main()
