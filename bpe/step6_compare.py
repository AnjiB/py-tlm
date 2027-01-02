"""BPE step 6: the character model and the BPE model, side by side, at every stage.

    uv run bpe/step6_compare.py                       # configs/luna.toml vs configs/luna-bpe.toml
    uv run --with matplotlib bpe/step6_compare.py --chart assets/character-vs-bpe.png

Every number is measured again from the saved checkpoints (pretrained, fine-tuned, RL of both runs):
  1. the size of each model;
  2. right answers (exact match, best guess) on the trained, RL and held-back questions;
  3. book loss per character on the held-back Alice text: how much of the book each stage keeps.
With --chart, it also draws the right answers as one chart.
"""

import argparse
from pathlib import Path

import torch

from common.bpe import BPE
from common.config import BPE_CONFIG, DEFAULT_CONFIG, ROOT, load_run
from common.data import get_batch, load_book, split_books, split_books_text
from common.model import TinyGPT, batch_loss, count, load_checkpoint
from common.qa import END, prompt, read_pairs_file
from step4_finetune import answer as bpe_answer

STAGES = [("pretrained", "pretrained"), ("fine-tuned", "finetuned"), ("RL", "rl_model")]
EVAL_BATCHES = 200


@torch.no_grad()
def char_answer(model: TinyGPT, question: str, char_to_id: dict[str, int], id_to_char: dict[int, str],
                limit: int = 80) -> str:
    """The character model's best-guess answer, as in character/step6_finetune.py."""
    model.eval()
    ids = [char_to_id[c] for c in prompt(question)]
    out = ""
    for _ in range(limit):
        next_id = model(torch.tensor([ids[-model.context_length:]]))[0, -1].argmax().item()
        ids.append(next_id)
        out += id_to_char[next_id]
        if out.endswith(END):
            break
    return out.strip()


@torch.no_grad()
def val_loss(model: TinyGPT, data: torch.Tensor) -> float:
    """Average loss per token on the held-back text (the same batches for every model)."""
    model.eval()
    gen = torch.Generator().manual_seed(0)
    return sum(batch_loss(model, *get_batch(data, model.context_length, 32, gen)).item()
               for _ in range(EVAL_BATCHES)) / EVAL_BATCHES


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--chart", help="also save a chart of the right answers to this .png")
    args = p.parse_args()

    char_run, bpe_run = load_run(DEFAULT_CONFIG), load_run(BPE_CONFIG)
    sets = [("trained", read_pairs_file(char_run.qa_train)), ("RL", read_pairs_file(char_run.rl)),
            ("held-back", read_pairs_file(char_run.qa_test))]
    books = [load_book(f) for f in char_run.books]

    results: dict[str, dict[str, dict[str, int | float]]] = {"character": {}, "BPE": {}}
    sizes = {}
    for name, run in [("character", char_run), ("BPE", bpe_run)]:
        for stage, attr in STAGES:
            model, saved = load_checkpoint(getattr(run, attr))
            sizes[name] = count(model)
            if name == "character":
                c2i = saved["char_to_id"]
                i2c = {i: c for c, i in c2i.items()}
                _, val = split_books(books, lambda t, c2i=c2i: [c2i[c] for c in t])
                ask = lambda q, m=model, c2i=c2i, i2c=i2c: char_answer(m, q, c2i, i2c)
                per_char = 1.0                                     # one token = one character
            else:
                bpe = BPE(saved["bpe"]["chars"], saved["bpe"]["merges"])
                _, val = split_books_text(books, bpe.encode)
                ask = lambda q, m=model, bpe=bpe: bpe_answer(m, bpe, q)
                per_char = len(val) / len(bpe.decode(val.tolist()))  # pieces per character
            row: dict[str, int | float] = {s: sum(ask(q) == a for q, a in pairs) for s, pairs in sets}
            row["loss"] = val_loss(model, val) * per_char
            results[name][stage] = row
            print(f"  measured {name:<9} {stage:<10}", flush=True)

    print("\n1. The models")
    for name, run in [("character", char_run), ("BPE", bpe_run)]:
        print(f"   {name:<9} {sizes[name]:>7,} parameters   (run {run.name}, context {run.context} tokens)")

    print("\n2. Right answers (exact match, best guess)")
    header = "".join(f"{s + f' /{len(pairs)}':>16}" for s, pairs in sets)
    print(f"   {'stage':<11}{'model':<10}{header}")
    for stage, _ in STAGES:
        for name in ("character", "BPE"):
            r = results[name][stage]
            print(f"   {stage:<11}{name:<10}" + "".join(f"{r[s]:>16}" for s, _ in sets))

    print("\n3. Book loss per character, held-back Alice text (lower = remembers the book better)")
    for stage, _ in STAGES:
        c, b = results["character"][stage]["loss"], results["BPE"][stage]["loss"]
        print(f"   {stage:<11} character {c:.3f}   BPE {b:.3f}")

    if args.chart:
        draw(results, sets, Path(args.chart))


def draw(results, sets, path: Path) -> None:
    """Three panels (trained, RL, held-back questions), the stages along the bottom, two bars each."""
    import matplotlib.pyplot as plt

    colors = {"character": "#257de0", "BPE": "#f47230"}
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6), sharey=True)
    for ax, (label, pairs) in zip(axes, sets, strict=True):
        xs = range(len(STAGES))
        for k, name in enumerate(("character", "BPE")):
            values = [100 * results[name][s][label] / len(pairs) for s, _ in STAGES]
            bars = ax.bar([x + (k - 0.5) * 0.38 for x in xs], values, width=0.36, color=colors[name],
                          label=f"{name} model", edgecolor="white", linewidth=2)
            for bar, (s, _) in zip(bars, STAGES, strict=True):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, str(results[name][s][label]),
                        ha="center", va="bottom", fontsize=10, color="#1f2937")
        ax.set_title(f"{label} questions ({len(pairs)})", fontsize=12, color="#111827")
        ax.set_xticks(list(xs), [s for s, _ in STAGES])
        ax.set_ylim(0, 108)
        ax.grid(axis="y", color="#e5e7eb")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("exact right answers (%)")
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("Character model vs BPE model: right answers after each stage", fontsize=14, fontweight="bold")
    fig.tight_layout()
    path = path if path.is_absolute() else ROOT / path
    fig.savefig(path, dpi=150, facecolor="white")
    print(f"\nSaved the chart to {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
