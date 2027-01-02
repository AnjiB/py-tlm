"""A run = which books and Q&A files to train on, and where its models go.

A run is described by a small TOML file in configs/ (copy configs/luna.toml to use your own files):

    name = "luna"                                    # models go to checkpoints/luna/
    context = 64                                     # characters the model can see at once
    books = ["data/alice.txt", "data/luna.txt"]      # pretraining text; the last 10% of the FIRST is held back
    qa_train = "data/luna_qa.txt"                    # fine-tuning questions + answers
    qa_test = "data/luna_qa_test.txt"                # held back, only to check
    rl = "data/luna_qa_rl.txt"                       # RL questions (the answers are only for scoring)

Optional: pretrain_rounds (20000), finetune_rounds (6000), rl_rounds (300); for BPE runs, merges (500).
Paths are relative to the repository folder.
"""

import argparse
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CONFIGS = ROOT / "configs"
CHECKPOINTS = ROOT / "checkpoints"
HF_MODELS = ROOT / "hf_models"
DEFAULT_CONFIG = CONFIGS / "luna.toml"
BPE_CONFIG = CONFIGS / "luna-bpe.toml"      # the default for the bpe/ steps


@dataclass
class Run:
    name: str
    context: int
    books: list[Path]
    qa_train: Path | None = None
    qa_test: Path | None = None
    rl: Path | None = None
    pretrain_rounds: int = 20_000
    finetune_rounds: int = 6_000
    rl_rounds: int = 300
    merges: int = 500                 # BPE runs only: how many merges the tokenizer learns
    config: Path = field(default=DEFAULT_CONFIG)

    @property
    def folder(self) -> Path:
        return CHECKPOINTS / self.name

    @property
    def bpe(self) -> Path:
        """The BPE tokenizer of this run (bpe/ steps only)."""
        return self.folder / "bpe.json"

    @property
    def pretrained(self) -> Path:
        return self.folder / "pretrained.pt"

    @property
    def finetuned(self) -> Path:
        return self.folder / "finetuned.pt"

    @property
    def rl_model(self) -> Path:
        return self.folder / "rl.pt"

    def qa_files(self) -> list[Path]:
        """Every Q&A file of the run (train, test, RL), for the vocabulary and the name list."""
        return [p for p in (self.qa_train, self.qa_test, self.rl) if p is not None]

    def need(self, *keys: str) -> None:
        """Stop with a clear message if the config lacks a file this step needs."""
        missing = [k for k in keys if getattr(self, k) is None]
        if missing:
            raise SystemExit(f"{self.config.name} has no {', '.join(missing)}: add it to use this step")


def load_run(path: Path | str = DEFAULT_CONFIG) -> Run:
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = ROOT / path
    raw = tomllib.loads(path.read_text(encoding="utf-8"))

    def file(key: str) -> Path | None:
        value = raw.get(key)
        return None if value is None else (ROOT / value).resolve()

    run = Run(
        name=raw["name"],
        context=int(raw.get("context", 64)),
        books=[(ROOT / b).resolve() for b in raw["books"]],
        qa_train=file("qa_train"),
        qa_test=file("qa_test"),
        rl=file("rl"),
        pretrain_rounds=int(raw.get("pretrain_rounds", 20_000)),
        finetune_rounds=int(raw.get("finetune_rounds", 6_000)),
        rl_rounds=int(raw.get("rl_rounds", 300)),
        merges=int(raw.get("merges", 500)),
        config=path,
    )
    for p in [*run.books, *run.qa_files()]:
        if not p.exists():
            raise SystemExit(f"{path.name}: file not found: {p}")
    return run


def parser(description: str, default: Path = DEFAULT_CONFIG) -> argparse.ArgumentParser:
    """An argument parser with --config, the one option every step takes."""
    p = argparse.ArgumentParser(description=description)
    default_name = str(default.relative_to(ROOT))
    p.add_argument("--config", default=default_name,
                   help=f"the run: books, Q&A files, context (default: {default_name})")
    return p
