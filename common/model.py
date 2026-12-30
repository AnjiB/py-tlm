"""The tiny GPT: ID card + seat card → 4 blocks → rescale → judges.

Built step by step in character/README.md (steps 4 and 5). The same model works for any
tokenizer: it only needs the vocabulary size (how many judges) and the context length
(how many seat cards).

  A. ID card + seat card                       (4.2, 4.3)
  B. 4 blocks, each one:                       (4.7c stacking)
       rescale → 4 heads look back and borrow → add to card     (4.7a heads, 4.7e layer norm)
       rescale → thinking layer                → add to card     (4.7b, 4.7e)
  C. rescale → judges (one per token) → scores                   (4.5)
  Dropout switches off 10% of the numbers in training rounds    (4.7f)
"""

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

D = 32                  # numbers on each card
HEADS = 4               # attentions per block: each brings back D ÷ HEADS = 8 numbers
BLOCKS = 4              # rooms the cards walk through
THINK = 4 * D           # detectors in each thinking layer (128)
DROPOUT = 0.1           # share of numbers switched off in each training round


class Head(nn.Module):
    """One attention: question, label, message, each D → 8 numbers (4.4, 4.7a)."""

    def __init__(self) -> None:
        super().__init__()
        size = D // HEADS
        self.drop = nn.Dropout(DROPOUT)
        self.question = nn.Linear(D, size, bias=False)
        self.label = nn.Linear(D, size, bias=False)
        self.message = nn.Linear(D, size, bias=False)

    def forward(self, cards: torch.Tensor) -> torch.Tensor:
        seats = cards.shape[1]
        q, k, v = self.question(cards), self.label(cards), self.message(cards)
        match = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
        allowed = torch.tril(torch.ones(seats, seats)) == 1      # look back only
        match = match.masked_fill(~allowed, float("-inf"))
        points = self.drop(F.softmax(match, dim=-1))              # dropout on the points (4.7f)
        return points @ v                                         # (batch, seats, 8)


class Block(nn.Module):
    """One room: rescale → heads → add, then rescale → thinking → add (4.7c)."""

    def __init__(self) -> None:
        super().__init__()
        self.rescale1 = nn.LayerNorm(D)                            # 4.7e
        self.rescale2 = nn.LayerNorm(D)
        self.heads = nn.ModuleList([Head() for _ in range(HEADS)])
        self.projection = nn.Linear(D, D)                          # blend the 4 reports (4.7a)
        self.thinking = nn.Sequential(                             # 4.7b
            nn.Linear(D, THINK),       # spread out: 32 → 128 detectors
            nn.ReLU(),                 # switch off the negatives
            nn.Linear(THINK, D),       # squeeze back: 128 → 32
            nn.Dropout(DROPOUT),
        )
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, cards: torch.Tensor) -> torch.Tensor:
        readable = self.rescale1(cards)
        reports = torch.cat([head(readable) for head in self.heads], dim=-1)   # 4 × 8 → 32
        cards = cards + self.drop(self.projection(reports))
        return cards + self.thinking(self.rescale2(cards))


class TinyGPT(nn.Module):
    """ID card + seat card → BLOCKS rooms → rescale → judges."""

    def __init__(self, vocab_size: int, context_length: int = 64) -> None:
        super().__init__()
        self.context_length = context_length
        self.token_table = nn.Embedding(vocab_size, D)
        self.position_table = nn.Embedding(context_length, D)
        self.blocks = nn.ModuleList([Block() for _ in range(BLOCKS)])
        self.rescale_final = nn.LayerNorm(D)
        self.judges = nn.Linear(D, vocab_size)
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """ids: (batch, seats) → scores: (batch, seats, vocab_size)."""
        seats = ids.shape[1]
        cards = self.drop(self.token_table(ids) + self.position_table(torch.arange(seats)))
        for block in self.blocks:
            cards = block(cards)
        return self.judges(self.rescale_final(cards))


def batch_loss(model: TinyGPT, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """The loss: −log(chance of the right next token), averaged over every seat."""
    scores = model(x)
    return F.cross_entropy(scores.view(-1, scores.shape[-1]), y.view(-1))


def count(module: nn.Module) -> int:
    """How many numbers (weights) a part of the model has."""
    return sum(p.numel() for p in module.parameters())


def dropout_off(model: nn.Module) -> None:
    """Fine-tuning and RL recall exact answers, so no numbers are switched off."""
    for part in model.modules():
        if isinstance(part, nn.Dropout):
            part.p = 0.0


def save_checkpoint(path: Path, model: TinyGPT, **extra) -> None:
    """The weights + whatever the tokenizer needs to be rebuilt (e.g. char_to_id)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "context": model.context_length, **extra}, path)


def load_checkpoint(path: Path) -> tuple[TinyGPT, dict]:
    """→ (model in eval mode, the saved dict). The sizes come from the saved weights."""
    if not path.exists():
        raise SystemExit(f"{path} not found: train it first (see character/README.md, Run it)")
    saved = torch.load(path)
    weights = saved["model"]
    vocab_size, context = weights["judges.weight"].shape[0], weights["position_table.weight"].shape[0]
    model = TinyGPT(vocab_size, context)
    model.load_state_dict(weights)
    model.eval()
    return model, saved
