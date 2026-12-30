# The BPE model (next)

> **Status: planned.** Nothing here is trained yet. This page is the plan; each step will get its script, its real output and its calculations, like the [character model](../character/README.md). Every term is in the [Glossary](../GLOSSARY.md).

## The question

The character model reads one letter at a time: `b e g i n n i n g` is 9 guesses. Real LLMs read **BPE tokens**, pieces like `begin` + `ning`. What changes when the same tiny GPT reads pieces instead of letters, and is it better?

What we already know from [Tokenization](../character/Tokenization.md), step 1 (on *Alice*, including its licence text):

| Tokenizer | Vocabulary | Book length (tokens) | "beginning" becomes |
|---|---:|---:|---|
| Character | 91 | 163,947 | b e g i n n i n g |
| BPE (500 merges, ours) | 578 | 58,220 | begin + ning |
| Word | 3,550 | 39,191 | beginning |

So with BPE the book is about **2.8 times shorter** (163,947 ÷ 58,220 = 2.82): the same 64 seats of context see almost 3 times more text.

## The plan

| Step | What | What we'll measure |
|---|---|---|
| 1 | **Train our own BPE** on Alice + Luna: count pairs, merge the most common, repeat; save the merges | the vocabulary for 250 / 500 / 1,000 merges; the first merges, by hand |
| 2 | **Dataset**: the books as BPE IDs; the same 90 / 10 split | book length in tokens, and characters per token |
| 3 | **Pretrain** the same TinyGPT (`common/model.py`), only the vocabulary changes | the loss, and a fair comparison with the character model (below) |
| 4 | **Fine-tune** on the same Luna questions | right answers on the same 196 / 49 questions |
| 5 | **RL** with the same 1-or-0 score | the same 98 RL questions |
| 6 | **Compare**: character vs BPE, stage by stage | one table and one chart, like the character model's |
| 7 | **Serve with vLLM**: export as GPT-2 with a real BPE `tokenizer.json` | vLLM = our own answers, all questions |

## The fair comparison: loss per character

The two losses can't be compared as they are. A BPE token is about 2.8 characters, so guessing it is harder, and its loss is higher even if the model is better. The fair number is the **loss per character**:

```
loss per character = (loss per token × number of tokens) ÷ number of characters
```

Both models' validation loss will be shown that way, on the same held-back text.

## What stays the same

The model (`common/model.py`), the Q&A format (`common/qa.py`), the run files (`configs/`), the training loops, and the vLLM export. Only the tokenizer changes. That way, every difference in the results comes from the tokens.
