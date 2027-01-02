# py-tlm: a tiny language model, built from scratch

![Right answers after each stage](assets/stages.png)

## 1. Goal

Learn how a language model really works by **building a small one from scratch, on our own text**, and then taking it all the way to the same place real LLMs end up: **pretrained, fine-tuned, improved with RL, and served behind the OpenAI chat API**.

Everything is small enough to run on a laptop CPU, and everything is explained in plain words with **real numbers from real runs**: every table shows its calculation, from a 10 × 10 bigram worked out by hand to the loss of a 60,000-number GPT.

The end result answers questions about a children's story, *Luna and the Magic Garden*, from its own learned weights, with no search and no lookup (real answers from the RL model):

```
You:   who is luna
Model: A little white rabbit.

You:   What opens the secret gate?
Model: Stars and moons.

You:   How do fish swim?
Model: I only know about Luna and the Magic Garden.
```

## 2. How: the whole plan

| Stage | What happens | Where |
|---|---|---|
| **Character model** | text → characters → IDs → a GPT that guesses the next character | [`character/`](character/README.md) |
| 1. Tokenization | four tokenizers compared: characters, words, our own BPE, GPT-2's | [Tokenization](character/Tokenization.md) |
| 2. Dataset | the book as numbers, train / validation split, batches | step 2 |
| 3. Bigram | a 75 × 75 table learns "which character follows which" (and [the same at 10 × 10, every number by hand](character/Bigram-10x10.md); then [the same with two tables, a vector per letter and an output layer](character/Embedding-10x10.md); then [attention in plain words: the cat and "it"](character/Attention-in-words.md)) | step 3 |
| 4. Attention | look back at the whole chunk before guessing | step 4 |
| 5. **Pretraining** | the tiny GPT: 4 blocks, 4 heads, layer norm, dropout; reads *Alice* + *Luna* | step 5 |
| 6. **Fine-tuning (SFT)** | teach it the question → answer format; answer-only loss | step 6 |
| 7. **RL** | it writes its own answers, scores 1 or 0, and is nudged toward what scored | step 7 |
| **Serving** | rewrite it exactly as GPT-2, serve it with **vLLM** in Docker, OpenAI API | [`vllm/`](vllm/README.md) |
| **BPE model** | the same journey with sub-word tokens instead of characters | [`bpe/`](bpe/README.md) |

The result of the three training stages, on the same 343 Luna questions (the chart above, real output of `step7_compare.py`):

| | pretrained | fine-tuned (SFT) | RL |
|---|---|---|---|
| trained questions (196) | 0 | 175 | **186** |
| RL questions, new wordings (98) | 0 | 52 | **72** |
| held-back, never trained (49) | 0 | **24** | 23 |
| book loss (held-back *Alice* text, lower is better) | 1.575 | 1.586 | **1.543** |

![Pretraining loss](assets/pretraining-loss.png)

## 3. Prerequisites

| What | Why | Notes |
|---|---|---|
| [uv](https://docs.astral.sh/uv/) | runs everything; installs Python 3.13 and PyTorch for you | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| A computer with 8 GB RAM | training | CPU only, no GPU needed |
| About 1 GB of disk | Python + PyTorch (660 MB) | each trained model is 264 KB |
| Time | step 5: about 11 min, step 6: 5 min, step 7: 15 min | on a laptop CPU; slower machines take longer |
| [Docker](https://docs.docker.com/get-docker/) | only for serving with vLLM | 4 GB of memory for Docker, 6 GB of disk: see [minimum hardware](vllm/README.md#minimum-hardware) |

No maths beyond school: every term is in the [Glossary](GLOSSARY.md).

## 4. Quick start

```bash
git clone https://github.com/AnjiB/py-tlm.git && cd py-tlm
uv sync                                    # Python + PyTorch + common/

uv run character/step5_tiny_gpt.py         # pretrain on Alice + Luna   → checkpoints/luna/pretrained.pt
uv run character/step6_finetune.py         # fine-tune on Luna questions → checkpoints/luna/finetuned.pt
uv run character/step7_rl.py               # RL                          → checkpoints/luna/rl.pt
uv run character/step7_compare.py          # the three stages side by side (the chart above)
uv run character/step6_chat.py --rl        # ask it your own questions
```

Each script prints what it does, part by part, with real numbers. Steps 1–4 (`step1_tokenizers.py` … `step4_attention.py`) take seconds and build up to step 5; see the [character model guide](character/README.md).

## 5. The character model, in detail

**[character/README.md](character/README.md)**: steps 1 to 7, each with the algorithm, the script, its real output, and every calculation: how text becomes IDs, how the loss is calculated (softmax → log(probability) → average), how one nudge changes the weights (gradients, AdamW), what attention and layer norm do, why fine-tuning uses an answer-only loss, and how RL's advantage works.

Start with **[the bigram at 10 × 10](character/Bigram-10x10.md)**: the whole model shrunk to 10 letters, so every table fits on screen: random grid → quiz questions → softmax → loss → one nudge by hand → 5,000 nudges. Then **[two tables at 10 × 10](character/Embedding-10x10.md)**: the same example with a vector for each letter and an output layer of 10 rows, the step from the bigram to attention. Then **[attention in plain words](character/Attention-in-words.md)**: "the cat sat on the mat and it ___", how "it" looks back to "cat" with a question (query), labels (keys) and messages (values).

## 6. The BPE model

**[bpe/README.md](bpe/README.md)**: the next stage, the same model with BPE tokens (pieces like `the` and `ing`) instead of characters, compared number for number with the character model.

## 7. Deploy to vLLM and ask questions

**[vllm/README.md](vllm/README.md)**: why vLLM can't load our model as it is, how it's rewritten *exactly* as GPT-2, the chat template, temperature, the minimum hardware, and the check (vLLM gives our own answers on 343/343 questions). In short:

```bash
# 1. train a 128-character model (vLLM needs question + answer to fit in the context)
C=configs/luna-ctx128.toml
uv run character/step5_tiny_gpt.py --config $C
uv run character/step6_finetune.py --config $C
uv run character/step7_rl.py --config $C

# 2. export it as Hugging Face GPT-2           → hf_models/luna-ctx128/rl/
uv run --with safetensors --with numpy vllm/export_hf.py --config $C

# 3. build and start vLLM (Docker, CPU), on http://localhost:8010
docker compose -f vllm/compose.yaml up -d --build

# 4. ask it, with the official OpenAI client (or any OpenAI app)
uv run --with openai vllm/client.py "who is luna"
```

Or with curl, the standard `/v1/chat/completions` request:

```bash
curl http://localhost:8010/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "tinygpt", "messages": [{"role": "user", "content": "Who is Luna?"}],
  "stop": ["\n\n"], "temperature": 0}'
```

## Use your own files

A **run** is one small file in [`configs/`](configs/): which books to read, which questions to learn. Copy [`configs/luna.toml`](configs/luna.toml):

```toml
name = "mybook"                          # models go to checkpoints/mybook/ (and hf_models/mybook/)
context = 128                            # characters it sees at once; 128+ if you want to serve it
books = ["data/mybook.txt"]              # pretraining text; the last 10% of the FIRST book is held back
qa_train = "data/mybook_qa.txt"          # fine-tuning: questions + right answers
qa_test = "data/mybook_qa_test.txt"      # held back: other wordings, only to check it
rl = "data/mybook_qa_rl.txt"             # optional, for step 7: more wordings, answers only for scoring
```

**Books** are plain `.txt` files (UTF-8), as many as you like. **Question files** look like this, every example 3 lines, the answer on one line:

```
Question: Who is Luna?
Answer: A little white rabbit.

Question: What opens the secret gate?
Answer: Stars and moons.
```

Then the same steps, with `--config`:

```bash
uv run character/step5_tiny_gpt.py --config configs/mybook.toml
uv run character/step6_finetune.py --config configs/mybook.toml
uv run character/step7_rl.py --config configs/mybook.toml            # if you have an rl file
uv run character/step6_chat.py --config configs/mybook.toml --rl     # --rl only after step 7
```

Then serve it: [vllm/README.md, 8.9](vllm/README.md#89-serve-your-own-model).

Tips, all from these runs (the details are in the character guide):

- **Ask each fact several ways.** Fine-tuning learns the *words* of a question: a wording it never saw is much harder (24 of 49 held-back questions right, against 175 of 196 trained ones).
- **Write questions the way you'll ask them**: a capital first letter and a `?`. The chat tidies yours the same way (`who is luna` → `Who is Luna?`).
- **The vocabulary is fixed after step 5.** It is built from the books *and* the question files. Change any of them, and run step 5 again (the later steps check this and tell you).
- **Add an "I don't know" answer** for questions outside your text, as the Luna files do (`I only know about Luna and the Magic Garden.`).
- **Watch the validation loss.** The default rounds suit about 170,000 characters of text. With much less, the validation loss stops falling while the training loss keeps going down: it is learning the text by heart, so use fewer rounds (`pretrain_rounds = 10000`).

## Layout

```
py-tlm/
├── README.md            this page
├── GLOSSARY.md          every term in plain words
├── character/           the character-level model: steps 1–7 + the detailed guide
├── bpe/                 the BPE model (next)
├── vllm/                export to GPT-2, Dockerfile, compose.yaml, OpenAI client
├── common/              shared code: the model, data, Q&A format, run configs
├── configs/             one file per run: luna, luna-ctx128, alice
├── data/                the books and question files
├── assets/              the charts on this page
├── checkpoints/         trained models (made by the scripts, not in git)
└── hf_models/           exported models for vLLM (made by export_hf.py, not in git)
```
