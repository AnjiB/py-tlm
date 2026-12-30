# Step 8: Serving the tiny GPT with vLLM, behind the OpenAI chat API

> Comes after the [character model](../character/README.md), Step 7. Every term is in the [Glossary](../GLOSSARY.md).

**Goal:** run our own model in **vLLM**, the server many companies use for real LLMs, and talk to it through the **standard OpenAI API** (`POST /v1/chat/completions`), so any OpenAI app or library can use it.

**Result (real run):** vLLM 0.36.0 on the Mac (CPU, in Docker) serves the RL model. On all 343 Luna questions it writes **exactly the same answers** as our own `answer()` (343/343).

| Step | What | File |
|---|---|---|
| 8.1 | The walls: why vLLM can't load our model as it is | |
| 8.2 | Rewrite TinyGPT, exactly, as a Hugging Face GPT-2 | [`export_hf.py`](export_hf.py) |
| 8.3 | The tokenizer and the chat template | (inside the export) |
| 8.4 | Run vLLM in Docker, and the minimum hardware | [`Dockerfile`](Dockerfile), [`compose.yaml`](compose.yaml) |
| 8.5 | Ask it: curl and the OpenAI client | [`client.py`](client.py) |
| 8.6 | The 64-character wall, and a 128-character model | [`configs/luna-ctx128.toml`](../configs/luna-ctx128.toml) |
| 8.7 | The check: vLLM vs our own model, all 343 questions | |
| 8.8 | Temperature: what it does, real numbers and real tries | |
| 8.9 | Serve your own model | |

---

## 8.1 The walls

vLLM is built for big Hugging Face models on GPUs. Ours is tiny, home-made, character-level. Each wall, what we found in vLLM's own code (inside the image), and the way around:

| # | Wall | Real? | Way around |
|---|---|---|---|
| 1 | No Mac version: PyPI has only Linux files (`manylinux … aarch64 / x86_64`) | yes | the official **`vllm/vllm-openai-cpu:v0.36.0-arm64`** Docker image (Linux on your M4 Max, CPU only) |
| 2 | vLLM only runs model types it has code for (GPT-2, Llama, …), not our `TinyGPT` | yes | write our numbers in **GPT-2's shape** (8.2). vLLM's GPT-2 allows an untied output layer and `relu`. |
| 3 | Our 86 judges have a **bias**; vLLM's GPT-2 output layer has none | yes | a constant **1** after the last LayerNorm; the bias becomes its weight (8.2, trick 3) |
| 4 | Head size 8: vLLM's CPU attention supports only `[32, 64, 80, 96, 112, 128, …]` | yes | pad every head to 32 with zeros (8.2, tricks 1 and 2) |
| 5 | No "end" token: our answers end with a blank line, `\n\n`, 2 characters | yes | the request sends `"stop": ["\n\n"]` (vLLM has no server-side default stop) |
| 6 | **64-character memory**: vLLM can't slide the window like our `answer()` does | yes, the big one | train a 128-character version (8.6) |
| + | Docker's disk was full (1.6 GB free of 58.4 GB) | met on the way | `docker builder prune` freed 19.66 GB of old build cache |
| + | Docker's shared memory is 64 MB; vLLM needs 160 MB | met on the way | `--shm-size 1g` |

---

## 8.2 The same model, in GPT-2's shape (`export_hf.py`)

GPT-2 and our TinyGPT are the same kind of machine: ID card + seat card → blocks (LayerNorm → attention → add, LayerNorm → thinking → add) → final LayerNorm → judges. Three things don't fit, and each has an **exact** fix: the answers don't change at all.

### Trick 1: heads of 8 → heads of 32, padded with zeros

Zeros add nothing to a dot product. A small example with 2 real numbers padded to 4:

| | Real numbers | Padded |
|---|---|---|
| question | [a, b] | [a, b, 0, 0] |
| label | [c, d] | [c, d, 0, 0] |
| match (dot product) | a·c + b·d | a·c + b·d + 0·0 + 0·0 = **a·c + b·d** |

But GPT-2 divides the match by √(head size): √32 instead of our √8. So we multiply the **question weights by 2**:

| | Ours | GPT-2, question × 2 |
|---|---|---|
| match | (q·k) ÷ √8 | (2q·k) ÷ √32 = (2q·k) ÷ (2 × √8) = **(q·k) ÷ √8** |

(√32 = √(4 × 8) = 2 × √8.) The message is padded too, so each head brings back its 8 real numbers plus 24 zeros, and the projection reads only the 8 real ones.

### Trick 2: cards of 32 → cards of 128, the extra 96 = the average

GPT-2 needs **card size = heads × head size = 4 × 32 = 128**. But LayerNorm looks at the *whole* card: if the 96 extra numbers held anything, its average and spread would change. So **the 96 extra numbers always hold the average of the real 32**:

- **Average:** unchanged. Adding numbers that equal the average doesn't move the average.
- **Spread:** the extra 96 sit exactly at the average (distance 0), so the total squared distance is the same but is divided by 128 instead of 32: variance over 128 = variance over 32 × 32 ÷ 128 = **¼**.

A small example, 2 real numbers [1, 3] and 2 extra ones holding their average, 2:

| | Card | Average | Variance | (x − average) ÷ √variance |
|---|---|---|---|---|
| real only | [1, 3] | (1 + 3) ÷ 2 = 2 | ((1−2)² + (3−2)²) ÷ 2 = 2 ÷ 2 = 1 | [−1 ÷ 1, 1 ÷ 1] = [−1, 1] |
| with 2 extra | [1, 3, 2, 2] | (1 + 3 + 2 + 2) ÷ 4 = 2 | (1 + 1 + 0 + 0) ÷ 4 = 0.5 | [−1 ÷ 0.707, 1 ÷ 0.707, 0, 0] = [−1.414, 1.414, 0, 0] |

Every real number came out √(4 ÷ 2) = 1.414× bigger. In ours, 32 real of 128: √(128 ÷ 32) = √4 = **2× bigger**. So:

| LayerNorm setting | Ours | GPT-2 version | Why |
|---|---|---|---|
| scale (weight) | γ | γ ÷ 2 | undo the 2× |
| epsilon (the tiny number added to the variance) | 0.00001 | 0.00001 ÷ 4 = 0.0000025 | (var + ε) ÷ 4 = var ÷ 4 + ε ÷ 4 exactly |
| shift (bias), real numbers | β | β | unchanged |
| the 96 extra outputs | | (average − average) × scale + shift = 0 | they carry nothing |

To keep "extra = average" true all the way through, everything that **adds** to the card also adds its own average to the 96 extra numbers: the ID card, the seat card, the attention projection and the thinking layer's output. The average of a sum is the sum of the averages, so it stays exact.

### Trick 3: the judges' bias becomes a weight

Each judge's score is `card · judge weights + bias`. GPT-2's output layer has no bias. After the **final** LayerNorm, extra number #33 gets shift = 1, so it is always **1**, and the judge's bias goes in as its weight:

| | Ours | GPT-2 version |
|---|---|---|
| judge j's score | w_j · card + b_j | [w_j, b_j, 0, …] · [card, 1, 0, …] = w_j · card + b_j × 1 = **w_j · card + b_j** |

### The numbers

| | Ours (128-char version) | GPT-2 export |
|---|---|---|
| Numbers | 60,182 | 436,992 |
| Of which zeros | | 294,057 (67%) |
| File | `checkpoints/luna-ctx128/rl.pt` | `hf_models/luna-ctx128/rl/model.safetensors` (1.7 MB) |

The export is 7× bigger only because of padding: 294,057 zeros and many copies of averages. It holds the same 60,182 learned numbers and nothing new.

### Checked: is it really the same model?

Inside the vLLM image, the export was loaded with Hugging Face `transformers` (`GPT2LMHeadModel`) and both models scored the same text:

| Model | Positions × scores compared | Biggest difference | Same best guess everywhere |
|---|---|---|---|
| luna/rl (64) | 64 × 86 = 5,504 | 0.0000291 | yes |
| luna/finetuned (64) | 64 × 86 = 5,504 | 0.0000286 | yes |
| luna-ctx128/rl | 93 × 86 = 7,998 | 0.0000496 | yes |
| luna-ctx128/finetuned | 93 × 86 = 7,998 | 0.0000603 | yes |

Differences of 0.00005 are rounding from adding numbers in a different order, not a different model.

---

## 8.3 The tokenizer and the chat template

**Tokenizer** (`tokenizer.json`): one character = one token, with **exactly our IDs** (`A` = 24, …, the same `stoi`):

| Part | Setting | Does |
|---|---|---|
| pre-tokenizer | `Split` on `[\s\S]` (any single character, line breaks too) | cuts the text into characters |
| model | `WordLevel` with our 86-entry vocabulary | character → ID |
| decoder | `Fuse` | glues the characters back together, no spaces added |

Checked: the Hugging Face tokenizer gives the same IDs as our `encode()`, and decoding gives back the same text.

**Chat template** (in `tokenizer_config.json`): turns an OpenAI message list into our training format. It does the same tidy-up as `step6_chat.py`'s `tidy()`: straight `'`, **names with their capitals back** (the 22 names from `find_names()`), capital first letter, `?` at the end. Jinja has no `break`, and a `for` loop forgets its own `set`, so the template carries the question in a `namespace`. Checked inside the vLLM image: template and `tidy()` give the same prompt for 1,035 of 1,035 test questions (the 343 questions as written, in lowercase, and in lowercase without the `?`). Only the **last user message** is used, because the model has no memory of earlier turns:

| Messages sent | What the model sees |
|---|---|
| `[{"role": "user", "content": "who is luna"}]` | `Question: Who is Luna?\nAnswer: ` |
| `[{"role": "user", "content": "what does nana bunny wear on her eyes"}]` | `Question: What does Nana Bunny wear on her eyes?\nAnswer: ` |

---

## 8.4 Run vLLM in Docker

Everything runs from the repository folder (`py-tlm/`). Two files do the work:

| File | What it does |
|---|---|
| [`Dockerfile`](Dockerfile) | starts from the official `vllm/vllm-openai-cpu:v0.36.0` image and copies one exported model into it, at `/model` |
| [`compose.yaml`](compose.yaml) | builds that image and runs it with the right options (port, shared memory, restart) |

**1. Export the model** (writes `hf_models/luna-ctx128/rl/` and `hf_models/luna-ctx128/finetuned/`):

```bash
uv run --with safetensors --with numpy vllm/export_hf.py --config configs/luna-ctx128.toml
```

**2. Build and start the server** (the first build downloads the 1.4 GB vLLM image, 4.26 GB unpacked):

```bash
docker compose -f vllm/compose.yaml up -d --build
docker compose -f vllm/compose.yaml logs -f      # wait for "Application startup complete" (about 30 seconds)
```

**3. Stop it** when you're done:

```bash
docker compose -f vllm/compose.yaml down
```

Without compose, the same thing by hand:

```bash
docker build -f vllm/Dockerfile -t tinygpt-vllm .
docker run -d --name tinygpt --shm-size 1g -p 127.0.0.1:8010:8000 tinygpt-vllm
```

| Option | Where | Why |
|---|---|---|
| `MODEL=hf_models/luna-ctx128/rl` | build argument | which exported model goes into the image (`…/finetuned` for the step 6 model) |
| `shm_size: 1g` | compose | vLLM's processes talk through shared memory; Docker's 64 MB default is too small (it needs 160 MB) |
| `127.0.0.1:8010:8000` | compose | only this computer can reach it, not the network. Port 8010 on the computer, 8000 inside |
| `VLLM_CPU_KVCACHE_SPACE=1` | Dockerfile | 1 GB for the **KV cache**: vLLM keeps every seat's label and message, so the next character doesn't recompute them |
| `--served-model-name tinygpt` | Dockerfile | the name clients send as `"model"` |
| `--dtype float32` | Dockerfile | the numbers as trained |
| `--max-num-seqs 8` | Dockerfile | at most 8 answers written at the same time |
| (no `--max-model-len`) | | vLLM reads the context length from the model's `config.json` (`n_positions`): its log says `Using max model len 128` |

The image tag `v0.36.0` is multi-arch: Docker picks the arm64 build on Apple Silicon and the x86_64 build on Intel/AMD by itself.

### Minimum hardware

Measured on the real server (128-character RL model, vLLM 0.36.0 on CPU, in Docker):

| What | Measured | Minimum to plan for |
|---|---|---|
| Memory (RAM) used by the container | **2.73–2.79 GiB**, idle and under load (8 requests at once, 8 tries each); includes the 1 GB KV cache | **4 GB free for Docker** (8 GB in the computer) |
| CPU | about 611% (6 cores busy) under that load, 0.5% idle | **2 cores** work (just slower); 4+ is comfortable |
| Disk | image 4.26 GB (1.4 GB download), model 1.7 MB | **6 GB free** (image + build cache) |
| Shared memory | needs 160 MB | `--shm-size 1g` (Docker's default is only 64 MB) |
| GPU | none: vLLM's CPU build | not needed |
| Speed | about **0.1 s** per answer | |

Tested on: Apple Silicon Mac (M4 Max, arm64), Docker Desktop with 14 CPUs and 7.75 GiB for its VM. The x86_64 image exists with the same tag, but it was **not** tested here. On a Mac or Windows, Docker runs inside a VM: give it at least 4 GB in Docker Desktop's settings (Resources → Memory).

To use less memory, lower the KV cache: `VLLM_CPU_KVCACHE_SPACE=1` is already small, and our 128 characters × 8 answers need far less than 1 GB.

## 8.5 Ask it

**curl**, the raw HTTP request any OpenAI app sends:

```bash
curl -s localhost:8010/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "tinygpt",
  "messages": [{"role": "user", "content": "who is Luna"}],
  "stop": ["\n\n"],
  "temperature": 0
}'
```

Real reply (shortened):

```json
{"object": "chat.completion", "model": "tinygpt",
 "choices": [{"message": {"role": "assistant", "content": "A little white rabbit."},
              "finish_reason": "stop", "stop_reason": "\n\n"}],
 "usage": {"prompt_tokens": 31, "completion_tokens": 24, "total_tokens": 55}}
```

| Field | Value | Calculation |
|---|---|---|
| `prompt_tokens` | 31 | `Question: Who is Luna?\nAnswer: ` = 10 + 12 + 1 + 8 = 31 characters, 1 token each |
| `completion_tokens` | 24 | `A little white rabbit.` = 22 characters + the 2 `\n` that triggered the stop = 24 |
| `total_tokens` | 55 | 31 + 24 = 55 (of the 128 allowed) |
| `temperature` | 0 | always the best guess, like our `answer()` (no marbles) |
| one request | about 0.1 seconds | |

**The official OpenAI Python client** ([`client.py`](client.py)):

```bash
uv run --with openai vllm/client.py                          # a few questions
uv run --with openai vllm/client.py --stream "who is luna"   # characters arrive one by one
```

```python
client = OpenAI(base_url="http://localhost:8010/v1", api_key="not-needed")
reply = client.chat.completions.create(model="tinygpt", messages=[{"role": "user", "content": "Who is Luna?"}],
                                       stop=["\n\n"], temperature=0)
```

Real session (128-character RL model):

| You | Model |
|---|---|
| Who is Luna? | A little white rabbit. |
| what opens the secret gate | Stars and moons. (✗, want: A golden key.) |
| How many squirrels were there? | Three. |
| How do fish swim? | I only know about Luna and the Magic Garden. |

---

## 8.6 The 64-character wall, and a 128-character model

The first try served the 64-character model, and most answers were **cut off**:

| Question set | Our `answer()` right | vLLM right | Cut off | Refused (the question alone was too long) |
|---|---|---|---|---|
| trained, 196 | 186 | 43 | 157 | 2 |
| RL practice, 98 | 72 | 21 | 73 | 0 |
| held-back, 49 | 23 | 3 | 39 | 1 |

**Why:** `Question: How many squirrels were there?\nAnswer: ` is already 50 characters, which leaves 64 − 50 = 14 for the answer: `Their favorite ` stopped there. Our own `answer()` hides this: past 64 it forgets the oldest characters and keeps writing (a **sliding window**, with seats renumbered 0–63 each time). vLLM numbers every character from the start, and there is no seat card #64. **Real LLMs have the same rule**, only with 128,000+ seats instead of 64.

**Fix:** train the same steps again with a 128-character context. It is one line (`context = 128`) in its own run file, [`configs/luna-ctx128.toml`](../configs/luna-ctx128.toml), so the models get their own folder and the 64-character models (and every number in the character guide) stay as they are:

```bash
C=configs/luna-ctx128.toml
uv run character/step5_tiny_gpt.py --config $C      # 19 minutes  → checkpoints/luna-ctx128/pretrained.pt
uv run character/step6_finetune.py --config $C      #  7 minutes  → checkpoints/luna-ctx128/finetuned.pt
uv run character/step7_rl.py --config $C            # 20 minutes  → checkpoints/luna-ctx128/rl.pt
uv run character/step6_chat.py --config $C --rl     # chat with it (no vLLM)
```

64 vs 128 characters, real runs:

| | 64 characters | 128 characters |
|---|---|---|
| Numbers (the seat-card table grows 64 × 32 = 2,048) | 58,134 | 58,134 + 2,048 = 60,182 |
| Pretraining, book loss (Alice, held back) | 1.579 | 1.591 |
| Fine-tuned: trained / held-back | 175/196, 24/49 | 182/196, 15/49 |
| RL questions: before → after RL | 52 → 72 of 98 | 49 → 69 of 98 (+20 both times) |
| After RL: trained / held-back | 186/196, 23/49 | 181/196, 17/49 |
| Answers vLLM can finish | 37 + 25 + 9 = 71 of 343 (the rest cut off or refused) | **all 343** |

The 128-character model is about as good on the questions it trained on, but worse on new wordings (15 vs 24 held-back after fine-tuning). The same 58k-ish numbers now have to handle twice as many seats, and one training run is one roll of the dice. It's the model we can serve, so it's the one in vLLM.

---

## 8.7 The check: vLLM vs our own model, all 343 questions

Every question, sent to vLLM through the OpenAI client, compared with our own `answer()` on the same (tidied) question:

| Question set | vLLM right | Our `answer()` right | vLLM answer = our answer | Cut off | Refused |
|---|---|---|---|---|---|
| trained, 196 | 181 | 181 | 196/196 | 0 | 0 |
| RL practice, 98 | 69 | 69 | 98/98 | 0 | 0 |
| held-back, 49 | 17 | 17 | 49/49 | 0 | 0 |
| **total** | 181 + 69 + 17 = 267 | 267 | **196 + 98 + 49 = 343/343** | 0 | 0 |

**What we learned:**

- **Serving doesn't change a model.** We wrote the same numbers into a shape vLLM knows (padding, averages, a constant 1), and it answers exactly like ours did.
- **A server has rules a training script can ignore:** a fixed context length, a stop signal, supported head sizes, an exact tokenizer, a chat template. Real model makers handle the same list for every release.
- **The OpenAI API is only a format:** messages in, `choices[0].message.content` out. Any app that talks to OpenAI can now talk to our model by changing `base_url`.

---

## 8.8 Temperature: what it does, and where it goes

**Temperature is not sent to the model.** The model always gives the same 86 scores for the same text. Temperature is used *after* the model, by the part of vLLM that picks the next character (the **sampler**):

1. the model gives 86 scores (logits)
2. **every score ÷ temperature**
3. softmax: e^(score ÷ T), ÷ the row total → 86 chances
4. pull one marble by those chances → the next character, then repeat for the next one

| Temperature | What happens | Where we used it |
|---|---|---|
| `0` | no marbles: always the top score (dividing by 0 is impossible, so 0 means "take the best") | our `answer()`, `chat()`, every "right answers" count |
| `1` (the default, if the request leaves it out) | the model's own chances | Step 7: the 8 RL tries |
| below 1, e.g. `0.5` | gaps between scores grow, the favourite gets even more likely | |
| above 1, e.g. `1.5`, `2` | gaps shrink, unlikely characters get real chances | Step 7.1: the probe at 1.5 (11/49) |

### Real numbers: the first character of "What opens the secret gate?"

The 128-character RL model's scores for the first character after `Answer: ` (top 4 of 86; the lowest is −13.789):

| Char | Score |
|---|---|
| `S` (Stars and moons.) | 13.710 |
| `B` (Behind a curtain…) | 12.262 |
| `D` | 9.967 |
| `I` | 9.586 |

**Temperature 1** (scores unchanged), total of all 86 e^score = 1,163,469.00:

| Char | Score ÷ 1 | e^ | ÷ 1,163,469.00 = chance |
|---|---|---|---|
| `S` | 13.710 | e^13.710 = 899,493.49 | 0.773 |
| `B` | 12.262 | e^12.262 = 211,458.21 | 0.182 |
| `D` | 9.967 | e^9.967 = 21,302.37 | 0.018 |
| `I` | 9.586 | e^9.586 = 14,558.26 | 0.013 |
| other 82 | | 16,656.67 together | 0.014 |

**Temperature 0.5** (scores doubled), total = 854,568,984,750.92:

| Char | Score ÷ 0.5 | e^ | ÷ total = chance |
|---|---|---|---|
| `S` | 13.710 ÷ 0.5 = 27.419 | 809,088,542,072.76 | **0.947** |
| `B` | 12.262 ÷ 0.5 = 24.524 | 44,714,572,509.38 | 0.052 |
| `D` | 9.967 ÷ 0.5 = 19.933 | 453,791,060.28 | 0.001 |
| `I` | 9.586 ÷ 0.5 = 19.172 | 211,942,870.23 | 0.000 |
| other 82 | | 100,136,238.28 together | 0.000 |

**Temperature 2** (scores halved), total = 2,043.40:

| Char | Score ÷ 2 | e^ | ÷ 2,043.40 = chance |
|---|---|---|---|
| `S` | 13.710 ÷ 2 = 6.855 | e^6.855 = 948.42 | **0.464** |
| `B` | 12.262 ÷ 2 = 6.131 | e^6.131 = 459.85 | 0.225 |
| `D` | 9.967 ÷ 2 = 4.983 | e^4.983 = 145.95 | 0.071 |
| `I` | 9.586 ÷ 2 = 4.793 | e^4.793 = 120.66 | 0.059 |
| other 82 | | 368.53 together | **0.180** |

**Why it works: only the gap between two scores matters** (from "A reminder: softmax and log", Step 7). `S` vs `B`:

| Temperature | Gap = (13.710 − 12.262) ÷ T | `S` is e^gap times as likely as `B` | Check: chance of S ÷ chance of B |
|---|---|---|---|
| 0.5 | 1.448 ÷ 0.5 = 2.896 | e^2.896 = 18.1 | 0.947 ÷ 0.052 = 18.2 |
| 1 | 1.448 ÷ 1 = 1.448 | e^1.448 = 4.25 | 0.773 ÷ 0.182 = 4.25 |
| 2 | 1.448 ÷ 2 = 0.724 | e^0.724 = 2.06 | 0.464 ÷ 0.225 = 2.06 |

(0.947 ÷ 0.052 gives 18.2 instead of 18.1 only because the chances are rounded to 3 decimals.)

### Real tries through vLLM: 20 answers at each temperature

`"n": 20` asks for 20 answers in one request; `"seed": 42` makes the marbles repeatable. (At temperature 0 vLLM refuses `n` above 1: all 20 would be the same.)

| Temperature | The 20 answers |
|---|---|
| 0 | `Stars and moons.` (always; `n` must be 1) |
| 0.5 | 18× `Stars and moons.`, 2× `Behind a curtain of climbing roses.` |
| 1 | 17× `Stars and moons.`, 1× `Behind a curtain of climbing roses.`, 1× `Behind a curtain of climbling roses.`, 1× `Behinver of\n    Be out here Cana, in why cat a does—“I shall tell thing think the ` |
| 2 | 20 different answers, nearly all nonsense: `Stars and midle.`, `X. Pzron teme toof!’…`, `SKindness.`, `Behind a\ncorarthbliy famres…` |

At temperature 2, even one bad pull per answer adds up: an answer can run to 128 − 46 = 82 characters (the prompt `Question: What opens the secret gate?\nAnswer: ` is 46), and **every** character is a fresh marble with flattened chances. One wrong character (`Behinver`) takes the model somewhere it never trained, and then it writes book-like text (*Alice*: `the Mouse`, `Cat`) until it reaches the limit.

(Neither `Stars and moons.` nor `Behind a curtain…` is right: the right answer, `A golden key.`, starts with `A`, which isn't in the top 4 at all. Temperature only reshuffles what the model already believes; it can't add knowledge.)

### What to send

```bash
curl -s localhost:8010/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "tinygpt",
  "messages": [{"role": "user", "content": "What opens the secret gate?"}],
  "stop": ["\n\n"],
  "temperature": 0.5, "n": 5, "seed": 42
}'
```

| Use | Temperature |
|---|---|
| checking answers, a quiz, anything with one right answer | `0` |
| a little variety, still sensible | `0.3`–`0.7` |
| the model's own chances (RL tries) | `1` |
| above 1 | for a model this small: nonsense |

---

## 8.9 Serve your own model

The same four commands work for any run in `configs/` (see "Use your own files" in the [main README](../README.md#use-your-own-files)). Say your run file is `configs/mybook.toml` with `name = "mybook"` and `context = 128`:

```bash
C=configs/mybook.toml
uv run character/step5_tiny_gpt.py --config $C          # pretrain on your books
uv run character/step6_finetune.py --config $C          # fine-tune on your questions
uv run character/step7_rl.py --config $C                # optional: RL (needs an rl file)
uv run --with safetensors --with numpy vllm/export_hf.py --config $C   # → hf_models/mybook/rl and /finetuned
```

Then point the image at your model, either in `compose.yaml` (`MODEL: hf_models/mybook/rl`) or on the command line:

```bash
docker build -f vllm/Dockerfile --build-arg MODEL=hf_models/mybook/rl -t mybook-vllm .
docker run -d --name mybook --shm-size 1g -p 127.0.0.1:8010:8000 mybook-vllm
uv run --with openai vllm/client.py "Your question here?"
```

Three rules to remember:

1. **Use `context = 128`** (or more) for serving. vLLM refuses a prompt longer than the context, and a 64-character context cuts most answers short (8.6).
2. **Send `"stop": ["\n\n"]`** with every request. Our model has no end token: every answer ends with a blank line, and vLLM has no server-side default stop (8.5).
3. **Ask with characters the model knows.** A character that isn't in the vocabulary has no ID of its own, and the answer goes wrong. Real try: `Who is Luna 🐰?` → "A warm cup of chamomile tea." (`Who is Luna?` → "A little white rabbit."). `step6_chat.py` warns you instead; vLLM doesn't.

