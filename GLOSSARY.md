# Glossary: every word, in plain terms

Grouped in the order they come up in the project. **Also called** gives the technical name you'll see in other tutorials and papers. Step numbers point to [character/README.md](character/README.md) (and [Tokenization.md](character/Tokenization.md) for step 1's comparison).

---

## Text → numbers (steps 1–2)

| Word | In plain terms | Also called | Where |
|---|---|---|---|
| **Token** | One piece of text the model reads or writes at a time: a character, a word, or a word-piece. | | Step 1 |
| **Tokenizer** | The rule that cuts text into tokens. We compared four: characters, words, our own BPE, GPT-2's. | | character/Tokenization.md |
| **Character tokenizer** | Every single character is a token: `A`, `l`, `i`, `c`, `e`. What our model uses. | | Step 1 |
| **Word tokenizer** | Every word (and punctuation mark) is a token. Too little practice per word on Alice. | | Step 4.1 |
| **BPE** | A tokenizer between characters and words: common pieces like `the` or `ing` become one token. What GPT uses. | byte-pair encoding | character/Tokenization.md |
| **Token list** | The whole book written as tokens, in order. Alice: 144,599 characters. | token sequence | Step 3 |
| **Token count** | How many tokens are in the token list (144,599). Decides how much practice data there is. | | Step 3 |
| **Vocabulary** | Each **different** token, listed once, with its ID. Alice: 75 characters. | vocab | Step 1 |
| **Vocabulary size** | How many different tokens there are (75). Decides the size of the tables. | vocab size, `V` | Step 3 |
| **ID** | The number given to each token in the vocabulary (`A` = 14, `t` = 62). Sorted, so it never changes. | token ID, index | Step 1 |
| **char_to_id / id_to_char** | Two dictionaries: character → ID (for encoding) and ID → character (for decoding). Other code often calls them `char_to_id` and `id_to_char` ("string to integer", "integer to string"). | | Step 1 |
| **encode / decode** | Text → list of IDs, and back. | | Step 1 |
| **Tensor** | A list (or table) of numbers that PyTorch can do fast maths on. The book becomes one long tensor of IDs. | | Step 2 |
| **Shape** | How many numbers a tensor has in each direction. `(144599,)` = one long row; `(4, 8)` = 4 rows of 8. | | Step 2 |
| **dtype / `torch.long`** | The kind of numbers in a tensor. `long` = whole numbers, needed because IDs are used as row numbers. | `int64` | Step 2 |
| **Train / validation split** | The first 90% of the book is studied (**train**); the last 10% is the exam (**validation**), never studied. | holdout set | Step 2 |
| **Overfitting** | Memorising the study text instead of learning patterns: training loss falls but validation loss rises. Seen on the Raj story. | memorisation | Steps 2, 3 |
| **Chunk** | A short piece of text cut from the book, `CONTEXT_LENGTH` characters long (8). | context window, sequence | Step 2 |
| **Block size** | Old name for **context length** (`BLOCK_SIZE` in early code, now `CONTEXT_LENGTH`). Not related to a **block** (4.7c). | context length, `block_size`, `T` | Step 2, 4.7d |
| **Question / answer (`x`, `y`)** | `x` = a chunk; `y` = the same chunk shifted one character later. Each position is one question ("what comes next?") with its known answer. | input / target, label | Step 2 |
| **Batch** | Several chunks stacked together and processed at once. 32 chunks × 8 = 256 questions. | mini-batch | Steps 2, 3 |
| **Batch size** | How many chunks per batch (4 in the step 2 printout, 32 in training). | `B` | Step 3 |
| **Seed** | A starting number for the "random" picks, so a run gives the same results every time. | random seed | Step 2 |
| **Generator** | PyTorch's random-number maker, started from a seed. | `torch.Generator` | Step 2 |

## The bigram model (step 3)

| Word | In plain terms | Also called | Where |
|---|---|---|---|
| **Bigram model** | A model that guesses the next token from only the **one** token before it. "Bi" = two (pairs). | | Step 3 |
| **The 75 × 75 table** | The whole bigram model: rows = current character, columns = next character, each cell a logit. | weight matrix | Step 3 |
| **Cell** | One spot in the table: a (current, next) pair, holding a number. Not a token. | entry | Step 3 |
| **Count** | How many times a pair appears in the book (the hand-counted version of the table). | frequency | Step 3 |
| **Logit (score)** | The raw number the model gives each possible next token, before softmax: any number, positive or negative. Bigger = more likely. In the bigram, the number a learned cell holds; later, the output layer's number for each token. We used to call it "score". | **logit** | Step 3 |
| **`e^logit` ("make positive")** | `e` (2.718) to the power of the logit. Turns any logit into a positive number; big logits grow much bigger. | exponential, `math.exp` | Step 3 |
| **Softmax** | Make every logit positive, then divide by the total. Turns a row of logits into probabilities that add up to 100%. | | Step 3 |
| **Probability (chance)** | How likely the model thinks each next token is, in %: the logits after softmax. We used to call it "chance". | probability | Step 3 |
| **Loss** | How surprised the model was by the right answer: `−log(probability it gave the right answer)`, averaged over all questions. 0 = perfect. | **cross-entropy**, negative log-likelihood | Step 3 |
| **−log** | Counts "halvings": every halving of the probability adds 0.69 to the loss. Punishes confident mistakes hard. | negative logarithm | Step 3 |
| **Floor** | The lowest loss a model can reach. The bigram's is 2.41 on Alice: one character back can't do better. | | Step 3 |
| **Random start** | Every learnable number begins random, then training adjusts it. | initialisation | Step 3 |
| **Nudge** | Moving each number a little in the direction that lowers the loss. For the bigram: the right answer up by (1 − its probability), every other one down by its probability. | gradient step | Step 3 |
| **`loss.backward()`** | Works out, for every number in the model, which way and how much to nudge it. | backpropagation, **gradient** | Step 3 |
| **Optimizer** | The part that applies the nudges. We use **AdamW**, a smarter nudger that adjusts its step sizes. | `optimizer.step()` | Step 3 |
| **Learning rate** | How big each nudge is (0.01). Small = gentle, safe steps. | `lr` | Step 3 |
| **Training round** | One pass of: get a batch → guess → loss → nudge. | step, iteration | Step 3 |
| **Training loop** | Repeating the round thousands of times (10,000). | | Step 3 |
| **Training loss / validation loss** | The loss on the study text vs. on the exam text. Both falling = learning; train falling but validation rising = memorising. | train / val loss | Step 3 |
| **Estimate loss** | Averaging the loss over many batches (200), because one batch's loss jumps around. | evaluation | Step 3 |
| **Hyperparameter** | A setting we choose, not learned: batch size, learning rate, number of rounds, D, number of heads. | | Step 3 |
| **Parameters** | All the learnable numbers in a model. Their count is the **model size** (bigram: 5,625). | weights | Step 3 |
| **Writing** | The model makes new text: guess, pick a character, add it, repeat. No loss, no nudging: the model is only read. | generation, inference | Step 3 |
| **Pulling a marble** | Picking the next character at random, with each character's probability as its weight. Not always the top choice, so the text varies. | sampling, `torch.multinomial` | Step 3 |

## The attention model (step 4)

| Word | In plain terms | Also called | Where |
|---|---|---|---|
| **Context** | The text the model reads before guessing. Bigram: 1 character. Attention: up to 8, then 16 / 32 / 64 in 4.7d. | | Step 4.1, 4.7d |
| **Context length** | Characters in one chunk = training questions per chunk = how many characters back the model can see at most. Question 1 sees 1 character, question 8 sees 8. Set by `CONTEXT_LENGTH`; only the seat-vector table grows with it (64 × 32). Going 8 → 64 cut val loss 1.940 → 1.675. | context window, block size, `block_size`, sequence length | Step 4.7d |
| **Train–val gap** | Validation loss minus training loss. Small = learning patterns; growing = starting to memorise (0.05 at context 8, 0.15 at context 64). | generalisation gap | Step 4.7d |
| **Dropout** | During training only, randomly set some numbers to 0 each round (10% with dropout 0.1), and scale the rest up (÷ 0.9) so the total stays similar. Stops the model relying on exact details, i.e. memorising. Adds no learned numbers. Here it shrank the gap 0.40 → 0.12 and gave the best val loss (1.546), but only with 20,000 rounds: it learns more slowly. | dropout rate `p` (`nn.Dropout(p)`), regularisation | Step 4.7f |
| **Training mode / testing mode** | Dropout is on while training and off while measuring the loss or writing. Switch with `model.train()` / `model.eval()`. | train / eval mode | Step 4.7f |
| **Regularisation** | Any trick that makes memorising harder so the model learns patterns that work on new text. Dropout is one. | | Step 4.7f |
| **Diminishing returns** | Each extra step helps less than the one before (−0.12, −0.11, −0.03). | | Step 4.7d |
| **Vector** | A list of numbers, here usually D = 32. Every character (or BPE piece) is turned into one, and every step of the model takes vectors in and gives vectors out. | vector; "hidden state" for the vectors inside the model | Step 4.2 |
| **Embedding / token embedding** | A list of D numbers describing a character, looked up from a table (75 × 32). A description, not an answer. | token embedding | Step 4.2 |
| **D** | How many numbers are on each vector (32). A setting we choose. | embedding size, `n_embd`, `d_model` | Step 4.2 |
| **Position embedding / position stamp** | A second table (8 × 32), one vector per seat, **added** to the token embedding so the model knows *where* each character is. | position embedding | Step 4.3 |
| **Attention** | Each character looks back at the earlier ones, decides which are helpful (splitting 100 points), and borrows what they know. | self-attention | Step 4.4 |
| **Question** | What a character is looking for, made from its vector by a learned table. | **query** (`q`) | Step 4.4 |
| **Label** | What a character is, offered to others, made from its vector by a learned table. | **key** (`k`) | Step 4.4 |
| **Message** | What a character shares if someone listens, made from its vector by a learned table. | **value** (`v`) | Step 4.4 |
| **Match score** | How well my question matches another's label: multiply number by number, add up. | dot product, attention score | Step 4.4 |
| **÷ √D** | Dividing the match scores by the square root of the vector size, so they don't get too big. | scaling | Step 4.6 |
| **Mask** | Sets the match scores for later seats to "minus infinity", so they get 0%: no peeking at the future. | causal mask, `torch.tril` | Step 4.4 |
| **Points / shares** | The match scores after softmax: how much each earlier character is listened to, adding up to 100% (in the cat example, cat gets 90.07%). They say *how much* to take from each seat, not *what* is there. | **attention weights** | Step 4.4, [attention in words](character/Attention-in-words.md) |
| **Borrowing / mixing** | Mixing the messages using the points (95% of `w`'s message + 5% of `a`'s…), number by number: share × message, added up. This is "looking back". | weighted sum | Step 4.4 |
| **QKV** | Short for query, key, value: our question, label and message. | Q, K, V | Step 4.4 |
| **Why a message, not the word vector** | The shares only say how much to take from each seat; the message carries *what*. A separate message table lets each head pass only what helps (cat example: share × word vector gave purred 97.3%, share × message 99.9%). | value projection | [attention in words, Step 5](character/Attention-in-words.md) |
| **Adding to my own vector** | The borrowed information is added onto the character's vector, not replacing it, so it keeps its own identity. | **residual connection** | Step 4.4 |
| **Output layer (75 output rows)** / **output row** | One output row per character, each scoring the vector with its own D weights. Gives 75 logits → softmax. We used to call the rows "judges". | language-model head, `lm_head` | Step 4.5 |
| **An output row's weights** | An output row's D (32) "how much I care" numbers, one per vector number. Logit = each vector number × its weight, all added up (plus the bonus). Positive = good news for this row's token, negative = bad news, near 0 = doesn't care. Learned by nudging; e.g. for `Alice wa`, output row `s` has weights part 8.09, output row space −2.34. | one row of the output layer, `output_layer.weight` (we used to call it "recipe", then "judge") | Step 4.5, "The weights, in plain words" |
| **Weights** | General word for any learned "how much I care" numbers that get multiplied with something. The output layer's weights, the question/label/message tables, the thinking-layer tables and the projection are all weights. | parameters (weights + biases) | Step 4.5 |
| **Bonus number** | One extra learned number added at the end of a multiply-and-add, the same whatever the input: a "head start". For the output layer it ends up matching how common each character is (space +1.52, `0` −2.84). For the detectors it sets how easily each one fires. | **bias** | Step 4.5 |
| **Head** | One helper doing its own "look back, pick, borrow", with its own question, label and message tables. Several heads can look for different clues at once. | attention head | Step 4.7a |
| **Multi-head attention** | Several heads at once (4). Each reads the **whole** vector and brings back a short report (32 ÷ 4 = 8 numbers). | | Step 4.7a |
| **Head size** | How many numbers each head brings back: D ÷ number of heads (32 ÷ 4 = 8). Not the same 8 as the context length. | `head_size` | Step 4.7a |
| **Projection** | A small learned table (32 × 32) that blends the heads' side-by-side reports into one 32-number result before it's added to the vector. Like an editor combining four friends' notes into one summary. | output projection, `proj` | Step 4.7a |
| **Thinking layer** | After attention, each seat thinks on its own: spread the vector out to 128 detectors, switch off the "no"s, squeeze back to 32, add to the vector. Attention gathers clues; this combines them. | **feed-forward network**, MLP, FFN | Step 4.7b |
| **Feed-forward network** | The thinking layer's technical name. "Feed-forward": information flows one way, and each seat works alone (no looking at other seats). "Network": layers of connected detectors. | MLP (multi-layer perceptron), FFN | Step 4.7b |
| **Linear** | Only "multiply and add". Two linear tables in a row are no more powerful than one. | | Step 4.7b |
| **Non-linear** | Behaves differently depending on the input (e.g. ReLU switching negatives off). What gives layers real thinking power. | non-linearity | Step 4.7b |
| **Activation function** | Any switch put between tables to make the layer non-linear: ReLU, GELU, SiLU, tanh, sigmoid… | | Step 4.7b |
| **Leaky ReLU** | Like ReLU, but negatives keep a small trickle (×0.1), so a detector that's always off can still be nudged. | | Step 4.7b |
| **GELU** | A smooth ReLU: big negatives → 0, small ones fade out gently. Used by GPT-2 and GPT-3. | Gaussian error linear unit | Step 4.7b |
| **SiLU** | Another smooth ReLU, very close to GELU. Used in many newer models. | Swish | Step 4.7b |
| **tanh** | Squashes any number into −1 … 1. | hyperbolic tangent | Step 4.7b |
| **sigmoid** | Squashes any number into 0 … 1, like a dimmer switch. | logistic function | Step 4.7b |
| **"Dead" detector** | A detector whose switch is always off, so it never passes anything on and never gets nudged. | dead ReLU / dead neuron | Step 4.7b |
| **Learned table vs. in-between result** | A learned table is kept and nudged (a parameter); an in-between result is worked out fresh for each chunk and thrown away. | parameters vs. activations | Step 4.7b |
| **Detectors** | The 128 numbers inside the thinking layer, each checking the vector for one pattern. | hidden units, neurons | Step 4.7b |
| **ReLU** | "Switch off the no's": negative numbers become 0, positive ones stay. Without it, two tables in a row are no more powerful than one. | rectified linear unit, activation function | Step 4.7b |
| **Block** | One round of "talk to the others (attention), then think alone (thinking layer)". Takes 8 × 32 vectors in and gives 8 × 32 out, so blocks can be chained like rooms in a row. Each block has the same parts but its own tables: 12,608 learned numbers each (4,128 attention + 8,352 thinking layer + 128 for its 2 layer norms; 12,480 before layer norm was added). GPT-2 small stacks 12. | transformer block | Step 4.7b, 4.7c |
| **Stacking blocks** | Feeding one block's output vectors into the next block. Later blocks borrow from vectors that already borrowed, so they can build bigger ideas. Here: 1 → 3 blocks only went 1.940 → 1.938, because 8 characters of context was the real limit. | depth, number of layers, `n_layer` | Step 4.7c |
| **Layer** | Loosely, one stage the vectors pass through. "12 layers" usually means 12 blocks. | | Step 4.7c |
| **Blowing up** | Training suddenly goes wrong: the numbers get huge, the nudges get huge, and the loss jumps (here 2.07 → 1,306 with 4 blocks). | training instability, exploding activations / gradients, divergence | Step 4.7c |
| **Layer norm** (rescale the vector) | Before each room (heads, thinking layer) and before the output layer, bring the vector's 32 numbers to a normal size: subtract their average and divide by their spread (→ average 0, spread 1), then multiply by a learned gain and add a learned shift per position. Fixed the 4-block blow-up (11.985 → 1.815). 64 learned numbers per rescale. | **layer norm**, LayerNorm (`nn.LayerNorm(D)`), normalisation; "pre-norm" when placed before each room | Step 4.7e |
| **Average / spread** | Average = the middle of the numbers. Spread = how far they typically are from the average. | mean / standard deviation (std) | Step 4.7e |
| **Center / squash** | The two fixed moves of layer norm: subtract the average (center), then divide by the spread (squash). [2.834, 1.017, 1.773, 0] → [1.377, −0.375, 0.354, −1.356]; ten times bigger in gives the same out. | normalise | Step 4.7e, 4.7g |
| **Knob and shift** | The two learned numbers per vector position inside layer norm: final = squashed × knob + shift. Start at 1 and 0. 32 + 32 = 64 per layer norm; 9 layer norms in the model (2 per block + 1 final) = 576. | weight and bias of LayerNorm (γ gamma, β beta) | Step 4.7e |
| **How big the numbers are** | How big a vector's numbers typically are. Grew to about 7,000 without layer norm (4 blocks), stayed under 30 with it. | RMS (root mean square) of the activations / residual stream | Step 4.7e |
| **Nudge size** | How big one training round's total nudge is. Normally around 1; it hit 193 million in the blow-up. | gradient norm | Step 4.7e |
| **The vector (as it passes through the blocks)** | The 8 × 32 vectors that each room reads from and adds onto. | **residual stream** | Step 4.7e |
| **Table size** | A learned table's weights = rows × numbers going in (each row makes one number, with one weight per number going in), plus one bonus per row if it has a bias. One head's question table: 8 × 32 = 256; one head = 3 × 256 = 768. | parameter count | Step 4.7g |
| **Bottleneck** | The one thing limiting the result, so improving other parts doesn't help. Here: the 8-character context. | | Step 4.7c |

## Post-training (step 6)

| Word | In plain terms | Also called | Where |
|---|---|---|---|
| **Pretraining** | The first, big training: read lots of text, learn to continue it. Steps 1–5. | base model training; the result is a **base model** | Post-training intro |
| **Post-training** | Everything after pretraining that turns a text continuer into something that answers: fine-tuning, preference tuning, plus the chat wrapper around it. | alignment (roughly) | Post-training intro |
| **Fine-tuning** | Take the trained model and train it a bit more, with the same loop, on a different kind of text (here: question/answer examples), with smaller nudges. | **supervised fine-tuning (SFT)**, instruction tuning | Step 6.1 |
| **Question/answer example** | One training example in the fixed format `Question: …`, new line, `Answer: …`, blank line. | instruction / response pair, prompt / completion | Step 6.1 |
| **End marker** | Something that says "the answer is over". Here: a blank line. The model learns to write it, and `chat()` stops there. | stop sequence, end-of-sequence (EOS) token | Step 6.1 |
| **Chat wrapper** | The program around the model: it wraps what you type in the format, lets the model continue, and shows only the answer. Not training. | chat template, inference wrapper | Step 6.1, 6.4 |
| **Held-back questions** | Questions the model never trains on, phrased differently, to test whether it learned or just memorised. | test set, held-out set | Step 6.1 |
| **Training question vs. `Question:`** | Two different things. A *training question* is always "what is the next character?" with a 1-character answer, in pretraining and fine-tuning alike. `Question:` / `Answer:` in the Q&A file are just text the model practises continuing. One Q&A example of about 70 characters = about 70 training questions. | (training) input → target; (file) prompt → response | Step 6.2 |
| **Phrasing** | One way of asking a question. Each fact is asked 4 ways in training and 1 new way in the test. | paraphrase | Step 6.2 |
| **Not-about-Alice question** | A question the book can't answer ("What is an atom?"). Trained to reply `I only know about Alice in Wonderland.` | out-of-domain question; refusal / "I don't know" answer | Step 6.2 |
| **Padding / masking** | Big models put examples side by side in a batch, so they fill short ones up to the same length (padding) and make the loss ignore the filler (masking). We don't need it: our examples are glued into one text and cut into 64-character chunks. | padding, attention / loss mask | Step 6.2 |
| **RL** | Learning by trying and getting a score, instead of copying a written-out right answer. The model writes a whole answer, gets one score, and is nudged toward answers that scored high. Like training a dog with treats. | **reinforcement learning** | Post-training, "What is RL" |
| **Reward** | The score in RL: e.g. 1 for a right answer, 0 for a wrong one. | reward signal | Post-training, "What is RL" |
| **Reward model** | A second model that learned from people's "A is better than B" choices, and then scores answers automatically. | preference model | Post-training, "What is RL" |
| **RLHF** | RL where the score comes from human preferences (through a reward model). | RL from human feedback | Post-training, "What is RL" |
| **RL with checkable answers** | RL where a program gives the score: is the maths right, does the code pass its tests. | RLVR (RL with verifiable rewards) | Post-training, "What is RL" |
| **DPO** | Learns straight from "A is better than B" pairs, without a reward model or a scoring loop. Simpler than RLHF. | direct preference optimisation | Post-training, "What is RL" |
| **Answer-only loss** | In fine-tuning, the loss only counts the answer characters. The question is still read (it's in the context) but not scored. Took Alice from 5/208 to 207/208 (together with bigger nudges and dropout off). | **loss masking** | Step 6.3 |
| **Forgetting** | After training only on Q&A, the model got worse at the book (loss 1.541 → 5.476): new training overwrote old knowledge. Fixed by mixing 8 book chunks into every round. | **catastrophic forgetting**; the fix: replay / data mixing | Step 6.3 |
| **Best guess (no marbles)** | Always pick the most likely next character, instead of pulling a marble. Used for answers, where we want the model's best answer, not variety. | **greedy decoding**, argmax | Step 6.3 |
| **Exact match** | An answer counts as right only if every character is the same as the right answer, nothing more, nothing less. | **exact match (EM)**, exact-match accuracy | Steps 6, 7 |
| **Serving** | Running a trained model as a server that apps send questions to, and get answers back from. No training happens. | **inference serving** | Step 8 |
| **vLLM** | A popular open-source program that serves LLMs fast. It has its own code for each model type (GPT-2, Llama…), so it can only run models in a shape it knows. | **vLLM** | Step 8 |
| **The OpenAI chat API** | The request format most apps use: send a list of messages to `/v1/chat/completions`, get the answer in `choices[0].message.content`. Many servers, vLLM included, speak it. | **OpenAI-compatible API** | Step 8 |
| **Chat template** | The exact text format around a question, stored with the tokenizer, that turns a message list into the text the model was trained on: `who is Luna` → `Question: Who is Luna?\nAnswer: `. It must match training exactly, even the space. | **chat template** (Jinja), prompt template | Steps 6.3, 8.3 |
| **Stop text** | Text that ends the answer as soon as the model writes it. Ours is the blank line, `\n\n`, because the model has no end token. | **stop sequence** | Step 8.5 |
| **How much text fits** | The most tokens (question + answer) the model can see at once: the number of position embeddings. 64, then 128 for serving. | **context length** / `max_model_len` | Step 8.6 |
| **Sliding window** | When the text gets too long, forget the oldest characters and keep the last 64. Our `answer()` does it; vLLM doesn't, so answers there must fit. | **sliding window** | Step 8.6 |
| **Saved seat notes** | While writing, vLLM keeps every seat's label and message, so the next character doesn't recompute them. | **KV cache** | Step 8.4 |
| **Exact rewrite** | Writing the same model in another layout (padding with zeros, extra numbers holding the average, a constant 1) so the answers don't change at all. | **model conversion / export** | Step 8.2 |
| **Hugging Face format** | The usual way to share a model: `config.json` (the shape), `model.safetensors` (the numbers), `tokenizer.json`, `tokenizer_config.json`. | **HF format**, safetensors | Step 8.2 |
| **Prompt** | What the model is given to continue. In `chat()`: `Question: <your text>\nAnswer: `. | prompt, input | Step 6.4 |
| **Inference** | Using a trained model to get answers, with no training: what `chat()` does. | inference, generation | Step 6.4 |
| **Out-of-vocabulary character** | A character the model has no token embedding for (e.g. an emoji). `chat()` refuses it politely. | OOV, unknown token (`<unk>`) | Step 6.4 |
| **Falls out of view** | A question longer than the context length (here 45 characters after the wrapper): the start is cut off and the model can't see it. | context truncation, context window overflow | Step 6.4 |
| **Try** | One answer the model writes during RL, by pulling marbles. Each question gets 8 tries per round. | sample, **rollout**, completion | Step 7.1 |
| **Group average / advantage** | Score all 8 tries of one question, take the average; a try's advantage is its score minus that average. Above average → make it more likely; below → less likely. | baseline, advantage | Step 7.1 |
| **GRPO** | An RL method that compares each try with its own group's average instead of training a separate scoring model. Used for DeepSeek-R1. We use a simplified version. | group relative policy optimisation | Step 7.1 |
| **Right in at least one of 8 tries** | Counts a question as right if any of 8 marble-pulled answers is right. Tells you what RL could possibly reward. | **pass@8** (pass@k) | Step 7.1 |
| **Typical probability per character** | Average the log(probability) of each character of an answer, then undo the log: e^average. One number for "how sure is the model of this whole answer": 0.0567 (pretrained) → 0.9412 (fine-tuned) → 0.9708 (RL) for "A faded blue." | **geometric mean** of the probabilities (its −log is the per-character loss; e^loss is the **perplexity**) | Step 7.4 |
| **Flattening the probabilities** | Dividing the logits by a number above 1 before softmax, so unlikely characters become more likely (more variety, more mistakes). Below 1 makes it more sure. | **temperature** | Step 7.1 |
| **Sharpening** | What RL mostly does: turn an answer the model *sometimes* writes into the one it *usually* writes. | (RL) sharpening, distribution sharpening | Step 7.1 |
| **Score-checker** | The tiny program that compares the model's answer with the right one and gives 1 or 0. In RL the right answer is only used here, never as training text. | **verifier**, reward function | Step 7.2 |
| **Group size** | How many tries each question gets in one RL round. We use 8. More tries find more right answers, but cost more. | group size, number of samples / rollouts per prompt | Step 7.2 |
| **Exploring** | Pulling marbles during RL so the tries differ, and some of them find a right answer the best guess misses. | exploration | Step 7.2 |
| **log(probability) of a try** | "The log *of* the probability" (not "log minus probability"). Add up the log of the probability the model gave each character of a try. e^(that) = the probability of the whole try. | log-probability, log-likelihood | Step 7.2 |
| **RL loss** | −(average of advantage × log(probability) of each try). Lowering it makes above-average tries more likely and below-average ones less likely. | **policy gradient** loss, REINFORCE | Step 7.2 |
| **Policy** | In RL, the model itself: the thing that decides what to write. | policy | Step 7.2 |
| **Clipping** | Capping how much a try's probability may change in one round, so RL can't jump too far at once. | PPO / GRPO clipping, trust region | Step 7.2 |
| **KL penalty** | An extra cost for drifting away from the starting model. | KL divergence penalty, reference model | Step 7.2 |
| **Adding a token at the end** | Giving a new character/token the next free ID (86, 87, …) so no learned row moves; adds one random row to the ID-vector table and one output row. | resizing the embeddings (`resize_token_embeddings`) | Step 6.4 |
| **Byte fallback** | Real tokenizers can always fall back to the raw bytes of text (256 possible), so nothing is ever unknown. | byte-level BPE | Step 6.4 |
| **Special tokens** | Extra tokens added for a purpose, like chat-template markers (`<|im_start|>`), at the end of the vocabulary. | special / control tokens | Step 6.4 |
| **Weight decay** | Every step, AdamW pulls every learned number a tiny bit toward 0 (0.01 × 0.01 × the number, with our settings), so numbers don't grow too large. The "W" in AdamW. | weight decay, L2-style regularisation | Step 3, 10 × 10 example |
| **AdamW's memories (m, v)** | For every learned number AdamW keeps m (running average of its directions: smooths the zig-zag) and v (running average of the directions squared: their usual size). Each move = nudge size × m ÷ √v, so roughly ±nudge size. | first / second moment (momentum, RMS) | Step 3, 10 × 10 example |
| **Preference tuning** | Training on "answer A is better than answer B" so the model prefers helpful answers. Not in this project. | RLHF, DPO | Post-training intro |

## PyTorch words in the code

| Word | In plain terms |
|---|---|
| `nn.Embedding(rows, cols)` | A table you look up by row number (ID). Used for the bigram table, token embeddings and position embeddings. |
| `nn.Linear(inputs, outputs)` | A learned table that turns `inputs` numbers into `outputs` numbers by "multiply and add" (plus a bonus number unless `bias=False`). Used for question/label/message, projection and the output layer. |
| `nn.Sequential(a, b, c)` | Runs a, then b, then c, in order: used for the thinking layer (spread out → ReLU → squeeze back). |
| `nn.ReLU()` / `nn.GELU()` | The on/off switch (negatives → 0), or its smooth version. |
| `nn.Module` | PyTorch's base for a model: it keeps track of every learnable table inside, so the optimizer can nudge them all. |
| `@` | Matrix multiply: many "multiply and add" calculations at once. |
| `.transpose(-2, -1)` | Flips a table's last two directions (rows ↔ columns), so `@` can match every question with every label. |
| `torch.tril` | Keeps the lower-left triangle of a table: seat 3 may see seats 0–3. Used to build the mask. |
| `masked_fill` | Replaces the masked spots with a value (here −∞). |
| `torch.arange(8)` | The numbers `[0, 1, …, 7]`: the seat numbers. |
| `torch.stack` | Stacks several tensors into one (4 chunks → a 4 × 8 table). |
| `torch.cat` | Puts tensors side by side (4 head reports of 8 → 32). |
| `.view(-1, V)` | Reshapes without changing the numbers: (32, 8, 75) → (256, 75), one row per question. |
| `.numel()` | How many numbers a tensor holds. |
| `.item()` / `.tolist()` | A one-number tensor → a Python number; a tensor → a Python list. |
| `.detach()` / `torch.no_grad()` | "Just reading, not training": PyTorch doesn't track nudges. |
| `F.cross_entropy` | Softmax + −log(probability of the right answer), averaged: the loss in one call. |
| `F.softmax` | Logits → probabilities. |
| `torch.multinomial` | Pull a marble: pick an item at random using the probabilities as weights. |
| `nn.ModuleList([...])` | A list of parts (heads, blocks) that PyTorch knows about, so their tables get nudged too. A plain Python list would be ignored by the optimizer. |
| `model.train()` / `model.eval()` | Switch dropout on (training) / off (measuring the loss, writing). |
| `model.state_dict()` | Every learned table of the model, by name: what gets saved. |
| `torch.save` / `torch.load` | Write to / read from a file. `model.load_state_dict(...)` puts the saved numbers back into a fresh model. |
| **Checkpoint** | A saved trained model (e.g. `checkpoints/alice/pretrained.pt`, 265 KB: 57,419 numbers + the vocabulary), so later steps don't have to train again. |
| **Tiny GPT** | Our Step 5 model: 4 blocks of (layer norm → 4 heads → layer norm → thinking layer), context 64, dropout 0.1, 57,419 learned numbers, val loss 1.546. |
