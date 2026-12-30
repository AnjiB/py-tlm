"""Step 6.4: chat(). Ask the fine-tuned (or RL) tiny GPT questions in your terminal.

Post-training, see character/README.md, "6.4 chat()".

    uv run character/step6_chat.py                    # type questions; exit, an empty line or Ctrl-D stops
    uv run character/step6_chat.py "Who is Luna?"     # one question, one answer
    uv run character/step6_chat.py --rl               # chat with the RL model (step 7) instead
    uv run character/step6_chat.py --config configs/luna-ctx128.toml --rl

What chat() does, every time you press Enter:
  1. tidies the question the way every training question looks: capital first letter,
     "?" at the end (all 196 training questions have both; without them it answers badly),
     and names with their capitals back: "who is luna" → "Who is Luna?" (common/qa.py)
     and checks every character is one the model knows (its vocabulary)
  2. wraps your text in the training format:  "Question: <your text>\\nAnswer: "
  3. lets the model write, always picking its best guess, until the blank line
  4. shows you only the answer
No search, no lookup: the answer comes only from the model's learned weights.
"""

from common.config import load_run, parser
from common.model import load_checkpoint
from common.qa import find_names, prompt, tidy
from step6_finetune import answer


def chat(model, char_to_id, id_to_char, names, question: str) -> str:
    question = tidy(question, names)
    unknown = sorted({ch for ch in question if ch not in char_to_id})
    if unknown:
        return f"(I can't read these characters: {' '.join(unknown)}. Please type it another way.)"
    reply = answer(model, question, char_to_id, id_to_char)
    longest = model.context_length - len(prompt(""))       # the wrapper takes 19 characters
    if len(question) > longest:
        reply += f"   (note: only the last {longest} characters of a question fit in what I can see)"
    return reply


def main() -> None:
    p = parser("Step 6.4: ask the fine-tuned or RL model your own questions.")
    p.add_argument("--rl", action="store_true", help="use the RL model (step 7) instead of the fine-tuned one")
    p.add_argument("question", nargs="*", help="one question; leave out to chat")
    args = p.parse_args()
    run = load_run(args.config)
    model, saved = load_checkpoint(run.rl_model if args.rl else run.finetuned)
    char_to_id = saved["char_to_id"]
    id_to_char = {i: ch for ch, i in char_to_id.items()}
    names = find_names([f for f in (run.qa_train, run.rl) if f])     # the names it was trained on
    if args.question:
        print(chat(model, char_to_id, id_to_char, names, " ".join(args.question)))
        return
    print(f"[{run.name}, {'RL' if args.rl else 'fine-tuned'} model] Ask me a question. "
          "Type exit (or an empty line, Ctrl-D, Ctrl-C) to stop.\n")
    while True:
        try:
            question = input("You: ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question.strip().lower() in {"", "exit", "quit", "bye"}:
            break
        print("Model:", chat(model, char_to_id, id_to_char, names, question), "\n")


if __name__ == "__main__":
    main()
