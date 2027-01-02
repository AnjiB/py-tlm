"""Ask the tiny GPT through vLLM's OpenAI-compatible API, with the official OpenAI client.

Serving, see vllm/README.md. Start the server first (docker compose -f vllm/compose.yaml up -d), then:

    uv run --with openai vllm/client.py                          # a few questions
    uv run --with openai vllm/client.py "what opens the secret gate"
    uv run --with openai vllm/client.py --stream "who is luna"   # characters arrive one by one
    uv run --with openai vllm/client.py --temperature 1 "Who is Pip?"

The same request any OpenAI app sends: POST /v1/chat/completions with a list of messages.
vLLM applies the chat template (tidy-up + "Question: …\\nAnswer: "), runs the model, and
stops at the blank line because we ask it to with stop=["\\n\\n"].
"""

import argparse

from openai import OpenAI

STOP = ["\n\n"]            # every answer ends with a blank line; the model has no end token
QUESTIONS = ["Who is Luna?", "what opens the secret gate", "How many squirrels were there?", "How do fish swim?"]


def main() -> None:
    p = argparse.ArgumentParser(description="Ask the tiny GPT served by vLLM.")
    p.add_argument("question", nargs="*", help="one question; leave out for a few examples")
    p.add_argument("--url", default="http://localhost:8010/v1", help="the server (default: %(default)s)")
    p.add_argument("--model", default="tinygpt", help="the served model name (default: %(default)s)")
    p.add_argument("--temperature", type=float, default=0.0, help="0 = always the best guess (default)")
    p.add_argument("--stream", action="store_true", help="print the answer as it is written")
    args = p.parse_args()

    client = OpenAI(base_url=args.url, api_key="not-needed")   # local vLLM checks no key
    print("models on the server:", [m.id for m in client.models.list()])
    for question in [" ".join(args.question)] if args.question else QUESTIONS:
        messages = [{"role": "user", "content": question}]
        print(f"You:   {question}")
        print("Model: ", end="", flush=True)
        reply = client.chat.completions.create(model=args.model, messages=messages, stop=STOP,
                                               temperature=args.temperature, stream=args.stream)
        # A BPE model's answer starts with the space of its first piece (" A little…"): drop it.
        if args.stream:
            started = False
            for chunk in reply:
                text = (chunk.choices[0].delta.content or "") if chunk.choices else ""
                if not started:
                    text = text.lstrip()
                    started = bool(text)
                print(text, end="", flush=True)
            print()
        else:
            print(reply.choices[0].message.content.strip())


if __name__ == "__main__":
    main()
