"""Interactive chat with a trained morigo_tiny_32m checkpoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from console import configure_console
from chat_format import encode_chat_prompt
from special_tokens import END_ID, EOS_ID, PAD_ID
from trainer_utils import (
    load_model_from_checkpoint,
    load_tokenizer,
    resolve_device,
    set_seed,
    validate_tokenizer_vocab,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="output/sft/latest.pt")
    parser.add_argument("--tokenizer", default="")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--system", default="")
    parser.add_argument("--question", default="")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def resolve_tokenizer_path(
    checkpoint_path: str | Path,
    checkpoint: dict,
    override: str,
) -> Path:
    if override:
        return Path(override)

    checkpoint_dir = Path(checkpoint_path).parent
    stored = Path(checkpoint["tokenizer_path"])
    if not stored.is_absolute():
        checkpoint_relative = checkpoint_dir / stored
        if checkpoint_relative.exists():
            return checkpoint_relative
    if stored.exists():
        return stored

    bundled = checkpoint_dir / "tokenizer" / "tokenizer.json"
    if bundled.exists():
        return bundled
    return stored


def main() -> None:
    configure_console()
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    model, config, checkpoint = load_model_from_checkpoint(
        args.checkpoint,
        device,
    )

    tokenizer_path = resolve_tokenizer_path(
        args.checkpoint,
        checkpoint,
        args.tokenizer,
    )
    tokenizer = load_tokenizer(tokenizer_path)
    validate_tokenizer_vocab(tokenizer, config)

    print("sammak_llm chat")
    print("Type /clear to reset conversation, or exit/quit to stop.")
    print("This works only as well as its tokenizer, data, and training.")

    def initial_messages() -> list[dict[str, str]]:
        if args.system.strip():
            return [{"role": "system", "content": args.system}]
        return []

    messages = initial_messages()

    def answer(question: str) -> str:
        turn_messages = [
            *messages,
            {"role": "user", "content": question},
        ]
        prompt_ids = encode_chat_prompt(tokenizer, turn_messages)
        available = config.max_seq_len - len(prompt_ids)
        if available <= 0:
            raise ValueError(
                "prompt is already at max_seq_len; start a new conversation"
            )

        input_ids = torch.tensor(
            [prompt_ids],
            dtype=torch.long,
            device=device,
        )
        generated = model.generate(
            input_ids,
            max_new_tokens=min(args.max_new_tokens, available),
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            eos_token_id=[END_ID, EOS_ID],
            use_cache=True,
        )
        new_ids = generated[0, len(prompt_ids) :].tolist()
        new_ids = [token_id for token_id in new_ids if token_id != PAD_ID]
        text = tokenizer.decode(
            new_ids,
            skip_special_tokens=True,
        ).strip()
        messages.extend(
            [
                {"role": "user", "content": question},
                {"role": "assistant", "content": text},
            ]
        )
        return text

    if args.question:
        print("You:", args.question)
        print("Model:", answer(args.question))
        return

    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if question.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break
        if question.lower() in {"/clear", "/reset"}:
            messages = initial_messages()
            print("Conversation cleared.")
            continue
        if not question:
            continue
        try:
            response = answer(question)
        except ValueError as error:
            print("Error:", error)
            if len(messages) > len(initial_messages()):
                print("Tip: type /clear to reset the conversation history.")
            continue
        print("Model:", response)


if __name__ == "__main__":
    main()
