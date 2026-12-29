"""Convert MiniMind SFT JSONL into Morigo's supported chat format."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from tokenizers import Tokenizer

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from chat_format import encode_sft_conversation


ALLOWED_ROLES = {"system", "user", "assistant"}


def has_payload(value) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip() not in {"", "[]", "null", "None"}
    return bool(value)


def clean_messages(raw):
    if not isinstance(raw, list) or not raw:
        return None, "bad_format"

    cleaned = []
    for message in raw:
        if not isinstance(message, dict):
            return None, "bad_format"

        role = message.get("role")
        content = message.get("content")
        if (
            role not in ALLOWED_ROLES
            or not isinstance(content, str)
            or not content.strip()
        ):
            return None, "bad_format"

        if any(
            has_payload(message.get(key))
            for key in ("tools", "tool_calls", "reasoning_content")
        ):
            return None, "tool_or_reasoning"

        cleaned.append({"role": role, "content": content})

    if not any(message["role"] == "assistant" for message in cleaned):
        return None, "no_assistant"
    return cleaned, None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--max-seq-len", type=int, default=768)
    parser.add_argument("--max-samples", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.max_seq_len < 3:
        raise ValueError("max_seq_len must be at least 3")
    if args.max_samples <= 0:
        raise ValueError("max_samples must be positive")

    tokenizer = Tokenizer.from_file(args.tokenizer)
    rng = random.Random(args.seed)

    lines = 0
    valid = 0
    rejected = {
        "bad_format": 0,
        "tool_or_reasoning": 0,
        "no_assistant": 0,
        "too_long": 0,
    }
    reservoir: list[dict] = []

    with open(args.input, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            lines += 1

            try:
                sample = json.loads(line)
            except json.JSONDecodeError:
                rejected["bad_format"] += 1
                continue
            if not isinstance(sample, dict):
                rejected["bad_format"] += 1
                continue

            raw = sample.get("conversations", sample.get("messages"))
            messages, reason = clean_messages(raw)
            if messages is None:
                rejected[reason] += 1
                continue

            ids, _ = encode_sft_conversation(
                tokenizer,
                messages,
                max_seq_len=10**9,
            )
            if len(ids) > args.max_seq_len:
                rejected["too_long"] += 1
                continue

            valid += 1
            record = {"conversations": messages}
            if len(reservoir) < args.max_samples:
                reservoir.append(record)
            else:
                slot = rng.randrange(valid)
                if slot < args.max_samples:
                    reservoir[slot] = record

    if not reservoir:
        raise RuntimeError("no valid SFT samples were found")

    rng.shuffle(reservoir)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        for record in reservoir:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"lines read: {lines}")
    print(f"valid within max_seq_len={args.max_seq_len}: {valid}")
    print(f"written: {len(reservoir)} (reservoir sample, seed={args.seed})")
    print("rejected:", rejected)


if __name__ == "__main__":
    main()
