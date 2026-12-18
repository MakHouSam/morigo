"""A deliberately small chat format for the model."""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

from special_tokens import (
    ASSISTANT_ID,
    BOS_ID,
    END_ID,
    EOS_ID,
    ROLE_TO_ID,
)


def _validate_message(message: Mapping[str, str]) -> tuple[str, str]:
    role = str(message.get("role", "")).strip()
    content = str(message.get("content", ""))
    if role not in ROLE_TO_ID:
        raise ValueError(f"unsupported chat role: {role!r}")
    return role, content


def _encode_text(tokenizer, text: str) -> list[int]:
    return list(tokenizer.encode(text, add_special_tokens=False).ids)


def encode_chat_prompt(
    tokenizer,
    messages: Sequence[Mapping[str, str]],
) -> list[int]:
    """Encode chat history and leave the assistant header open for generation."""

    ids = [BOS_ID]
    for message in messages:
        role, content = _validate_message(message)
        ids.append(ROLE_TO_ID[role])
        ids.extend(_encode_text(tokenizer, "\n" + content))
        ids.append(END_ID)
        ids.extend(_encode_text(tokenizer, "\n"))
    ids.append(ASSISTANT_ID)
    ids.extend(_encode_text(tokenizer, "\n"))
    return ids


def encode_sft_conversation(
    tokenizer,
    messages: Sequence[Mapping[str, str]],
    max_seq_len: int,
) -> tuple[list[int], list[int]]:
    """Encode a conversation and train only on assistant responses.

    Label masking is aligned with the input ids. The model performs the
    next-token shift internally, so the first answer token must keep its label
    even though the token before it belongs to the prompt.
    """

    ids = [BOS_ID]
    labels = [-100]
    last_role = None

    for message in messages:
        role, content = _validate_message(message)
        is_assistant = role == "assistant"
        last_role = role

        ids.append(ROLE_TO_ID[role])
        labels.append(-100)

        prefix_ids = _encode_text(tokenizer, "\n")
        ids.extend(prefix_ids)
        labels.extend([-100] * len(prefix_ids))

        content_ids = _encode_text(tokenizer, content)
        ids.extend(content_ids)
        labels.extend(content_ids if is_assistant else [-100] * len(content_ids))

        ids.append(END_ID)
        labels.append(END_ID if is_assistant else -100)

        newline_ids = _encode_text(tokenizer, "\n")
        ids.extend(newline_ids)
        labels.extend([-100] * len(newline_ids))

    ids.append(EOS_ID)
    labels.append(EOS_ID if last_role == "assistant" else -100)

    if len(ids) > max_seq_len:
        ids = ids[:max_seq_len]
        labels = labels[:max_seq_len]

    return ids, labels


def conversation_text(messages: Iterable[Mapping[str, str]]) -> str:
    """Return a readable text form used when training a tokenizer."""

    lines = []
    for message in messages:
        role, content = _validate_message(message)
        lines.append(f"{role}: {content}")
    return "\n".join(lines)
