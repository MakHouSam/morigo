"""Special tokens shared by tokenizer training, data, training, and inference."""

from __future__ import annotations

SPECIAL_TOKENS = [
    "<pad>",
    "<bos>",
    "<eos>",
    "<system>",
    "<user>",
    "<assistant>",
    "<end>",
]

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
SYSTEM_ID = 3
USER_ID = 4
ASSISTANT_ID = 5
END_ID = 6

ROLE_TO_TOKEN = {
    "system": "<system>",
    "user": "<user>",
    "assistant": "<assistant>",
}

ROLE_TO_ID = {
    "system": SYSTEM_ID,
    "user": USER_ID,
    "assistant": ASSISTANT_ID,
}
