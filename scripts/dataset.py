"""PyTorch datasets for pretraining and supervised fine-tuning."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from chat_format import encode_sft_conversation
from special_tokens import PAD_ID


class PretrainDataset(Dataset):
    """Read document-aligned samples prepared by data.prepare_pretrain."""

    def __init__(
        self,
        data_dir: str | Path,
        max_seq_len: int,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.max_seq_len = max_seq_len
        self.lengths = np.load(self.data_dir / "lengths.npy")
        self.tokens = np.memmap(
            self.data_dir / "tokens.bin",
            dtype="<u4",
            mode="r",
        )
        self.offsets = np.empty(len(self.lengths) + 1, dtype=np.int64)
        self.offsets[0] = 0
        np.cumsum(self.lengths, out=self.offsets[1:])
        if int(self.offsets[-1]) != len(self.tokens):
            raise ValueError(
                "tokens.bin size does not match lengths.npy; "
                "prepare the dataset again"
            )
        if len(self.lengths) and int(self.lengths.max()) > max_seq_len:
            raise ValueError("prepared sample is longer than max_seq_len")

    def __len__(self) -> int:
        return len(self.lengths)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        start = int(self.offsets[index])
        end = int(self.offsets[index + 1])
        token_ids = np.asarray(self.tokens[start:end], dtype=np.int64)

        input_ids = np.full(self.max_seq_len, PAD_ID, dtype=np.int64)
        attention_mask = np.zeros(self.max_seq_len, dtype=np.int64)
        input_ids[: len(token_ids)] = token_ids
        attention_mask[: len(token_ids)] = 1

        labels = input_ids.copy()
        labels[attention_mask == 0] = -100

        return {
            "input_ids": torch.from_numpy(input_ids),
            "attention_mask": torch.from_numpy(attention_mask),
            "labels": torch.from_numpy(labels),
        }


class SFTDataset(Dataset):
    """JSONL chat data with assistant-only loss labels."""

    def __init__(
        self,
        data_path: str | Path,
        tokenizer,
        max_seq_len: int,
    ) -> None:
        self.data_path = Path(data_path)
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.samples: list[tuple[list[int], list[int]]] = []
        skipped_no_target = 0

        with open(self.data_path, "r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    sample = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"invalid JSON in {self.data_path} at line "
                        f"{line_number}: {error}"
                    ) from error
                messages = sample.get(
                    "conversations",
                    sample.get("messages"),
                )
                if not isinstance(messages, list) or not messages:
                    raise ValueError(
                        f"{self.data_path} line {line_number} must contain "
                        "a non-empty conversations list"
                    )
                ids, labels = encode_sft_conversation(
                    self.tokenizer,
                    messages,
                    self.max_seq_len,
                )
                if len(ids) != len(labels):
                    raise RuntimeError("SFT input and label lengths differ")
                if not any(label != -100 for label in labels):
                    skipped_no_target += 1
                    continue
                self.samples.append((ids, labels))

        if skipped_no_target > 0:
            print(
                f"Skipped {skipped_no_target} SFT sample(s) with no "
                f"assistant target within max_seq_len={self.max_seq_len}."
            )
        if not self.samples:
            raise ValueError(
                f"no valid chat samples with assistant targets found in {self.data_path}"
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        # For SFT: inside `__init__`, the tokenizer converts the text into `ids` and, at the same time, 
        # generates `labels` according to the conversation roles; both are stored in `samples`. 
        # Then `__getitem__` only adds padding and builds the attention mask.
        ids, labels = self.samples[index]

        padded_ids = ids + [PAD_ID] * (self.max_seq_len - len(ids))
        padded_labels = labels + [-100] * (self.max_seq_len - len(labels))
        attention_mask = [1] * len(ids) + [0] * (
            self.max_seq_len - len(ids)
        )

        return {
            "input_ids": torch.tensor(padded_ids, dtype=torch.long),
            "attention_mask": torch.tensor(
                attention_mask,
                dtype=torch.long,
            ),
            "labels": torch.tensor(padded_labels, dtype=torch.long),
        }
