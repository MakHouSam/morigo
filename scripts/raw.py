"""Readers for the small raw-data formats used by this project."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence

from chat_format import conversation_text


SUPPORTED_SUFFIXES = {".txt", ".jsonl"}


@dataclass(frozen=True)
class RawDocument:
    source: Path
    text: str


def collect_input_files(inputs: Sequence[str | Path]) -> list[Path]:
    files: list[Path] = []
    for raw_input in inputs:
        path = Path(raw_input)
        if not path.exists():
            raise FileNotFoundError(f"input path does not exist: {path}")
        if path.is_dir():
            files.extend(
                child
                for child in sorted(path.rglob("*"))
                if child.is_file() and child.suffix.lower() in SUPPORTED_SUFFIXES
            )
        elif path.suffix.lower() in SUPPORTED_SUFFIXES:
            files.append(path)
        else:
            raise ValueError(
                f"unsupported input file {path}; use .txt or .jsonl"
            )
    if not files:
        raise ValueError("no .txt or .jsonl input files were found")
    return files


def _jsonl_documents(path: Path) -> Iterator[RawDocument]:
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                sample = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"invalid JSON in {path} at line {line_number}: {error}"
                ) from error

            if isinstance(sample.get("text"), str):
                text = sample["text"]
            else:
                messages = sample.get("conversations", sample.get("messages"))
                if not isinstance(messages, list):
                    raise ValueError(
                        f"{path} line {line_number} must contain "
                        "'text' or a messages list"
                    )
                text = conversation_text(messages)

            if text.strip():
                yield RawDocument(source=path, text=text)


def _text_documents(path: Path) -> Iterator[RawDocument]:
    text = path.read_text(encoding="utf-8", errors="replace")
    pieces = re.split(r"\n\s*\n|<\|endoftext\|>", text)
    for piece in pieces:
        piece = piece.strip()
        if piece:
            yield RawDocument(source=path, text=piece)


def iter_documents(inputs: Sequence[str | Path]) -> Iterator[RawDocument]:
    for path in collect_input_files(inputs):
        if path.suffix.lower() == ".jsonl":
            yield from _jsonl_documents(path)
        else:
            yield from _text_documents(path)


def iter_texts(inputs: Sequence[str | Path]) -> Iterable[str]:
    for document in iter_documents(inputs):
        yield document.text
