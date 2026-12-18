"""Convert raw text documents into document-aligned token samples.

Each stored sample belongs to exactly one document. Long documents are split
into BOS/EOS-wrapped windows; shorter documents remain separate samples. This
avoids quietly gluing unrelated documents together.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
from tqdm import tqdm

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from raw import iter_documents
from console import configure_console
from special_tokens import BOS_ID, EOS_ID


def flush_tokens(handle, buffer: list[int]) -> None:
    if not buffer:
        return
    values = np.asarray(buffer, dtype="<u4")
    handle.write(values.tobytes())
    buffer.clear()


def main() -> None:
    configure_console()
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", nargs="+", required=True)
    parser.add_argument(
        "--tokenizer",
        default="tokenizer/my_tokenizer/tokenizer.json",
    )
    parser.add_argument("--output-dir", default="data/tokenized/pretrain")
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--max-documents", type=int, default=0)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace tokens.bin, lengths.npy, and metadata.json.",
    )
    args = parser.parse_args()

    if args.max_seq_len < 3:
        raise ValueError("max_seq_len must be at least 3")

    tokenizer = Tokenizer.from_file(args.tokenizer)
    if tokenizer.token_to_id("<bos>") != BOS_ID:
        raise ValueError("tokenizer BOS id does not match the model config")
    if tokenizer.token_to_id("<eos>") != EOS_ID:
        raise ValueError("tokenizer EOS id does not match the model config")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tokens_path = output_dir / "tokens.bin"
    lengths_path = output_dir / "lengths.npy"
    metadata_path = output_dir / "metadata.json"
    outputs = [tokens_path, lengths_path, metadata_path]

    if any(path.exists() for path in outputs) and not args.overwrite:
        raise FileExistsError(
            f"{output_dir} already contains prepared data; pass --overwrite"
        )
    if args.overwrite:
        for path in outputs:
            if path.exists():
                path.unlink()

    lengths: list[int] = []
    token_buffer: list[int] = []
    document_count = 0
    total_tokens = 0
    max_body_len = args.max_seq_len - 2

    with open(tokens_path, "wb") as tokens_file:
        doc_stream = tqdm(
            iter_documents(args.input),
            total=args.max_documents if args.max_documents > 0 else None,
            desc="Tokenizing",
            unit="doc",
            dynamic_ncols=True,
        )
        for document in doc_stream:
            if args.max_documents and document_count >= args.max_documents:
                break
            body_ids = tokenizer.encode(
                document.text,
                add_special_tokens=False,
            ).ids
            if not body_ids:
                continue

            for start in range(0, len(body_ids), max_body_len):
                body_chunk = body_ids[start : start + max_body_len]
                sample = [BOS_ID, *body_chunk, EOS_ID]
                lengths.append(len(sample))
                token_buffer.extend(sample)
                total_tokens += len(sample)
                if len(token_buffer) >= 1_000_000:
                    flush_tokens(tokens_file, token_buffer)

            document_count += 1

        flush_tokens(tokens_file, token_buffer)

    if not lengths:
        raise ValueError("no tokenized samples were produced")

    np.save(lengths_path, np.asarray(lengths, dtype=np.int64))
    metadata = {
        "format": "document_windows_v1",
        "tokenizer": str(Path(args.tokenizer).resolve()),
        "max_seq_len": args.max_seq_len,
        "sample_count": len(lengths),
        "source_document_count": document_count,
        "total_tokens": total_tokens,
        "token_dtype": "uint32",
        "cross_document_packing": False,
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("\nPrepared pretraining data")
    print("  documents:", document_count)
    print("  samples:", len(lengths))
    print("  tokens:", total_tokens)
    print("  max sample length:", max(lengths))
    print("  output:", output_dir.resolve())


if __name__ == "__main__":
    main()
