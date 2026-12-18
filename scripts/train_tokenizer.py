"""Train a byte-level BPE tokenizer for the model."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from console import configure_console
from raw import iter_texts
from special_tokens import (
    ASSISTANT_ID,
    BOS_ID,
    END_ID,
    EOS_ID,
    PAD_ID,
    SPECIAL_TOKENS,
    SYSTEM_ID,
    USER_ID,
)


def save_tokenizer_config(output_dir: Path, max_seq_len: int) -> None:
    config = {
        "add_bos_token": False,
        "add_eos_token": False,
        "bos_token": "<bos>",
        "eos_token": "<eos>",
        "unk_token": None,
        "pad_token": "<pad>",
        "clean_up_tokenization_spaces": False,
        "model_max_length": max_seq_len,
        "tokenizer_class": "PreTrainedTokenizerFast",
    }
    (output_dir / "tokenizer_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    special_map = {
        "bos_token": "<bos>",
        "eos_token": "<eos>",
        "pad_token": "<pad>",
        "additional_special_tokens": [
            token
            for token in SPECIAL_TOKENS
            if token not in {"<bos>", "<eos>", "<pad>"}
        ],
    }
    (output_dir / "special_tokens_map.json").write_text(
        json.dumps(special_map, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    configure_console()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="One or more .txt/.jsonl files, or directories containing them.",
    )
    parser.add_argument(
        "--output-dir",
        default="tokenizer/my_tokenizer",
        help="Directory for tokenizer.json and tokenizer config files.",
    )
    parser.add_argument("--vocab-size", type=int, default=16_000)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument(
        "--max-documents",
        type=int,
        default=0,
        help="0 uses all input documents.",
    )
    args = parser.parse_args()

    if args.vocab_size <= len(SPECIAL_TOKENS):
        raise ValueError("vocab_size must be larger than the special tokens")

    tokenizer = Tokenizer(models.BPE(unk_token=None))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        show_progress=True,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=SPECIAL_TOKENS,
    )

    document_count = 0

    def text_stream():
        nonlocal document_count
        for text in iter_texts(args.input):
            if args.max_documents and document_count >= args.max_documents:
                break
            document_count += 1
            yield text

    tokenizer.train_from_iterator(text_stream(), trainer=trainer)
    if document_count == 0:
        raise ValueError("no non-empty documents were found")

    expected_ids = {
        "<pad>": PAD_ID,
        "<bos>": BOS_ID,
        "<eos>": EOS_ID,
        "<system>": SYSTEM_ID,
        "<user>": USER_ID,
        "<assistant>": ASSISTANT_ID,
        "<end>": END_ID,
    }
    for token, expected_id in expected_ids.items():
        actual_id = tokenizer.token_to_id(token)
        if actual_id != expected_id:
            raise RuntimeError(
                f"special token {token!r} got id {actual_id}, "
                f"expected {expected_id}"
            )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(output_dir / "tokenizer.json"))
    save_tokenizer_config(output_dir, args.max_seq_len)

    samples = [
        "Hello, transformer.",
        "今天天氣很好，我們一起學 PyTorch。",
    ]
    print(f"\nDocuments used: {document_count}")
    print(f"Vocabulary size: {tokenizer.get_vocab_size()}")
    for sample in samples:
        encoding = tokenizer.encode(sample, add_special_tokens=False)
        decoded = tokenizer.decode(encoding.ids)
        print("\nSample:", sample)
        print("Pieces:", encoding.tokens)
        print("Ids:", encoding.ids)
        print("Round trip:", decoded)

    print(f"\nTokenizer saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
