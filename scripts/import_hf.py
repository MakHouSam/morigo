"""Download selected Hugging Face datasets and convert them to project JSONL.

Only one source is downloaded at a time. Parquet files are read in batches so
this script does not need to load a whole shard into memory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Sequence

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from console import configure_console


@dataclass(frozen=True)
class DatasetSource:
    key: str
    repo_id: str
    filename: str
    kind: str
    language: str
    license_name: str
    text_field: str = ""
    title_field: str = ""

    @property
    def page_url(self) -> str:
        return f"https://huggingface.co/datasets/{self.repo_id}"


SOURCES = {
    source.key: source
    for source in (
        DatasetSource(
            key="tinystories-zh",
            repo_id="RobinChen2001/TinyStories-Zh-2M",
            filename="data/train-00000-of-00003.parquet",
            kind="parquet-pretrain",
            language="zh",
            license_name="MIT (dataset card); translated from TinyStories",
            text_field="text",
        ),
        DatasetSource(
            key="tinystories-en",
            repo_id="roneneldan/TinyStories",
            filename=(
                "data/train-00000-of-00004-2d5a1467fff1081b.parquet"
            ),
            kind="parquet-pretrain",
            language="en",
            license_name="CDLA-Sharing-1.0",
            text_field="text",
        ),
        DatasetSource(
            key="wikipedia-zh",
            repo_id="wikimedia/wikipedia",
            filename="20231101.zh/train-00002-of-00006.parquet",
            kind="parquet-pretrain",
            language="zh",
            license_name="CC-BY-SA-3.0 AND GFDL",
            text_field="text",
            title_field="title",
        ),
        DatasetSource(
            key="wikitext2-en",
            repo_id="Salesforce/wikitext",
            filename=(
                "wikitext-2-raw-v1/train-00000-of-00001.parquet"
            ),
            kind="parquet-pretrain",
            language="en",
            license_name="CC-BY-SA-3.0 AND GFDL",
            text_field="text",
        ),
        DatasetSource(
            key="alpaca-zh",
            repo_id="llamafactory/alpaca_gpt4_zh",
            filename="alpaca_gpt4_data_zh.json",
            kind="alpaca-json-sft",
            language="zh",
            license_name="Apache-2.0 (dataset card)",
        ),
        DatasetSource(
            key="dolly-en",
            repo_id="databricks/databricks-dolly-15k",
            filename="databricks-dolly-15k.jsonl",
            kind="dolly-jsonl-sft",
            language="en",
            license_name="CC-BY-SA-3.0",
        ),
    )
}


def print_sources() -> None:
    print("Available datasets:\n")
    for source in SOURCES.values():
        print(f"{source.key}")
        print(f"  dataset:  {source.repo_id}")
        print(f"  language: {source.language}")
        print(f"  license:  {source.license_name}")
        print(f"  task:     {source.kind}")
        print(f"  url:      {source.page_url}")
        print()


def download_source(
    source: DatasetSource,
    cache_dir: str | Path,
) -> Path:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        repo_id=source.repo_id,
        filename=source.filename,
        repo_type="dataset",
        cache_dir=str(cache_dir),
    )
    return Path(path)


def iter_parquet_rows(
    path: Path,
    columns: Sequence[str],
    batch_size: int = 1024,
) -> Iterator[dict]:
    try:
        import pyarrow.parquet as parquet
    except ImportError as error:
        raise RuntimeError(
            "Reading parquet files requires pyarrow. "
            "Run: python -m pip install pyarrow"
        ) from error

    parquet_file = parquet.ParquetFile(path)
    for batch in parquet_file.iter_batches(
        batch_size=batch_size,
        columns=list(columns),
    ):
        yield from batch.to_pylist()


def pretrain_records(
    source: DatasetSource,
    path: Path,
) -> Iterator[dict[str, str]]:
    columns = [source.text_field]
    if source.title_field:
        columns.append(source.title_field)

    for row in iter_parquet_rows(path, columns):
        text = str(row.get(source.text_field) or "").strip()
        title = str(row.get(source.title_field) or "").strip()
        if title and not text.startswith(title):
            text = f"{title}\n{text}"
        if text:
            yield {"text": text}


def alpaca_record(row: Mapping[str, object]) -> dict | None:
    instruction = str(row.get("instruction") or "").strip()
    extra_input = str(row.get("input") or "").strip()
    output = str(row.get("output") or "").strip()
    if not instruction or not output:
        return None

    question = instruction
    if extra_input:
        question = f"{question}\n\n{extra_input}"
    return {
        "conversations": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": output},
        ]
    }


def dolly_record(row: Mapping[str, object]) -> dict | None:
    instruction = str(row.get("instruction") or "").strip()
    context = str(row.get("context") or "").strip()
    response = str(row.get("response") or "").strip()
    if not instruction or not response:
        return None

    question = instruction
    if context:
        question = f"{question}\n\nContext:\n{context}"
    return {
        "conversations": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": response},
        ]
    }


def iter_sft_records(
    source: DatasetSource,
    path: Path,
) -> Iterator[dict]:
    if source.kind == "alpaca-json-sft":
        with open(path, "r", encoding="utf-8") as handle:
            rows = json.load(handle)
        if not isinstance(rows, list):
            raise ValueError(f"{path} must contain a JSON array")
        for row in rows:
            if isinstance(row, Mapping):
                record = alpaca_record(row)
                if record is not None:
                    yield record
        return

    if source.kind == "dolly-jsonl-sft":
        with open(path, "r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"invalid JSON in {path} at line {line_number}"
                    ) from error
                if isinstance(row, Mapping):
                    record = dolly_record(row)
                    if record is not None:
                        yield record
        return

    raise ValueError(f"unsupported SFT source kind: {source.kind}")


def record_text(record: Mapping[str, object]) -> str:
    if isinstance(record.get("text"), str):
        return str(record["text"])

    messages = record.get("conversations")
    if not isinstance(messages, list):
        return ""
    return "\n".join(
        str(message.get("content") or "")
        for message in messages
        if isinstance(message, Mapping)
    )


def write_jsonl(
    source: DatasetSource,
    input_path: Path,
    output_path: Path,
    max_records: int,
    min_chars: int,
    deduplicate: bool,
    overwrite: bool,
) -> dict:
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"output already exists: {output_path}; pass --overwrite"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    seen: set[str] = set()
    written = 0
    skipped_short = 0
    skipped_duplicate = 0

    if source.kind == "parquet-pretrain":
        records: Iterable[dict] = pretrain_records(source, input_path)
    else:
        records = iter_sft_records(source, input_path)

    try:
        with open(temporary_path, "w", encoding="utf-8") as handle:
            for record in records:
                text = record_text(record)
                if len(text.strip()) < min_chars:
                    skipped_short += 1
                    continue

                fingerprint = hashlib.sha256(
                    " ".join(text.split()).encode("utf-8")
                ).hexdigest()
                if deduplicate and fingerprint in seen:
                    skipped_duplicate += 1
                    continue
                seen.add(fingerprint)

                handle.write(
                    json.dumps(record, ensure_ascii=False) + "\n"
                )
                written += 1
                if max_records > 0 and written >= max_records:
                    break
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    if written == 0:
        temporary_path.unlink(missing_ok=True)
        raise ValueError("no records were written")

    temporary_path.replace(output_path)
    metadata = {
        "dataset": source.repo_id,
        "dataset_file": source.filename,
        "dataset_url": source.page_url,
        "license": source.license_name,
        "language": source.language,
        "task": source.kind,
        "records": written,
        "skipped_short": skipped_short,
        "skipped_duplicate": skipped_duplicate,
        "min_chars": min_chars,
        "max_records": max_records,
    }
    metadata_path = output_path.with_suffix(
        output_path.suffix + ".meta.json"
    )
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download one selected Hugging Face dataset and convert it "
            "to JSONL."
        )
    )
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--source", choices=sorted(SOURCES))
    parser.add_argument("--output")
    parser.add_argument("--cache-dir", default="data/hf_cache")
    parser.add_argument(
        "--max-records",
        type=int,
        default=100_000,
        help="0 means no limit; defaults to 100000",
    )
    parser.add_argument("--min-chars", type=int, default=40)
    parser.add_argument(
        "--keep-duplicates",
        action="store_true",
        help="Keep exact normalized duplicates.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    configure_console()
    args = parse_args()
    if args.list:
        print_sources()
        return
    if not args.source or not args.output:
        raise SystemExit("--source and --output are required unless --list")
    if args.max_records < 0:
        raise ValueError("--max-records must be zero or positive")
    if args.min_chars < 0:
        raise ValueError("--min-chars must be zero or positive")

    source = SOURCES[args.source]
    output_path = Path(args.output)
    print("Downloading source:")
    print("  dataset:", source.repo_id)
    print("  file:   ", source.filename)
    print("  license:", source.license_name)
    input_path = download_source(source, args.cache_dir)

    metadata = write_jsonl(
        source,
        input_path,
        output_path,
        max_records=args.max_records,
        min_chars=args.min_chars,
        deduplicate=not args.keep_duplicates,
        overwrite=args.overwrite,
    )
    print("\nWrote JSONL:")
    print("  output:  ", output_path.resolve())
    print("  records: ", metadata["records"])
    print("  skipped short:", metadata["skipped_short"])
    print("  skipped duplicate:", metadata["skipped_duplicate"])
    print(
        "  metadata:",
        output_path.with_suffix(output_path.suffix + ".meta.json").resolve(),
    )


if __name__ == "__main__":
    main()
