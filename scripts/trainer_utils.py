"""Shared runtime, checkpoint, and learning-rate helpers."""

from __future__ import annotations

import json
import math
import random
import shutil
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tokenizers import Tokenizer
from torch import nn
from torch.utils.data import DataLoader

from lora import apply_lora, merge_lora
from model_base import BaseConfig, BaseForCausalLM


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but this PyTorch build cannot see a GPU"
        )
    return device


def resolve_dtype(requested: str, device: torch.device) -> torch.dtype:
    if requested == "float32":
        return torch.float32
    if requested == "float16":
        if device.type != "cuda":
            raise ValueError("float16 autocast is intended for CUDA")
        return torch.float16
    if requested == "bfloat16":
        return torch.bfloat16
    if requested != "auto":
        raise ValueError(f"unsupported dtype: {requested}")

    if device.type != "cuda":
        return torch.float32
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def autocast_context(device: torch.device, dtype: torch.dtype):
    if device.type == "cuda" and dtype != torch.float32:
        return torch.autocast(device_type="cuda", dtype=dtype)
    return nullcontext()


def make_grad_scaler(device: torch.device, dtype: torch.dtype):
    enabled = device.type == "cuda" and dtype == torch.float16
    return torch.amp.GradScaler("cuda", enabled=enabled)


def load_tokenizer(path: str | Path) -> Tokenizer:
    path = Path(path)
    if path.is_dir():
        path = path / "tokenizer.json"
    if not path.exists():
        raise FileNotFoundError(f"tokenizer not found: {path}")
    return Tokenizer.from_file(str(path))


def create_optimizer(
    model: nn.Module,
    learning_rate: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    decay = []
    no_decay = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.ndim >= 2:
            decay.append(parameter)
        else:
            no_decay.append(parameter)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=learning_rate,
        betas=(0.9, 0.95),
    )


def learning_rate_for_step(
    step: int,
    total_steps: int,
    warmup_steps: int,
    learning_rate: float,
    min_learning_rate: float,
) -> float:
    if total_steps <= 0:
        return learning_rate
    if warmup_steps > 0 and step < warmup_steps:
        return learning_rate * (step + 1) / warmup_steps

    decay_steps = max(total_steps - warmup_steps, 1)
    progress = min(max((step - warmup_steps) / decay_steps, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_learning_rate + cosine * (
        learning_rate - min_learning_rate
    )


def set_optimizer_lr(
    optimizer: torch.optim.Optimizer,
    learning_rate: float,
) -> None:
    for group in optimizer.param_groups:
        group["lr"] = learning_rate


def accumulation_group_size(
    batch_index: int,
    num_batches: int,
    grad_accum: int,
) -> int:
    """Return the number of micro-batches in the current update group."""

    if grad_accum <= 0:
        raise ValueError("grad_accum must be positive")
    group_start = (batch_index // grad_accum) * grad_accum
    return min(grad_accum, num_batches - group_start)


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    if trainable_only:
        return sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        )
    return sum(parameter.numel() for parameter in model.parameters())


def human_count(value: int) -> str:
    if value >= 1_000_000_000:
        return f"{value / 1_000_000_000:.2f}B"
    if value >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if value >= 1_000:
        return f"{value / 1_000:.2f}K"
    return str(value)


def copy_tokenizer_artifacts(
    tokenizer_path: str | Path,
    output_dir: str | Path,
) -> Path:
    source = Path(tokenizer_path)
    source_file = source / "tokenizer.json" if source.is_dir() else source
    if not source_file.exists():
        raise FileNotFoundError(f"tokenizer not found: {source_file}")

    destination_dir = Path(output_dir) / "tokenizer"
    destination_dir.mkdir(parents=True, exist_ok=True)
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ):
        candidate = source_file.parent / name
        if candidate.exists():
            shutil.copy2(candidate, destination_dir / name)
    return destination_dir


def write_model_config(
    config: BaseConfig,
    output_dir: str | Path,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_type": "morigo",
        "architecture": "BaseForCausalLM",
        **config.to_dict(),
    }
    (output_dir / "config.json").write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )


def save_checkpoint(
    path: str | Path,
    model: BaseForCausalLM,
    optimizer: torch.optim.Optimizer | None,
    scaler,
    config: BaseConfig,
    epoch: int,
    global_step: int,
    tokenizer_path: str | Path,
    extra: dict[str, Any] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer_reference = Path(tokenizer_path)
    if tokenizer_reference.is_absolute():
        tokenizer_value = str(tokenizer_reference.resolve())
    else:
        tokenizer_value = tokenizer_reference.as_posix()
    payload = {
        "format": "morigo_checkpoint_v1",
        "config": config.to_dict(),
        "model": {
            name: value.detach().cpu()
            for name, value in model.state_dict().items()
        },
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "epoch": epoch,
        "global_step": global_step,
        "tokenizer_path": tokenizer_value,
        "extra": extra or {},
    }
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(path)


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    checkpoint = torch.load(
        Path(path),
        map_location="cpu",
        weights_only=False,
    )
    if checkpoint.get("format") != "morigo_checkpoint_v1":
        raise ValueError("this is not a morigo checkpoint")
    return checkpoint


def lora_metadata_from_checkpoint(
    checkpoint: dict[str, Any],
) -> dict[str, Any] | None:
    """Recover the adapter layout from a saved wrapped model state."""

    state = checkpoint["model"]
    adapter_keys = [
        name for name in state if name.endswith(".lora_a.weight")
    ]
    if not adapter_keys:
        return None

    first_key = adapter_keys[0]
    rank = int(state[first_key].shape[0])
    targets = sorted(
        {
            name.split(".lora_a.weight", maxsplit=1)[0].rsplit(
                ".", maxsplit=1
            )[-1]
            for name in adapter_keys
        }
    )
    extra = checkpoint.get("extra") or {}
    training_args = extra.get("training_args") or {}
    alpha = extra.get(
        "lora_alpha",
        training_args.get("lora_alpha", float(rank)),
    )
    return {
        "rank": rank,
        "alpha": float(alpha),
        "targets": targets,
    }


def model_from_checkpoint_data(
    checkpoint: dict[str, Any],
    device: torch.device,
) -> tuple[BaseForCausalLM, BaseConfig, dict[str, Any]]:
    """Build a plain or LoRA-wrapped model from a checkpoint payload."""

    config = BaseConfig(**checkpoint["config"])
    model = BaseForCausalLM(config)
    lora_metadata = lora_metadata_from_checkpoint(checkpoint)
    if lora_metadata is not None:
        apply_lora(
            model,
            rank=lora_metadata["rank"],
            alpha=lora_metadata["alpha"],
            target_modules=lora_metadata["targets"],
            verbose=False,
        )
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return model, config, checkpoint


def load_model_from_checkpoint(
    path: str | Path,
    device: torch.device,
) -> tuple[BaseForCausalLM, BaseConfig, dict[str, Any]]:
    checkpoint = load_checkpoint(path)
    return model_from_checkpoint_data(checkpoint, device)


def merge_lora_checkpoint(
    input_path: str | Path,
    output_path: str | Path,
) -> Path:
    """Create a plain checkpoint with LoRA weights folded into the base."""

    checkpoint = load_checkpoint(input_path)
    model, config, _ = model_from_checkpoint_data(
        checkpoint,
        torch.device("cpu"),
    )
    merge_lora(model)
    output_path = Path(output_path)
    extra = dict(checkpoint.get("extra") or {})
    extra["merged_from"] = str(Path(input_path).resolve())
    extra["mode"] = "merged"
    save_checkpoint(
        output_path,
        model,
        optimizer=None,
        scaler=None,
        config=config,
        epoch=int(checkpoint["epoch"]),
        global_step=int(checkpoint["global_step"]),
        tokenizer_path=checkpoint["tokenizer_path"],
        extra=extra,
    )
    print("saved merged checkpoint", output_path)
    return output_path


@torch.no_grad()
def evaluate_loss(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    dtype: torch.dtype,
    max_batches: int = 0,
) -> float:
    was_training = model.training
    model.eval()
    losses = []
    for batch_index, batch in enumerate(loader):
        if max_batches and batch_index >= max_batches:
            break
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(
            device,
            non_blocking=True,
        )
        labels = batch["labels"].to(device, non_blocking=True)
        with autocast_context(device, dtype):
            output = model(
                input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
        if output.loss is not None:
            losses.append(float(output.loss.detach()))
    model.train(was_training)
    if not losses:
        return float("nan")
    return sum(losses) / len(losses)


def validate_tokenizer_vocab(
    tokenizer: Tokenizer,
    config: BaseConfig,
) -> None:
    tokenizer_size = tokenizer.get_vocab_size()
    if tokenizer_size > config.vocab_size:
        raise ValueError(
            f"tokenizer has {tokenizer_size} tokens but the model only has "
            f"{config.vocab_size} embedding rows"
        )
    if tokenizer.token_to_id("<pad>") != config.pad_token_id:
        raise ValueError("tokenizer PAD id does not match model config")
    if tokenizer.token_to_id("<bos>") != config.bos_token_id:
        raise ValueError("tokenizer BOS id does not match model config")
    if tokenizer.token_to_id("<eos>") != config.eos_token_id:
        raise ValueError("tokenizer EOS id does not match model config")
