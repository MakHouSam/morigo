"""Supervised fine-tuning with optional LoRA adapters."""

from __future__ import annotations

import argparse
import math
import random
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from dataset import SFTDataset
from console import configure_console
from lora import (
    DEFAULT_TARGET_MODULES,
    apply_lora,
    lora_state_dict,
)
from model_base import BaseConfig, BaseForCausalLM
from trainer_utils import (
    accumulation_group_size,
    autocast_context,
    copy_tokenizer_artifacts,
    count_parameters,
    create_optimizer,
    evaluate_loss,
    human_count,
    learning_rate_for_step,
    load_checkpoint,
    load_tokenizer,
    make_grad_scaler,
    merge_lora_checkpoint,
    resolve_device,
    resolve_dtype,
    save_checkpoint,
    set_optimizer_lr,
    set_seed,
    validate_tokenizer_vocab,
    write_model_config,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/morigo_tiny_32m.json")
    parser.add_argument(
        "--init-checkpoint",
        default="output/pretrain/latest.pt",
    )
    parser.add_argument("--data", default="data/rawdata/sft/sample.jsonl")
    parser.add_argument(
        "--tokenizer",
        default="tokenizer/my_tokenizer/tokenizer.json",
    )
    parser.add_argument("--output-dir", default="output/sft")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--min-learning-rate", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=-1)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--log-interval", type=int, default=5)
    parser.add_argument("--save-interval", type=int, default=100)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=["auto", "float32", "float16", "bfloat16"],
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--resume", default="")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--lora-rank", type=int, default=0)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument(
        "--lora-targets",
        default=",".join(DEFAULT_TARGET_MODULES),
    )
    return parser.parse_args()


def build_loaders(
    args: argparse.Namespace,
    tokenizer,
    max_seq_len: int,
) -> tuple[DataLoader, DataLoader | None]:
    dataset = SFTDataset(args.data, tokenizer, max_seq_len=max_seq_len)
    indices = list(range(len(dataset)))
    random.Random(args.seed).shuffle(indices)

    val_size = 0
    if args.val_ratio > 0 and len(indices) >= 10:
        val_size = max(1, int(len(indices) * args.val_ratio))
        val_size = min(val_size, len(indices) - 1)

    val_indices = indices[:val_size]
    train_indices = indices[val_size:]
    train_loader = DataLoader(
        Subset(dataset, train_indices),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = None
    if val_indices:
        val_loader = DataLoader(
            Subset(dataset, val_indices),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
    return train_loader, val_loader


def save_lora_artifact(
    output_dir: Path,
    model: BaseForCausalLM,
    config: BaseConfig,
    args: argparse.Namespace,
    global_step: int,
) -> None:
    payload = {
        "format": "morigo_lora_v1",
        "config": config.to_dict(),
        "rank": args.lora_rank,
        "alpha": args.lora_alpha,
        "targets": args.lora_targets.split(","),
        "global_step": global_step,
        "base_checkpoint": args.init_checkpoint,
        "lora": lora_state_dict(model),
    }
    path = output_dir / "lora.pt"
    torch.save(payload, path)
    print("saved", path)


def main() -> None:
    configure_console()
    args = parse_args()
    if args.grad_accum <= 0:
        raise ValueError("grad_accum must be positive")
    if args.init_checkpoint != "none" and not Path(
        args.init_checkpoint
    ).exists():
        raise FileNotFoundError(
            f"initial checkpoint not found: {args.init_checkpoint}"
        )

    set_seed(args.seed)
    device = resolve_device(args.device)
    dtype = resolve_dtype(args.dtype, device)
    scaler = make_grad_scaler(device, dtype)
    tokenizer = load_tokenizer(args.tokenizer)

    if args.init_checkpoint != "none":
        checkpoint = load_checkpoint(args.init_checkpoint)
        config = BaseConfig(**checkpoint["config"])
        requested_config = BaseConfig.from_json(args.config)
        if config.to_dict() != requested_config.to_dict():
            raise ValueError(
                "--config does not match the initial checkpoint config"
            )
    else:
        checkpoint = None
        config = BaseConfig.from_json(args.config)

    validate_tokenizer_vocab(tokenizer, config)
    train_loader, val_loader = build_loaders(
        args,
        tokenizer,
        config.max_seq_len,
    )

    model = BaseForCausalLM(config)
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable()

    if args.lora_rank > 0:
        if checkpoint is None:
            raise ValueError("LoRA training requires --init-checkpoint")
        targets = [
            item.strip()
            for item in args.lora_targets.split(",")
            if item.strip()
        ]
        apply_lora(
            model,
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            target_modules=targets,
        )

    # LoRA creates new modules, so move the fully wrapped model afterward.
    model.to(device)
    optimizer = create_optimizer(
        model,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    start_epoch = 0
    global_step = 0
    if args.resume:
        resume = load_checkpoint(args.resume)
        if resume["config"] != config.to_dict():
            raise ValueError("resume checkpoint config does not match")
        model.load_state_dict(resume["model"])
        if resume.get("optimizer") is not None:
            optimizer.load_state_dict(resume["optimizer"])
        if resume.get("scaler") is not None:
            scaler.load_state_dict(resume["scaler"])
        start_epoch = int(resume["epoch"])
        global_step = int(resume["global_step"])
        model.to(device)
        print(f"Resumed from {args.resume} at step {global_step}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_model_config(config, output_dir)
    copy_tokenizer_artifacts(args.tokenizer, output_dir)

    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    planned_steps = (
        args.max_steps
        if args.max_steps > 0
        else max(1, steps_per_epoch * args.epochs)
    )
    warmup_steps = args.warmup_steps
    if warmup_steps < 0:
        warmup_steps = int(planned_steps * args.warmup_ratio)

    mode = "LoRA SFT" if args.lora_rank > 0 else "full SFT"
    print(f"\n{mode} setup")
    print("  device:", device)
    print("  autocast dtype:", dtype)
    print("  train samples:", len(train_loader.dataset))
    print(
        "  validation samples:",
        len(val_loader.dataset) if val_loader is not None else 0,
    )
    print(
        "  total parameters:",
        human_count(count_parameters(model)),
    )
    print(
        "  trainable parameters:",
        human_count(count_parameters(model, trainable_only=True)),
    )
    print("  planned optimizer steps:", planned_steps)

    start_time = time.perf_counter()
    debug_printed = False
    stop_training = False

    with tqdm(
        total=max(planned_steps, global_step),
        initial=global_step,
        desc=mode,
        unit="step",
        dynamic_ncols=True,
    ) as progress:
        for epoch in range(start_epoch, args.epochs):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            for batch_index, batch in enumerate(train_loader):
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(
                    device,
                    non_blocking=True,
                )
                labels = batch["labels"].to(device, non_blocking=True)

                current_accum = accumulation_group_size(
                    batch_index,
                    len(train_loader),
                    args.grad_accum,
                )
                learning_rate = learning_rate_for_step(
                    global_step,
                    planned_steps,
                    warmup_steps,
                    args.learning_rate,
                    args.min_learning_rate,
                )
                set_optimizer_lr(optimizer, learning_rate)

                with autocast_context(device, dtype):
                    output = model(
                        input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                    )
                    if output.loss is None:
                        raise RuntimeError("model did not return a loss")
                    loss = output.loss

                scaler.scale(loss / current_accum).backward()

                if args.debug and not debug_printed:
                    valid_length = int(attention_mask[0].sum())
                    sequence_ids = input_ids[0, :valid_length].tolist()
                    target_positions = (
                        labels[0, 1:] != -100
                    ).nonzero(as_tuple=False).flatten()
                    first_target = int(target_positions[0]) + 1
                    tqdm.write("\nFirst SFT batch")
                    tqdm.write(f"  input_ids: {tuple(input_ids.shape)}")
                    tqdm.write(f"  logits: {tuple(output.logits.shape)}")
                    tqdm.write(
                        "  conversation: "
                        + repr(
                            tokenizer.decode(
                                sequence_ids,
                                skip_special_tokens=False,
                            )
                        )
                    )
                    tqdm.write(
                        f"  first supervised target: {int(labels[0, first_target])} "
                        + repr(tokenizer.decode([int(labels[0, first_target])]))
                    )
                    tqdm.write(
                        f"  supervised targets: {int((labels != -100).sum())}"
                    )
                    debug_printed = True

                should_update = (
                    batch_index + 1 == len(train_loader)
                    or (batch_index + 1) % args.grad_accum == 0
                )
                if not should_update:
                    continue

                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    args.grad_clip,
                )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                loss_value = float(loss.detach())
                progress.set_postfix(
                    loss=f"{loss_value:.4f}",
                    lr=f"{learning_rate:.2e}",
                    refresh=False,
                )
                progress.update(1)

                if (
                    global_step % args.log_interval == 0
                    or global_step == 1
                ):
                    tqdm.write(
                        f"epoch {epoch + 1}/{args.epochs} "
                        f"step {global_step}/{planned_steps} "
                        f"loss {loss_value:.4f} "
                        f"lr {learning_rate:.2e}"
                    )

                if (
                    args.save_interval > 0
                    and global_step % args.save_interval == 0
                ):
                    path = output_dir / f"step_{global_step:07d}.pt"
                    save_checkpoint(
                        path,
                        model,
                        optimizer,
                        scaler,
                        config,
                        epoch,
                        global_step,
                        args.tokenizer,
                        extra={
                            "mode": mode,
                            "training_args": vars(args),
                        },
                    )
                    if args.lora_rank > 0:
                        save_lora_artifact(
                            output_dir,
                            model,
                            config,
                            args,
                            global_step,
                        )
                    tqdm.write(f"saved {path}")

                if args.max_steps > 0 and global_step >= args.max_steps:
                    stop_training = True
                    break

            if val_loader is not None:
                validation_loss = evaluate_loss(
                    model,
                    val_loader,
                    device,
                    dtype,
                )
                tqdm.write(
                    f"epoch {epoch + 1} validation loss: "
                    f"{validation_loss:.4f}"
                )

            save_checkpoint(
                output_dir / "latest.pt",
                model,
                optimizer,
                scaler,
                config,
                epoch + 1,
                global_step,
                args.tokenizer,
                extra={
                    "mode": mode,
                    "lora_rank": args.lora_rank,
                    "training_args": vars(args),
                },
            )
            tqdm.write(f"saved {output_dir / 'latest.pt'}")
            if args.lora_rank > 0:
                save_lora_artifact(
                    output_dir,
                    model,
                    config,
                    args,
                    global_step,
                )
                merge_lora_checkpoint(
                    output_dir / "latest.pt",
                    output_dir / "merged.pt",
                )
            if stop_training:
                break

    elapsed = time.perf_counter() - start_time
    print(
        f"\n{mode} finished: {global_step} optimizer steps in "
        f"{elapsed / 60:.1f} minutes"
    )


if __name__ == "__main__":
    main()
