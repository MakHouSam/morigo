"""Pretrain the model with next-token prediction."""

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

from dataset import PretrainDataset
from console import configure_console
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
        "--data-dir",
        default="data/tokenized/pretrain",
    )
    parser.add_argument(
        "--tokenizer",
        default="tokenizer/my_tokenizer/tokenizer.json",
    )
    parser.add_argument("--output-dir", default="output/pretrain")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--min-learning-rate", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=-1)
    parser.add_argument("--warmup-ratio", type=float, default=0.02)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--val-ratio", type=float, default=0.02)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--save-interval", type=int, default=500)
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
    return parser.parse_args()


def build_loaders(
    args: argparse.Namespace,
    max_seq_len: int,
) -> tuple[DataLoader, DataLoader | None]:

    # Assume that the PretrainDataset has 3 samples i.e., lengths.npy = [5,8,3], then the tokens.bin = [t0, t1, ..., t15]
    # dataset[0] is 
    #    {
    #  "input_ids":      tensor([t0, t1, t2, t3, t4, PAD, ..., PAD]),   # shape (max_seq_len,)
    #  "attention_mask": tensor([1, 1, 1, 1, 1, 0, ..., 0]),            # shape (max_seq_len,)
    #  "labels":         tensor([t0, t1, t2, t3, t4, -100, ..., -100]), # shape (max_seq_len,)
    # }
    # len(dataset) = 3
    dataset = PretrainDataset(args.data_dir, max_seq_len=max_seq_len)
    # [0, 1, 2, ..., len(dataset)-1]
    indices = list(range(len(dataset)))
    # randomly shuffle the sample indices.
    random.Random(args.seed).shuffle(indices)

    val_size = 0
    if args.val_ratio > 0 and len(indices) >= 10:
        val_size = max(1, int(len(indices) * args.val_ratio))
        val_size = min(val_size, len(indices) - 1)

    val_indices = indices[:val_size]
    train_indices = indices[val_size:]

    # train_subset.dataset = dataset          # points to the PretrainDataset
    # train_subset.indices = train_indices    # e.g., [0, 1, 4, 5, 7, 8, 3, 6, 9, 10, 11]
    train_subset = Subset(dataset, train_indices)
    train_loader = DataLoader(
        train_subset,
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


def main() -> None:
    configure_console()
    args = parse_args()
    if args.grad_accum <= 0:
        raise ValueError("grad_accum must be positive")

    set_seed(args.seed)
    device = resolve_device(args.device)
    dtype = resolve_dtype(args.dtype, device)
    scaler = make_grad_scaler(device, dtype)
    config = BaseConfig.from_json(args.config)
    tokenizer = load_tokenizer(args.tokenizer)
    validate_tokenizer_vocab(tokenizer, config)

    train_loader, val_loader = build_loaders(args, config.max_seq_len)
    model = BaseForCausalLM(config).to(device)
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable()
    optimizer = create_optimizer(
        model,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    start_epoch = 0
    global_step = 0
    tokens_seen = 0
    if args.resume:
        checkpoint = load_checkpoint(args.resume)
        if checkpoint["config"] != config.to_dict():
            raise ValueError("resume checkpoint config does not match --config")
        model.load_state_dict(checkpoint["model"])
        if checkpoint.get("optimizer") is not None:
            optimizer.load_state_dict(checkpoint["optimizer"])
        if checkpoint.get("scaler") is not None:
            scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = int(checkpoint["epoch"])
        global_step = int(checkpoint["global_step"])
        tokens_seen = int(checkpoint.get("extra", {}).get("tokens_seen", 0))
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

    print("\nPretraining setup")
    print("  device:", device)
    print("  autocast dtype:", dtype)
    print("  train samples:", len(train_loader.dataset))
    print(
        "  validation samples:",
        len(val_loader.dataset) if val_loader is not None else 0,
    )
    print("  parameters:", human_count(count_parameters(model)))
    print("  optimizer steps per epoch:", steps_per_epoch)
    print("  planned optimizer steps:", planned_steps)
    print("  warmup steps:", warmup_steps)

    start_time = time.perf_counter()
    debug_printed = False
    stop_training = False

    with tqdm(
        total=max(planned_steps, global_step),
        initial=global_step,
        desc="Pretrain",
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
                tokens_seen += int(attention_mask.sum())

                if (
                    args.debug
                    and not debug_printed
                    and output.logits is not None
                ):
                    valid_length = int(attention_mask[0].sum())
                    sequence_ids = input_ids[0, :valid_length].tolist()
                    prediction_position = max(valid_length - 2, 0)
                    next_token_logits = output.logits[0, prediction_position]
                    predicted_id = int(next_token_logits.argmax())
                    expected_id = int(labels[0, valid_length - 1])
                    tqdm.write("\nFirst training batch")
                    tqdm.write(f"  input_ids: {tuple(input_ids.shape)}")
                    tqdm.write(f"  attention_mask: {tuple(attention_mask.shape)}")
                    tqdm.write(f"  labels: {tuple(labels.shape)}")
                    tqdm.write(f"  logits: {tuple(output.logits.shape)}")
                    tqdm.write(
                        f"  valid tokens: {int(attention_mask.sum())} of "
                        f"{input_ids.numel()}"
                    )
                    tqdm.write(
                        "  first sequence: "
                        + repr(tokenizer.decode(sequence_ids))
                    )
                    tqdm.write(
                        f"  last supervised prediction: {predicted_id} "
                        + repr(
                            tokenizer.decode(
                                [predicted_id],
                                skip_special_tokens=False,
                            )
                        )
                    )
                    tqdm.write(
                        f"  expected next token: {expected_id} "
                        + repr(
                            tokenizer.decode(
                                [expected_id],
                                skip_special_tokens=False,
                            )
                        )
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

                elapsed = max(time.perf_counter() - start_time, 1e-9)
                loss_value = float(loss.detach())
                tokens_per_sec = tokens_seen / elapsed
                progress.set_postfix(
                    loss=f"{loss_value:.4f}",
                    lr=f"{learning_rate:.2e}",
                    tok_s=f"{tokens_per_sec:,.0f}",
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
                        f"lr {learning_rate:.2e} "
                        f"tokens/s {tokens_per_sec:,.0f}"
                    )

                if (
                    args.save_interval > 0
                    and global_step % args.save_interval == 0
                ):
                    step_path = output_dir / f"step_{global_step:07d}.pt"
                    save_checkpoint(
                        step_path,
                        model,
                        optimizer,
                        scaler,
                        config,
                        epoch,
                        global_step,
                        args.tokenizer,
                        extra={
                            "tokens_seen": tokens_seen,
                            "training_args": vars(args),
                        },
                    )
                    tqdm.write(f"saved {step_path}")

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
                    "tokens_seen": tokens_seen,
                    "training_args": vars(args),
                },
            )
            tqdm.write(f"saved {output_dir / 'latest.pt'}")
            if stop_training:
                break

    elapsed = time.perf_counter() - start_time
    print(
        f"\nPretraining finished: {global_step} optimizer steps, "
        f"{human_count(tokens_seen)} tokens, {elapsed / 60:.1f} minutes"
    )


if __name__ == "__main__":
    main()
