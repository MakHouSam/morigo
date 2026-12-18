"""A small, explicit LoRA implementation for learning."""

from __future__ import annotations

import math
from collections import OrderedDict
from typing import Iterable

import torch
import torch.nn as nn


DEFAULT_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


class LoRALinear(nn.Module):
    """A frozen linear layer plus a trainable low-rank update."""

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int,
        alpha: float | None = None,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")

        self.base_layer = base_layer
        self.rank = rank
        alpha = float(rank if alpha is None else alpha)
        self.scaling = alpha / rank

        self.lora_a = nn.Linear(
            base_layer.in_features,
            rank,
            bias=False,
        )
        self.lora_b = nn.Linear(
            rank,
            base_layer.out_features,
            bias=False,
        )
        nn.init.normal_(
            self.lora_a.weight,
            mean=0.0,
            std=1.0 / math.sqrt(base_layer.in_features),
        )
        nn.init.zeros_(self.lora_b.weight)

        for parameter in self.base_layer.parameters():
            parameter.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        update = self.lora_b(self.lora_a(x)) * self.scaling
        return self.base_layer(x) + update

    def extra_repr(self) -> str:
        return (
            f"in_features={self.base_layer.in_features}, "
            f"out_features={self.base_layer.out_features}, "
            f"rank={self.rank}, scaling={self.scaling:g}"
        )


def apply_lora(
    model: nn.Module,
    rank: int = 8,
    alpha: float | None = 16.0,
    target_modules: Iterable[str] = DEFAULT_TARGET_MODULES,
    verbose: bool = True,
) -> list[str]:
    """Replace matching nn.Linear modules with LoRALinear wrappers."""

    targets = set(target_modules)
    candidates = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear)
        and name.rsplit(".", maxsplit=1)[-1] in targets
    ]
    if not candidates:
        raise ValueError(
            "no linear layers matched the requested LoRA target modules"
        )

    replaced = []
    for name, module in candidates:
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(
            parent,
            child_name,
            LoRALinear(module, rank=rank, alpha=alpha),
        )
        replaced.append(name)

    mark_only_lora_trainable(model)
    if verbose:
        print(f"Applied LoRA to {len(replaced)} linear layers.")
        print("First layers:", ", ".join(replaced[:6]))
    return replaced


def mark_only_lora_trainable(model: nn.Module) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.lora_a.weight.requires_grad = True
            module.lora_b.weight.requires_grad = True


def lora_state_dict(model: nn.Module) -> OrderedDict[str, torch.Tensor]:
    """Return only adapter tensors, with clean names for checkpointing."""

    state = OrderedDict()
    for name, parameter in model.named_parameters():
        if ".lora_a." in name or ".lora_b." in name:
            state[name] = parameter.detach().cpu()
    if not state:
        raise ValueError("model has no LoRA parameters")
    return state


def load_lora_state_dict(
    model: nn.Module,
    state: dict[str, torch.Tensor],
) -> None:
    model_state = model.state_dict()
    missing = [name for name in state if name not in model_state]
    if missing:
        raise ValueError(
            "LoRA checkpoint does not match this model. "
            f"First missing key: {missing[0]}"
        )
    model.load_state_dict(state, strict=False)


@torch.no_grad()
def merge_lora(model: nn.Module) -> nn.Module:
    """Fold adapter weights into the base linear layers in place."""

    merged_count = 0

    def visit(parent: nn.Module) -> None:
        nonlocal merged_count
        for child_name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                delta = (
                    child.lora_b.weight.float()
                    @ child.lora_a.weight.float()
                ) * child.scaling
                child.base_layer.weight.add_(delta.to(child.base_layer.weight))
                setattr(parent, child_name, child.base_layer)
                merged_count += 1
            else:
                visit(child)

    visit(model)
    if merged_count == 0:
        raise ValueError("model has no LoRA layers to merge")
    print(f"Merged {merged_count} LoRA layers.")
    return model
