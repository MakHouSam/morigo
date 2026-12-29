"""A small, modern decoder-only Transformer.

Every block is:  RMSNorm -> RoPE + grouped-query attention + QK norm -> SwiGLU

Only the dense model lives here. MoE / MLA can be added later as separate
experiments once the basic training pipeline is stable.

Shape names used everywhere:
    B    batch size
    L    current input length  (L_new)
    P    cached length         (L_past)
    T    total length          (T = P + L)
    D    d_model
    H    n_heads
    K    n_kv_heads
    HD   head_dim
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class BaseConfig:
    vocab_size: int = 16_000
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    n_kv_heads: int = 4
    head_dim: int = 64
    ffn_hidden: int = 1_408
    max_seq_len: int = 512
    rope_theta: float = 10_000.0
    rms_norm_eps: float = 1e-6
    dropout: float = 0.0  # attention only; the MLP and residuals have none
    tie_word_embeddings: bool = True
    initializer_range: float = 0.02
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2

    def __post_init__(self):
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even (RoPE rotates pairs)")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.head_dim * self.n_heads != self.d_model:
            raise ValueError("head_dim * n_heads must equal d_model")
        if self.n_kv_heads <= 0 or self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_kv_heads must be positive and divide n_heads")
        if self.ffn_hidden <= 0:
            raise ValueError("ffn_hidden must be positive")
        if self.max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive")

    @classmethod
    def from_json(cls, path: str | Path):
        with open(path, "r", encoding="utf-8") as handle:
            return cls(**json.load(handle))

    def to_dict(self):
        return asdict(self)

    def save_json(self, path: str | Path):
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        with open(output, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2)
            handle.write("\n")


@dataclass
class CausalLMOutput:
    logits: torch.Tensor
    loss: torch.Tensor = None
    past_key_values: list = None


class RMSNorm(nn.Module):
    """Root mean square normalization (no mean centering).

    Computed in float32 and cast back, which keeps bf16/fp16 training stable.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        input_dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x.to(input_dtype) * self.weight


def precompute_rope_cache(head_dim, max_seq_len, theta=10_000.0):
    """Build the cos/sin tables for RoPE.

    Returns two tensors of shape [max_seq_len, head_dim].
    Pair i (i < head_dim / 2) rotates by angle p * theta^(-2i/head_dim).
    Angles are duplicated along the last dim because rotate_half() splits the
    head into two halves, so x_i is paired with x_{i + head_dim/2}.
    """

    # head_dim = d, max_seq_len = L
    # torch.arange(0, d, 2) = [0, 2, 4, ..., d-2], d/2 elements in total
    # inv_freq_i = θ^{-2i/d}, i = 0, 1, ..., d/2 - 1   ∈ R^{d/2}
    # positions[p] = p, p = 0, 1, ..., L-1   ∈ R^{L}
    i = torch.arange(0, head_dim, 2, dtype=torch.float32)        # [HD/2]
    inv_freq = 1.0 / (theta ** (i / head_dim))                   # [HD/2]
    positions = torch.arange(max_seq_len, dtype=torch.float32)   # [L]

    # angles[p, i] = p · inv_freq_i = p · θ^{-2i/d}   ∈ R^{L × d/2}
    # Row p is:
    # [ 0·inv_freq_0, 0·inv_freq_1, ... ]
    # [ 1·inv_freq_0, 1·inv_freq_1, ... ]
    # [ 2·inv_freq_0, 2·inv_freq_1, ... ]
    # ...
    # =
    # [ φ_0(0), φ_1(0), ... ]
    # [ φ_0(1), φ_1(1), ... ]
    # [ φ_0(2), φ_1(2), ... ]
    # ...
    # where φ_i(p) = p · θ^{-2i/d} is angle in radians
    angles = torch.outer(positions, inv_freq)                    # [L, HD/2]
    
    # Duplicate along the last dim: the angles for each position become
    # [φ_0, ..., φ_{d/2-1}, φ_0, ..., φ_{d/2-1}]   ∈ R^{L × d}
    angles = torch.cat((angles, angles), dim=-1)                 # [L, HD]
    return angles.cos(), angles.sin()


def rotate_half(x):
    """[a, b] -> [-b, a] along the last dim (shape unchanged).

    Example (head_dim = 4):  [1, 2, 3, 4] -> [-3, -4, 1, 2]
    """
    half = x.shape[-1] // 2
    first, second = x[..., :half], x[..., half:]
    return torch.cat((-second, first), dim=-1)


def apply_rope(x, cos, sin):
    """Rotate q or k so each pair (x_i, x_{i+HD/2}) turns by its position angle.

    x:   [B, H, L, HD]
    cos: [L, HD] or [B, L, HD]   (already sliced to the current positions)
    sin: [L, HD] or [B, L, HD]
    Returns the same shape as x. v is never rotated.
    """
    if cos.dim() == 2:
        cos, sin = cos[None, None], sin[None, None]   # [1, 1, L, HD]
    else:
        cos, sin = cos[:, None], sin[:, None]         # [B, 1, L, HD]
    return (x * cos) + (rotate_half(x) * sin)


def repeat_kv(x, repeats):
    """Repeat each K/V head `repeats` times so it can serve its query heads.

    Query head i uses K/V head i // repeats.
    [B, K, L, HD] -> [B, K * repeats, L, HD]
    """
    if repeats == 1:
        return x
    batch, kv_heads, seq_len, head_dim = x.shape
    x = x[:, :, None, :, :].expand(batch, kv_heads, repeats, seq_len, head_dim)
    return x.reshape(batch, kv_heads * repeats, seq_len, head_dim)


class GroupedQueryAttention(nn.Module):
    """Multi-head attention with grouped K/V heads and per-head QK RMSNorm.

    D = H * HD, kv_dim = K * HD, and each K/V head is shared by
    n_rep = H / K query heads.
    """

    def __init__(self, config: BaseConfig):
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.n_rep = config.n_heads // config.n_kv_heads

        q_dim = config.n_heads * config.head_dim
        kv_dim = config.n_kv_heads * config.head_dim

        # nn.Linear(in, out) stores weight as [out, in] and computes x @ W^T.
        self.q_proj = nn.Linear(config.d_model, q_dim, bias=False)     # [B, L, D]   -> [B, L, D]
        self.k_proj = nn.Linear(config.d_model, kv_dim, bias=False)    # [B, L, D]   -> [B, L, K*HD]
        self.v_proj = nn.Linear(config.d_model, kv_dim, bias=False)
        self.o_proj = nn.Linear(q_dim, config.d_model, bias=False)     # [B, L, D]   -> [B, L, D]

        self.q_norm = RMSNorm(config.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(config.head_dim, eps=config.rms_norm_eps)
        self.dropout = config.dropout

    def forward(self, x, cos, sin, attention_mask=None, past_key_value=None, use_cache=False):
        # x:              [B, L, D]
        # cos/sin:        [L, HD] or [B, L, HD]  (already sliced to this step)
        # attention_mask: bool mask broadcastable to [B, H, L, T], or None
        # past_key_value: (past_k, past_v), each [B, K, P, HD]
        # returns:        output [B, L, D], present (k, v) each [B, K, T, HD] or None
        batch_size, seq_len, _ = x.shape

        # project then split heads: [B, L, *] -> [B, H or K, L, HD]
        q = self.q_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # per-head RMSNorm, then RoPE (q and k only)
        q = apply_rope(self.q_norm(q), cos, sin)    # [B, H, L, HD]
        k = apply_rope(self.k_norm(k), cos, sin)    # [B, K, L, HD]

        # append the cache (inference only; training has past_key_value=None)
        if past_key_value is not None:
            past_k, past_v = past_key_value
            k = torch.cat((past_k, k), dim=2)       # [B, K, T, HD]
            v = torch.cat((past_v, v), dim=2)

        # cache the compact (un-repeated) K/V so memory stays small
        present = (k, v) if use_cache else None

        # expand K/V heads to match the query heads
        k = repeat_kv(k, self.n_rep)                # [B, H, T, HD]
        v = repeat_kv(v, self.n_rep)

        attention = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attention_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,                        # causality is baked into attention_mask
        )                                           # [B, H, L, HD]

        # merge heads back: [B, H, L, HD] -> [B, L, H*HD]
        attention = attention.transpose(1, 2).contiguous().view(batch_size, seq_len, self.n_heads * self.head_dim)
        return self.o_proj(attention), present


class SwiGLU(nn.Module):
    """Gated feed-forward: down(silu(gate(x)) * up(x))."""

    def __init__(self, config: BaseConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.d_model, config.ffn_hidden, bias=False)
        self.up_proj = nn.Linear(config.d_model, config.ffn_hidden, bias=False)
        self.down_proj = nn.Linear(config.ffn_hidden, config.d_model, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderBlock(nn.Module):
    """Pre-norm block: x + attn(norm(x)), then x + mlp(norm(x))."""

    def __init__(self, config: BaseConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.self_attn = GroupedQueryAttention(config)
        self.post_attention_layernorm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.mlp = SwiGLU(config)

    def forward(self, x, cos, sin, attention_mask=None, past_key_value=None, use_cache=False):
        attention_output, present = self.self_attn(
            self.input_layernorm(x), cos, sin, attention_mask,
            past_key_value=past_key_value, use_cache=use_cache,
        )
        x = x + attention_output
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, present


class BaseModel(nn.Module):
    def __init__(self, config: BaseConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList([DecoderBlock(config) for _ in range(config.n_layers)])
        self.norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)

        cos, sin = precompute_rope_cache(config.head_dim, config.max_seq_len, theta=config.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.gradient_checkpointing = False

    def _build_attention_mask(self, attention_mask, query_len, total_len, past_len, device, batch_size):
        """Return (bool mask [B, 1, L, T], key padding [B, T]).
    
        attention_mask is a key-padding mask: 1/0 or bool, shape [B, T].
        For example:
            attention_mask = torch.tensor([
                [0, 1, 1, 1, 1, 1],   # sample 0: position 0 is PAD
                [1, 1, 1, 0, 0, 0],   # sample 1: positions 3~5 are PAD
            ])  # shape [2, 6]
    
        With a cache it may also be [B, L] (current step only); past keys are
        then treated as valid.
    
        ------------------------------------------------------------------
        Relationship between the three lengths:
            total_len = past_len + query_len
            query_len = total_len - past_len
    
            |<------------- total_len = 6 ------------>|
            |<-- past_len = 2 -->|<-- query_len = 4 -->|
                past tokens          current query tokens
                already in KV cache  (new input at this step)
    
        total_len : full sequence length = total number of keys
                    (also the upper bound of query_positions)
        past_len  : length already stored in the KV cache; not recomputed,
                    but its keys must still be attendable
        query_len : number of queries computed at this step
                    = total_len - past_len
    
        NOTE: query_positions is NOT sized by query_len. It is built with
              arange(past_len, total_len), whose length is naturally
              total_len - past_len. query_len is only used in the check
              for "caller passes only the current-query mask when using cache".
        ------------------------------------------------------------------
    
        Example setup (used throughout the comments below):
            past_len   = 2
            query_len  = 4          # = total_len - past_len
            total_len  = 6
            batch_size = 2
            attention_mask = [[0, 1, 1, 1, 1, 1],   # sample 0: key 0 is PAD
                              [1, 1, 1, 0, 0, 0]]   # sample 1: keys 3,4,5 are PAD
        """
        # --------------------------------------------------------------
        # 1) Convert attention_mask into key_padding [B, T] bool
        #    True  = real token (attendable)
        #    False = PAD
        # --------------------------------------------------------------
        if attention_mask is None:
            # No mask passed -> everything is valid
            key_padding = torch.ones((batch_size, total_len), dtype=torch.bool, device=device)
        else:
            if attention_mask.ndim != 2:
                raise ValueError("attention_mask must be 2D [batch, seq_len]")
            if attention_mask.shape[0] != batch_size:
                raise ValueError("attention_mask batch size does not match input_ids")
    
            # 0/1 or bool -> bool: non-zero => True (valid), zero => False (PAD)
            # Example:
            #   [[0,1,1,1,1,1],
            #    [1,1,1,0,0,0]]
            # -> [[F,T,T,T,T,T],
            #     [T,T,T,F,F,F]]
            key_padding = attention_mask.to(device=device) > 0
    
            # With a cache, the caller may pass only the current-query mask [B, L].
            # In that case, pad the past part with all True (past keys are valid
            # by default) and concatenate to form [B, T].
            if key_padding.shape[1] != total_len:
                if past_len > 0 and key_padding.shape[1] == query_len:
                    past_padding = torch.ones((batch_size, past_len), dtype=torch.bool, device=device)
                    key_padding = torch.cat((past_padding, key_padding), dim=1)
                else:
                    raise ValueError(
                        "attention_mask length must equal the full sequence length, "
                        "or the current query length when using cache"
                    )
    
        # --------------------------------------------------------------
        # 2) Build absolute positions
        #    query uses [past_len, total_len), key uses [0, total_len)
        #
        #    Why does query start at past_len (not 0)?
        #      When using a cache, K/V for positions 0..past_len-1 are already
        #      cached, and the new tokens occupy positions past_len..total_len-1
        #      in the full sequence. The causal comparison must use absolute
        #      positions to stay aligned. Using arange(0, query_len) would
        #      misalign against key positions and break the causal structure.
        # --------------------------------------------------------------
        # Example: arange(2, 6) -> [2,3,4,5], then [:, None] -> column [4, 1]
        #   query_positions =
        #   [[2],
        #    [3],
        #    [4],
        #    [5]]
        query_positions = torch.arange(past_len, total_len, device=device)[:, None]
    
        # Example: arange(6) -> [0,1,2,3,4,5], then [None, :] -> row [1, 6]
        #   key_positions = [[0, 1, 2, 3, 4, 5]]
        key_positions = torch.arange(total_len, device=device)[None, :]
    
        # --------------------------------------------------------------
        # 3) Causal condition: key_pos <= query_pos
        #    Broadcast [4,1] vs [1,6] -> [4,6]
        #    (rows = query positions, cols = key positions)
        #
        #    Example:
        #        key0  key1  key2  key3  key4  key5
        # q2:     T     T     T     F     F     F
        # q3:     T     T     T     T     F     F
        # q4:     T     T     T     T     T     F
        # q5:     T     T     T     T     T     T
        #
        #    Note: only 4 rows (there are only 4 queries), not 6.
        # --------------------------------------------------------------
        causal_mask = key_positions <= query_positions  # [4, 6]
    
        # --------------------------------------------------------------
        # 4) Combine causal mask and padding mask
        #    causal_mask[None, None]             : [1, 1, 4, 6]
        #    key_padding[:, None, None, :]       : [2, 1, 1, 6]
        #    broadcast result -> [2, 1, 4, 6]
        #
        #    mask[b, 0, i, j] = (key_pos[j] <= query_pos[i]) AND key_padding[b, j]
        #    i.e. query i may only attend to key j that is
        #         "not PAD and not in the future".
        #
        # Example, sample 0 (key 0 is PAD):
        #        key0  key1  key2  key3  key4  key5
        # q2:     F     T     T     F     F     F   # causal allows 0,1,2; key0 is PAD
        # q3:     F     T     T     T     F     F
        # q4:     F     T     T     T     T     F
        # q5:     F     T     T     T     T     T
        #
        # Example, sample 1 (keys 3,4,5 are PAD):
        #        key0  key1  key2  key3  key4  key5
        # q2:     T     T     T     F     F     F
        # q3:     T     T     T     F     F     F
        # q4:     T     T     T     F     F     F
        # q5:     T     T     T     F     F     F
        #   (sample 1's valid keys are only 0,1,2, and q2..q5 all include
        #    0,1,2 within their causal range)
        # --------------------------------------------------------------
        mask = causal_mask[None, None] & key_padding[:, None, None, :]  # [B, 1, L, T]
    
        # --------------------------------------------------------------
        # 5) safe_mask: fix query rows that are entirely False
        #
        #    Why is it needed?
        #      SDPA / softmax adds -inf to masked positions.
        #      If an entire row is -inf, the softmax denominator is 0
        #      -> 0/0 = NaN, and NaN corrupts gradients, crashing training.
        #
        #    mask.any(dim=-1, keepdim=True) : [B, 1, L, 1]
        #      True if the row has at least one True; False if the row is all False
        #    ~(...) : True means "this row is all False"
        #    mask | that : turn all-False rows into all-True
        #
        #    When does a row become all False?
        #      For left-padded query positions.
        #      Example: attention_mask = [[0,0,0,1,1,1]], past_len=0
        #          q0 can only see key0, but key0 is PAD -> all False
        #          q1 can see key0,1, both PAD -> all False
        #          q2 can see key0,1,2, all PAD -> all False
        #      After patching, q0..q2 can see every key, so the values are defined.
        #
        #    Why is it safe to patch?
        #      These query positions are PAD; their hidden states never enter
        #      the loss. Even if written into the KV cache, real queries will
        #      block them via key_padding, so they are never actually used.
        #      This is a pure numerical-safety patch and does not affect
        #      valid tokens' results.
        #
        #    In this example (past_len=2, attention_mask above):
        #      sample 0: every row has key1/key2 True
        #      sample 1: every row has key0,1,2 True
        #      -> safe_mask changes nothing
        # --------------------------------------------------------------
        mask = mask | (~mask.any(dim=-1, keepdim=True))
    
        return mask, key_padding

    def forward(self, input_ids, attention_mask=None, position_ids=None, past_key_values=None, use_cache=False):
        """Run the decoder stack.

        input_ids:       [B, L]
        attention_mask:  [B, T] (or [B, L] when P > 0), 1/0 or bool, or None
        position_ids:    [B, L], optional; derived from attention_mask when omitted
        past_key_values: list of (k, v) per layer, each [B, K, P, HD]
        returns:         (hidden [B, L, D], presents or None)
        """
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, seq]")
        batch_size, query_len = input_ids.shape
        if query_len == 0:
            raise ValueError("input_ids cannot be empty")

        if past_key_values is None:
            past_len = 0
        else:
            if len(past_key_values) != len(self.layers):
                raise ValueError("past_key_values has the wrong number of layers")
            past_len = past_key_values[0][0].shape[2]

        total_len = past_len + query_len
        if total_len > self.config.max_seq_len:
            raise ValueError(
                f"sequence length {total_len} exceeds max_seq_len {self.config.max_seq_len}"
            )

        hidden = self.embed_tokens(input_ids)
        attention_mask, key_padding = self._build_attention_mask(
            attention_mask, query_len, total_len, past_len, hidden.device, batch_size
        )

        if position_ids is None:
            # cumsum of the padding mask gives 0, 1, 2, ... for real tokens and
            # keeps left-padded positions at 0 (they never reach the loss).
            # input_ids      = [t0, t1, t2, t3, t4, PAD, PAD, ..., PAD]
            # key_padding    = [T, T, T, T, T, F, F, ..., F]
            # cumsum(dim=-1) = [1, 2, 3, 4, 5, 5, 5, ..., 5]
            # cumsum - 1     = [0, 1, 2, 3, 4, 4, 4, ..., 4]
            # clamp(min=0)   = [0, 1, 2, 3, 4, 4, 4, ..., 4], avoid negative value during left padding
            
            # key_padding = [False, False, True, True, True]
            # .long()     = [0,     0,     1,    1,    1]
            # cumsum      = [0,     0,     1,    2,    3]
            # cumsum - 1  = [-1,    -1,    0,    1,    2]
            # clamp(min=0)= [0,     0,     0,    1,    2]
            position_ids = (key_padding.long().cumsum(dim=-1) - 1)[:, past_len:].clamp(min=0)
        else:
            if tuple(position_ids.shape) != (batch_size, query_len):
                raise ValueError("position_ids must have shape [batch, seq]")
            position_ids = position_ids.to(device=hidden.device, dtype=torch.long)

        rope_cos = self.rope_cos.to(device=hidden.device)
        rope_sin = self.rope_sin.to(device=hidden.device)
        cos = rope_cos[position_ids].to(dtype=hidden.dtype)   # [B, L, HD]
        sin = rope_sin[position_ids].to(dtype=hidden.dtype)   # [B, L, HD]

        # --------------------------------------------------------------
        # presents: KV cache for this forward pass.
        #   - None when use_cache=False (typical training, saves memory).
        #   - Otherwise a list of length n_layers; each element is (k, v)
        #     with shape [B, K, total_len, HD], where
        #         B         = batch size
        #         K         = num_kv_heads (== num_heads for MHA; smaller for GQA)
        #         total_len = past_len + query_len
        #         HD        = head_dim
        #
        # Example: past_len=5, next step query_len=4
        #   -> total_len = 9
        #   -> every layer's (k, v) in the returned presents is [B, K, 9, HD]
        #   -> this becomes next step's past_key_values, so
        #      past_len = past_key_values[0][0].shape[2] = 9
        #
        # Note: "layer" and "step" are different axes. All n_layers grow in
        # parallel within one step (5 -> 9); layers are not chained together.
        # --------------------------------------------------------------
        presents = [] if use_cache else None
        for index, layer in enumerate(self.layers):
            layer_past = None if past_key_values is None else past_key_values[index]
            if self.gradient_checkpointing and self.training and layer_past is None:
                hidden, present = checkpoint(
                    layer, hidden, cos, sin, attention_mask, None, use_cache,
                    use_reentrant=False,
                )
            else:
                hidden, present = layer(
                    hidden, cos, sin, attention_mask,
                    past_key_value=layer_past, use_cache=use_cache,
                )
            if presents is not None:
                presents.append(present)

        # hidden:   [B, query_len, D] after final RMSNorm (feed into lm_head)
        # presents: list of (k, v) per layer, each [B, K, total_len, HD],
        #           or None when use_cache=False
        return self.norm(hidden), presents


class BaseForCausalLM(nn.Module):
    """Causal LM wrapper: BaseModel + lm_head.

    Labels, when given, are shifted internally: logits[:, :-1] predict labels[:, 1:].
    Pretraining: pass labels=input_ids.
    SFT:         pass labels aligned with input_ids and use -100 for prompt /
                 padding positions that must not contribute to the loss.
    """

    def __init__(self, config: BaseConfig):
        super().__init__()
        self.config = config
        self.model = BaseModel(config)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

        self.apply(self._init_weights)
        self._scale_residual_projections()

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)

    def _scale_residual_projections(self):
        # Keep the residual stream variance stable as depth grows.
        std = self.config.initializer_range / math.sqrt(2 * self.config.n_layers)
        for layer in self.model.layers:
            nn.init.normal_(layer.self_attn.o_proj.weight, mean=0.0, std=std)
            nn.init.normal_(layer.mlp.down_proj.weight, mean=0.0, std=std)

    def forward(self, input_ids, attention_mask=None, labels=None, position_ids=None, past_key_values=None, use_cache=False):
        hidden, presents = self.model(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        logits = self.lm_head(hidden) # [B, L, V]
        loss = None

        if labels is not None:
            if labels.shape != input_ids.shape:
                raise ValueError("labels must have the same shape as input_ids")
            shift_logits = logits[:, :-1, :].contiguous() # [B, L-1, V]
            shift_labels = labels[:, 1:].contiguous() # [B, L-1]
            if (shift_labels != -100).any():
                loss = F.cross_entropy(
                    shift_logits.view(-1, self.config.vocab_size), # [B*(L-1), V]
                    shift_labels.view(-1), # [B*(L-1)]
                    ignore_index=-100,
                )
            else:
                # Keep the graph connected so backward() still works.
                loss = logits.sum() * 0.0

        return CausalLMOutput(logits=logits, loss=loss, past_key_values=presents)

    def gradient_checkpointing_enable(self):
        self.model.gradient_checkpointing = True

    def gradient_checkpointing_disable(self):
        self.model.gradient_checkpointing = False

    def num_parameters(self, trainable_only: bool = False):
        parameters = (
            (p for p in self.parameters() if p.requires_grad)
            if trainable_only
            else self.parameters()
        )
        return sum(parameter.numel() for parameter in parameters)

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens=50, temperature=1.0, top_k=None, top_p=None, eos_token_id=None, pad_token_id=None, attention_mask=None, use_cache=True):
        """Sample tokens autoregressively.

        attention_mask: [B, prompt_len], 1/0 or bool. It is extended with ones
        for the generated tokens, so left-padded prompts keep correct positions.
        """
        if max_new_tokens <= 0:
            return input_ids
        if input_ids.shape[1] >= self.config.max_seq_len:
            raise ValueError("input is already at max_seq_len")

        was_training = self.training
        self.eval()

        batch_size = input_ids.shape[0]
        device = input_ids.device
        generated = input_ids
        past_key_values = None
        next_token = None

        eos_token_id = self.config.eos_token_id if eos_token_id is None else eos_token_id
        pad_token_id = self.config.pad_token_id if pad_token_id is None else pad_token_id

        if attention_mask is not None:
            if tuple(attention_mask.shape) != tuple(input_ids.shape):
                raise ValueError("attention_mask must match input_ids during generate")
            attention_mask = attention_mask.to(device=device) > 0

        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

        for _ in range(max_new_tokens):
            model_input = next_token if (use_cache and past_key_values is not None) else generated

            output = self.forward(
                model_input,
                attention_mask=attention_mask,
                past_key_values=past_key_values if use_cache else None,
                use_cache=use_cache,
            )
            if use_cache:
                past_key_values = output.past_key_values

            logits = output.logits[:, -1, :].float()
            if temperature <= 0:
                next_token = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None and top_k > 0:
                    values, _ = torch.topk(logits, k=min(top_k, logits.shape[-1]), dim=-1)
                    logits = logits.masked_fill(logits < values[:, [-1]], float("-inf"))
                if top_p is not None and 0.0 < top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
                    sorted_probs = F.softmax(sorted_logits, dim=-1)
                    cumulative_probs = sorted_probs.cumsum(dim=-1)
                    # drop a token once the prefix already covers top_p
                    remove = cumulative_probs - sorted_probs >= top_p
                    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                    logits = torch.full_like(logits, float("-inf")).scatter(
                        dim=-1, index=sorted_indices, src=sorted_logits
                    )
                next_token = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)

            # finished sequences keep emitting pad so the batch stays rectangular
            if finished.any():
                next_token = next_token.masked_fill(finished[:, None], pad_token_id)

            generated = torch.cat((generated, next_token), dim=1)

            if attention_mask is not None:
                attention_mask = torch.cat(
                    (attention_mask, torch.ones((batch_size, 1), dtype=torch.bool, device=device)),
                    dim=1,
                )

            if eos_token_id is not None:
                eos_ids = torch.as_tensor(
                    eos_token_id,
                    dtype=next_token.dtype,
                    device=next_token.device,
                ).flatten()
                finished = finished | torch.isin(next_token.squeeze(1), eos_ids)
                if finished.all():
                    break
            if generated.shape[1] >= self.config.max_seq_len:
                break

        self.train(was_training)
        return generated
