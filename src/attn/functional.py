"""Pure tensor mathematics for scaled dot-product attention.

Nothing in this file depends on ``nn.Module``. Every function takes tensors and
returns tensors, which means:

  1. It is trivially unit-testable in isolation.
  2. It ports directly to a NumPy backend for a from-scratch ML library.
  3. The maths is visible without wading through framework plumbing.

Task 1 of the project brief lives here:

    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
from torch import Tensor

__all__ = [
    "scaled_dot_product_attention",
    "build_attention_mask",
    "sinusoidal_positional_encoding",
    "causal_mask",
    "masked_mean_pool",
]


# ---------------------------------------------------------------------------
# Core attention
# ---------------------------------------------------------------------------


def scaled_dot_product_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    mask: Optional[Tensor] = None,
    dropout_p: float = 0.0,
    training: bool = False,
    softmax_in_fp32: bool = True,
) -> Tuple[Tensor, Tensor]:
    """Scaled dot-product attention, written out explicitly.

    Args:
        q: queries, ``(..., L, d_k)``
        k: keys, ``(..., S, d_k)``
        v: values, ``(..., S, d_v)``
        mask: boolean, broadcastable to ``(..., L, S)``. ``True`` means
            *masked out* (do not attend). This follows the convention of
            ``nn.MultiheadAttention``, NOT the opposite convention used by
            ``torch.nn.functional.scaled_dot_product_attention``.
        dropout_p: dropout applied to the attention probabilities.
        training: whether dropout is active.
        softmax_in_fp32: upcast scores before the softmax. Matters under
            autocast; costs nothing in fp32.

    Returns:
        ``(output, attn_weights)`` of shapes ``(..., L, d_v)`` and ``(..., L, S)``.

    Why ``sqrt(d_k)``
    -----------------
    A logit is a sum of ``d_k`` products. If the components of q and k are
    independent with mean 0 and variance 1, then ``q . k`` has mean 0 and
    variance ``d_k``, so its spread is ``sqrt(d_k)`` and grows with head width.

    Wide logits push the softmax toward one-hot. Its Jacobian is
    ``diag(p) - p p^T``, which tends to zero as ``p`` becomes one-hot, so
    gradients through attention vanish.

    Dividing by ``sqrt(d_k)`` restores unit variance for any head width.
    Dividing by ``d_k`` instead would shrink the variance to ``1/d_k`` and
    leave attention near-uniform at initialisation. The square root is the
    unique exponent that keeps logit variance O(1) as ``d_k`` changes.
    """
    d_k = q.size(-1)

    # (..., L, d_k) @ (..., d_k, S) -> (..., L, S)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)

    fully_masked = None
    if mask is not None:
        # torch.finfo(dtype).min, not -1e9: under fp16 the maximum finite value
        # is 65504, so -1e9 overflows. finfo(...).min is correct in every dtype.
        scores = scores.masked_fill(mask, torch.finfo(scores.dtype).min)
        # A row where every key is masked gives 0/0 = NaN after the softmax.
        # Record those rows now and zero them after.
        fully_masked = mask.all(dim=-1, keepdim=True)

    if softmax_in_fp32 and scores.dtype in (torch.float16, torch.bfloat16):
        attn = torch.softmax(scores.float(), dim=-1).to(scores.dtype)
    else:
        attn = torch.softmax(scores, dim=-1)

    if fully_masked is not None:
        # Mirrors the behaviour of PyTorch's internal _safe_softmax: an
        # all-masked row contributes nothing rather than poisoning the batch.
        attn = attn.masked_fill(fully_masked, 0.0)

    if dropout_p > 0.0 and training:
        attn = torch.dropout(attn, p=dropout_p, train=True)

    # (..., L, S) @ (..., S, d_v) -> (..., L, d_v)
    out = torch.matmul(attn, v)
    return out, attn


# ---------------------------------------------------------------------------
# Masks
# ---------------------------------------------------------------------------


def build_attention_mask(
    key_padding_mask: Optional[Tensor] = None,
    attn_mask: Optional[Tensor] = None,
    num_heads: int = 1,
    query_len: Optional[int] = None,
) -> Optional[Tensor]:
    """Merge a padding mask and an attention mask into one ``(N, H, L, S)`` mask.

    Args:
        key_padding_mask: ``(N, S)`` boolean, ``True`` = this key is padding.
        attn_mask: ``(L, S)`` or ``(N, L, S)`` boolean, ``True`` = disallowed.
        num_heads: used only to build the head axis.
        query_len: required when only ``key_padding_mask`` is given.

    Returns:
        ``(N, 1, L, S)`` or ``(N, 1, 1, S)`` boolean mask, or ``None``.

    The head axis is left as size 1 and broadcast rather than expanded, so the
    mask costs ``N*S`` bools rather than ``N*H*L*S``.
    """
    if key_padding_mask is None and attn_mask is None:
        return None

    merged = None

    if key_padding_mask is not None:
        if key_padding_mask.dtype != torch.bool:
            key_padding_mask = key_padding_mask.bool()
        # (N, S) -> (N, 1, 1, S): broadcasts over heads and over queries.
        merged = key_padding_mask[:, None, None, :]

    if attn_mask is not None:
        if attn_mask.dtype != torch.bool:
            attn_mask = attn_mask.bool()
        if attn_mask.dim() == 2:  # (L, S)
            am = attn_mask[None, None, :, :]
        elif attn_mask.dim() == 3:  # (N, L, S)
            am = attn_mask[:, None, :, :]
        else:
            raise ValueError(f"attn_mask must be 2D or 3D, got {attn_mask.dim()}D")
        merged = am if merged is None else (merged | am)

    return merged


def causal_mask(seq_len: int, device=None) -> Tensor:
    """Upper-triangular ``(L, L)`` mask. ``True`` above the diagonal = disallowed.

    Not needed for the encoder, but the test suite uses it to prove the mask
    is applied with the correct orientation.
    """
    return torch.triu(
        torch.ones(seq_len, seq_len, dtype=torch.bool, device=device), diagonal=1
    )


# ---------------------------------------------------------------------------
# Positional encoding
# ---------------------------------------------------------------------------


def sinusoidal_positional_encoding(
    max_len: int, d_model: int, device=None, dtype=torch.float32
) -> Tensor:
    """Fixed sinusoidal position encoding, ``(max_len, d_model)``.

        PE(pos, 2i)   = sin(pos / 10000^(2i/d))
        PE(pos, 2i+1) = cos(pos / 10000^(2i/d))

    Why position has to be injected at all
    --------------------------------------
    Self-attention is permutation-equivariant: for any permutation matrix P,
    ``f(P X) = P f(X)``. Permuting the rows of X sends the score matrix S to
    ``P S P^T``; row-wise softmax commutes with a simultaneous row and column
    permutation; and ``P^T P = I`` reassembles the value term. The feed-forward
    block, LayerNorm and the residual are all position-wise, so the whole
    encoder inherits the property, and mean pooling makes the classifier
    permutation-*invariant*.

    In other words: with no position encoding, this model is an expressive bag
    of words. An RNN never has this problem because recurrence encodes order by
    construction.

    The rotation property
    ---------------------
    For each sine/cosine pair, ``PE(p+k) = M_k PE(p)`` where ``M_k`` is a 2x2
    rotation depending only on the offset ``k``, so relative distance is
    expressible as a linear map. Note that this guarantees the encoding is
    *defined* at unseen positions, not that learned attention patterns
    generalise there -- see Press et al. (ALiBi, ICLR 2022), who found
    sinusoidal models degrade beyond their training length.
    """
    if d_model % 2 != 0:
        raise ValueError(f"d_model must be even for sinusoidal PE, got {d_model}")

    position = torch.arange(max_len, dtype=torch.float32, device=device).unsqueeze(1)
    # exp(-log(10000) * 2i/d) == 10000^(-2i/d), computed in log space for stability.
    div_term = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32, device=device)
        * (-math.log(10000.0) / d_model)
    )

    pe = torch.zeros(max_len, d_model, dtype=torch.float32, device=device)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe.to(dtype)


# ---------------------------------------------------------------------------
# Pooling
# ---------------------------------------------------------------------------


def masked_mean_pool(x: Tensor, key_padding_mask: Optional[Tensor] = None) -> Tensor:
    """Mean over the sequence axis, ignoring padding. ``(N, L, E) -> (N, E)``.

    Args:
        x: ``(N, L, E)``
        key_padding_mask: ``(N, L)`` boolean, ``True`` = padding.

    A plain ``x.mean(dim=1)`` averages the padding vectors in, which makes a
    review's representation depend on how long its batch-mates happen to be.
    That bug is silent -- the model still trains, just worse -- and it is one of
    the four arms of the Task 4 padding ablation.
    """
    if key_padding_mask is None:
        return x.mean(dim=1)

    keep = (~key_padding_mask).unsqueeze(-1).to(x.dtype)  # (N, L, 1)
    total = (x * keep).sum(dim=1)  # (N, E)
    count = keep.sum(dim=1).clamp(min=1.0)  # (N, 1), guard the all-pad row
    return total / count
