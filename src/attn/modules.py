"""Model components: single-head attention, multi-head attention, the encoder.

Tasks 1 and 2 of the project brief. Everything here is built from
``nn.Linear``, ``nn.LayerNorm`` and the pure tensor maths in ``functional.py``.
No high-level attention wrappers appear anywhere in the custom path.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from .functional import (
    build_attention_mask,
    masked_mean_pool,
    scaled_dot_product_attention,
    sinusoidal_positional_encoding,
)

__all__ = [
    "SingleHeadAttention",
    "MultiHeadAttention",
    "PositionalEncoding",
    "FeedForward",
    "EncoderLayer",
    "TransformerEncoder",
    "AttentionClassifier",
    "copy_weights_to_torch_mha",
]


# ---------------------------------------------------------------------------
# Task 1: single head
# ---------------------------------------------------------------------------


class SingleHeadAttention(nn.Module):
    """One attention head. The simplest correct thing that can be written.

    Shape trace for an input of ``(N, L, E)``:

        step  operation                           output shape
        1     x                                   (N, L, E)
        2     Q, K, V = Wq(x), Wk(x), Wv(x)       (N, L, E) each
        3     scores = Q @ K^T                    (N, L, L)
        4     scores / sqrt(d_k)                  (N, L, L)
        5     masked_fill                         (N, L, L)
        6     softmax(dim=-1)                     (N, L, L)
        7     attn @ V                            (N, L, E)

    Kept as its own class rather than a special case of MultiHeadAttention:
    the brief asks for it, and it is the clearest place to read the maths.
    """

    def __init__(self, embed_dim: int, bias: bool = True, dropout: float = 0.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.dropout = dropout
        self.w_q = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.w_k = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.w_v = nn.Linear(embed_dim, embed_dim, bias=bias)

    def forward(
        self,
        x: Tensor,
        key_padding_mask: Optional[Tensor] = None,
        attn_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Returns ``(output, attn_weights)``, shapes ``(N, L, E)`` and ``(N, L, L)``."""
        q, k, v = self.w_q(x), self.w_k(x), self.w_v(x)

        mask = build_attention_mask(key_padding_mask, attn_mask, num_heads=1)
        if mask is not None:
            mask = mask.squeeze(1)  # (N, 1, L, S) -> (N, 1, S), broadcasts over L

        out, attn = scaled_dot_product_attention(
            q, k, v, mask=mask, dropout_p=self.dropout, training=self.training
        )
        return out, attn


# ---------------------------------------------------------------------------
# Task 2: multi-head
# ---------------------------------------------------------------------------


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention by tensor reshaping -- no Python loop over heads.

    The reshape chain, batch-first throughout:

        step  operation                             shape            cost
        1     x                                     (N, L, E)        --
        2     .view(N, L, H, d_k)                   (N, L, H, d_k)   metadata only
        3     .transpose(1, 2)                      (N, H, L, d_k)   stride swap
        4     Q @ K^T / sqrt(d_k)                   (N, H, L, L)     batched GEMM
        5     softmax(-1) @ V                       (N, H, L, d_k)   batched GEMM
        6     .transpose(1, 2).contiguous()         (N, L, H, d_k)   THE ONE COPY
        7     .view(N, L, E) then out_proj          (N, L, E)        one GEMM

    Why no loop is needed
    ---------------------
    ``E == H * d_k`` on the innermost contiguous axis, so splitting the heads is
    a pure metadata rewrite: ``view`` and ``transpose`` change (shape, stride)
    and move no bytes. Heads then act as an extra batch dimension, so all H
    attention problems run as a single batched matrix multiply. Writing a loop
    turns one large GEMM into H small ones, which is slower through launch
    overhead and poorer arithmetic intensity -- not through FLOP count.

    Why step 6 needs ``.contiguous()``
    ----------------------------------
    After ``transpose(1, 2)`` the tensor has strides in which L and H are not
    adjacent in memory, so no single stride can describe the merged E axis and
    ``view`` raises. ``.contiguous()`` copies to row-major. This is the only
    real data movement in the whole module.

    Parameter count is ``4E^2 + 4E``, independent of head count -- three E x E
    projections plus the output projection, all with biases. The test suite
    asserts this equals ``nn.MultiheadAttention``'s count.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        bias: bool = True,
        match_torch_init: bool = True,
    ):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
            )
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout = dropout

        self.w_q = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.w_k = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.w_v = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)

        if match_torch_init:
            self._reset_parameters_like_torch()

    def _reset_parameters_like_torch(self) -> None:
        """Initialise exactly as ``nn.MultiheadAttention`` does.

        This is subtler than it looks. PyTorch packs Q, K and V into a single
        ``in_proj_weight`` of shape ``(3E, E)`` and applies ``xavier_uniform_``
        to that one tensor. Xavier's bound depends on ``fan_in + fan_out``:

            packed:   fan_in = E,  fan_out = 3E  ->  bound ~ sqrt(6 / 4E)
            separate: fan_in = E,  fan_out = E   ->  bound ~ sqrt(6 / 2E)

        So three independently Xavier-initialised Linears do NOT match a packed
        one -- they start with weights about 1.41x larger. For the equivalence
        test this is irrelevant (weights get copied), but for the Task 5
        benchmark it would mean comparing two differently-initialised models.

        We sidestep it by initialising the packed tensor and slicing it.
        """
        packed = torch.empty(3 * self.embed_dim, self.embed_dim)
        nn.init.xavier_uniform_(packed)
        E = self.embed_dim
        with torch.no_grad():
            self.w_q.weight.copy_(packed[0:E])
            self.w_k.weight.copy_(packed[E : 2 * E])
            self.w_v.weight.copy_(packed[2 * E : 3 * E])
            for lin in (self.w_q, self.w_k, self.w_v):
                if lin.bias is not None:
                    nn.init.constant_(lin.bias, 0.0)
            if self.out_proj.bias is not None:
                nn.init.constant_(self.out_proj.bias, 0.0)

    def forward(
        self,
        x: Tensor,
        key_padding_mask: Optional[Tensor] = None,
        attn_mask: Optional[Tensor] = None,
        need_weights: bool = True,
        average_attn_weights: bool = False,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        """Self-attention over ``x``.

        Args:
            x: ``(N, L, E)``.
            key_padding_mask: ``(N, L)`` bool, ``True`` = padding.
            attn_mask: ``(L, L)`` or ``(N, L, L)`` bool, ``True`` = disallowed.
            need_weights: return the attention probabilities.
            average_attn_weights: average the returned weights over heads.
                Defaults to ``False`` here, unlike ``nn.MultiheadAttention``,
                whose ``True`` default silently hides per-head structure and
                makes a correct implementation look wrong when plotted.

        Returns:
            ``(output, attn_weights)``; weights are ``(N, H, L, L)`` or
            ``(N, L, L)`` if averaged, or ``None`` if not requested.
        """
        N, L, E = x.shape
        H, d_k = self.num_heads, self.head_dim

        # --- project, then split heads (steps 2-3) ---
        q = self.w_q(x).view(N, L, H, d_k).transpose(1, 2)  # (N, H, L, d_k)
        k = self.w_k(x).view(N, L, H, d_k).transpose(1, 2)
        v = self.w_v(x).view(N, L, H, d_k).transpose(1, 2)

        mask = build_attention_mask(key_padding_mask, attn_mask, num_heads=H)

        # --- attention (steps 4-5) ---
        out, attn = scaled_dot_product_attention(
            q, k, v, mask=mask, dropout_p=self.dropout, training=self.training
        )

        # --- merge heads (steps 6-7) ---
        out = out.transpose(1, 2).contiguous().view(N, L, E)
        out = self.out_proj(out)

        if not need_weights:
            return out, None
        if average_attn_weights:
            attn = attn.mean(dim=1)
        return out, attn

    def extra_repr(self) -> str:
        return (
            f"embed_dim={self.embed_dim}, num_heads={self.num_heads}, "
            f"head_dim={self.head_dim}"
        )


def copy_weights_to_torch_mha(
    mine: MultiHeadAttention, theirs: nn.MultiheadAttention
) -> None:
    """Load our weights into ``nn.MultiheadAttention``. The equivalence recipe.

    PyTorch packs the three projections into ``in_proj_weight`` of shape
    ``(3E, E)``, ordered Q, K, V:

        rows [0   : E ]  ->  W_q
        rows [E   : 2E]  ->  W_k
        rows [2E  : 3E]  ->  W_v

    Both use ``(out_features, in_features)`` layout and compute ``x @ W.T + b``,
    so the mapping is a plain concatenation along dim 0.

    Three conditions must hold or the comparison is invalid:
      * dropout 0 and both modules in ``.eval()``
      * ``batch_first=True`` on theirs, to match our ``(N, L, E)``
      * our head split uses contiguous chunks -- head h owns features
        ``[h*d_k, (h+1)*d_k)`` -- which ``view(N, L, H, d_k)`` guarantees
    """
    if theirs.batch_first is not True:
        raise ValueError("nn.MultiheadAttention must be built with batch_first=True")
    if theirs.embed_dim != mine.embed_dim or theirs.num_heads != mine.num_heads:
        raise ValueError("embed_dim / num_heads mismatch between the two modules")

    with torch.no_grad():
        theirs.in_proj_weight.copy_(
            torch.cat([mine.w_q.weight, mine.w_k.weight, mine.w_v.weight], dim=0)
        )
        if theirs.in_proj_bias is not None and mine.w_q.bias is not None:
            theirs.in_proj_bias.copy_(
                torch.cat([mine.w_q.bias, mine.w_k.bias, mine.w_v.bias], dim=0)
            )
        theirs.out_proj.weight.copy_(mine.out_proj.weight)
        if theirs.out_proj.bias is not None and mine.out_proj.bias is not None:
            theirs.out_proj.bias.copy_(mine.out_proj.bias)


# ---------------------------------------------------------------------------
# Positional encoding
# ---------------------------------------------------------------------------


class PositionalEncoding(nn.Module):
    """Sinusoidal, learned, or none -- selected by one constructor flag.

    Keeping all three behind one flag means the Task 4 ablation runs on
    identical code with one argument changed, rather than on three separately
    written models.
    """

    def __init__(
        self,
        d_model: int,
        max_len: int,
        kind: str = "sinusoidal",
        dropout: float = 0.0,
        scale_embeddings: bool = True,
    ):
        super().__init__()
        if kind not in ("sinusoidal", "learned", "none"):
            raise ValueError(f"unknown positional encoding: {kind}")
        self.kind = kind
        self.d_model = d_model
        self.max_len = max_len
        # The original paper multiplies embeddings by sqrt(d_model) before
        # adding PE. The point is scale matching: token embeddings are
        # initialised with std = d_model**-0.5, so after scaling their std is
        # ~1.0 -- comparable to the sinusoids, whose RMS is ~0.707. Without it
        # the position signal swamps the token signal (or vice versa) and the
        # model wastes capacity rebalancing them.
        self.scale_embeddings = scale_embeddings
        self.dropout = nn.Dropout(dropout)

        if kind == "sinusoidal":
            # A buffer, not a parameter: it moves with .to(device) but is never
            # optimised and does not appear in the parameter count.
            self.register_buffer(
                "pe", sinusoidal_positional_encoding(max_len, d_model), persistent=False
            )
        elif kind == "learned":
            self.pos_embedding = nn.Embedding(max_len, d_model)
            # std 1.0, not BERT's 0.02: the learned table has to start on the
            # same scale as the sinusoids it is being compared against, or the
            # Task 4 ablation measures initialisation scale rather than the
            # encoding scheme.
            nn.init.normal_(self.pos_embedding.weight, std=1.0)

    def forward(self, x: Tensor) -> Tensor:
        """``(N, L, E) -> (N, L, E)``."""
        N, L, E = x.shape
        if L > self.max_len and self.kind == "learned":
            raise ValueError(
                f"sequence length {L} exceeds max_len {self.max_len}; a learned "
                "positional embedding has no value defined beyond its table. "
                "This is exactly the extrapolation failure the sinusoidal "
                "variant is supposed to avoid -- compare them rather than "
                "assuming."
            )

        # Applied for every kind, including "none". If the no-PE arm also
        # skipped the scaling it would differ from the others in two ways at
        # once, and the ablation would not isolate the encoding.
        if self.scale_embeddings:
            x = x * (self.d_model**0.5)

        if self.kind == "sinusoidal":
            if L > self.pe.size(0):
                # Extend on the fly so train-at-256, evaluate-at-512 works.
                pe = sinusoidal_positional_encoding(L, self.d_model, device=x.device)
                x = x + pe.to(x.dtype).unsqueeze(0)
            else:
                x = x + self.pe[:L].to(x.dtype).unsqueeze(0)
        elif self.kind == "learned":
            pos = torch.arange(L, device=x.device).unsqueeze(0)
            x = x + self.pos_embedding(pos)
        # kind == "none": deliberately nothing. The model is then a bag of
        # words, which is the point of that ablation arm.

        return self.dropout(x)


# ---------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------


class FeedForward(nn.Module):
    """Position-wise feed-forward: ``d_model -> dim_feedforward -> d_model``."""

    def __init__(
        self, d_model: int, dim_feedforward: int, dropout: float = 0.0, activation: str = "gelu"
    ):
        super().__init__()
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout = nn.Dropout(dropout)
        if activation == "gelu":
            self.activation = nn.GELU()
        elif activation == "relu":
            self.activation = nn.ReLU()
        else:
            raise ValueError(f"unknown activation: {activation}")

    def forward(self, x: Tensor) -> Tensor:
        return self.linear2(self.dropout(self.activation(self.linear1(x))))


class EncoderLayer(nn.Module):
    """One encoder block, with normalisation placement behind a flag.

    Pre-LN (``norm_first=True``):
        x = x + Dropout(MHSA(LN(x)))
        x = x + Dropout(FFN(LN(x)))

    Post-LN (``norm_first=False``):
        x = LN(x + Dropout(MHSA(x)))
        x = LN(x + Dropout(FFN(x)))

    Why it matters (Task 3, section 2)
    ----------------------------------
    Xiong et al. (ICML 2020) show by mean-field analysis that at initialisation
    Post-LN has large gradients near the output with no discount for depth,
    while Pre-LN's scale down with depth -- which is why Post-LN needs
    learning-rate warmup and Pre-LN largely does not.

    The residual-variance picture: in Pre-LN each branch adds order-1 variance
    and the identity path carries gradients unattenuated, so Var(x_L) grows like
    L. In Post-LN a LayerNorm Jacobian sits on the gradient path at every layer,
    which can make bottom-layer gradients vanish while top-layer ones stay large.

    At two layers both train fine and the difference will not show. To
    demonstrate the theory, build a 6-12 layer stack with no warmup and a large
    learning rate, then plot per-layer gradient norms at step 0 for both --
    see ``scripts/gradient_norms.py``.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dim_feedforward: int,
        dropout: float = 0.1,
        norm_first: bool = True,
        activation: str = "gelu",
        attn_impl: str = "custom",
    ):
        super().__init__()
        self.norm_first = norm_first
        self.attn_impl = attn_impl

        if attn_impl == "custom":
            self.self_attn = MultiHeadAttention(d_model, num_heads, dropout=dropout)
        elif attn_impl in ("torch_weights", "torch_fast"):
            # The Task 5 comparison arms. Same hyper-parameters, same parameter
            # count; only the implementation and the need_weights flag differ.
            self.self_attn = nn.MultiheadAttention(
                d_model, num_heads, dropout=dropout, batch_first=True
            )
        else:
            raise ValueError(f"unknown attn_impl: {attn_impl}")

        self.ffn = FeedForward(d_model, dim_feedforward, dropout, activation)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def _attn_block(
        self,
        x: Tensor,
        key_padding_mask: Optional[Tensor],
        need_weights: bool,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        if self.attn_impl == "custom":
            out, attn = self.self_attn(
                x, key_padding_mask=key_padding_mask, need_weights=need_weights
            )
        elif self.attn_impl == "torch_weights":
            out, attn = self.self_attn(
                x, x, x,
                key_padding_mask=key_padding_mask,
                need_weights=True,
                average_attn_weights=False,
            )
        else:  # torch_fast
            # need_weights=False lets PyTorch dispatch into
            # F.scaled_dot_product_attention and its fused backends, which never
            # materialise the (N, H, L, L) probability matrix in HBM. This flag
            # is the single biggest lever in the Task 5 benchmark.
            out, attn = self.self_attn(
                x, x, x, key_padding_mask=key_padding_mask, need_weights=False
            )
        return self.dropout1(out), attn

    def forward(
        self,
        x: Tensor,
        key_padding_mask: Optional[Tensor] = None,
        need_weights: bool = False,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        if self.norm_first:
            attn_out, attn = self._attn_block(self.norm1(x), key_padding_mask, need_weights)
            x = x + attn_out
            x = x + self.dropout2(self.ffn(self.norm2(x)))
        else:
            attn_out, attn = self._attn_block(x, key_padding_mask, need_weights)
            x = self.norm1(x + attn_out)
            x = self.norm2(x + self.dropout2(self.ffn(x)))
        return x, attn


class TransformerEncoder(nn.Module):
    """A stack of encoder layers, with a final LayerNorm when using Pre-LN."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_layers: int,
        dim_feedforward: int,
        dropout: float = 0.1,
        norm_first: bool = True,
        activation: str = "gelu",
        attn_impl: str = "custom",
    ):
        super().__init__()
        # Built independently rather than by deepcopy, so each layer gets its
        # own initialisation. (PyTorch's nn.TransformerEncoder deep-copies the
        # prototype layer, so every layer starts identical -- its own docs
        # recommend re-initialising afterwards.)
        self.layers = nn.ModuleList(
            [
                EncoderLayer(
                    d_model, num_heads, dim_feedforward, dropout,
                    norm_first=norm_first, activation=activation, attn_impl=attn_impl,
                )
                for _ in range(num_layers)
            ]
        )
        # With Pre-LN the residual stream is never normalised on the way out,
        # so its variance grows with depth. A final LayerNorm fixes that.
        self.final_norm = nn.LayerNorm(d_model) if norm_first else None

    def forward(
        self,
        x: Tensor,
        key_padding_mask: Optional[Tensor] = None,
        need_weights: bool = False,
    ) -> Tuple[Tensor, list]:
        attentions = []
        for layer in self.layers:
            x, attn = layer(x, key_padding_mask=key_padding_mask, need_weights=need_weights)
            if need_weights and attn is not None:
                attentions.append(attn)
        if self.final_norm is not None:
            x = self.final_norm(x)
        return x, attentions


class AttentionClassifier(nn.Module):
    """Embedding -> positional encoding -> encoder -> pooling -> linear head.

    The ``use_attention_mask`` and ``use_masked_pooling`` flags exist so the
    Task 4 padding ablation can cross them:

        arm A: mask + masked pool   -> correct
        arm B: no mask + masked pool-> attention attends to <pad>
        arm C: mask + plain mean    -> the common silent bug
        arm D: neither              -> worst
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        dim_feedforward: Optional[int] = None,
        dropout: float = 0.1,
        max_len: int = 256,
        num_classes: int = 2,
        pos_encoding: str = "sinusoidal",
        norm_first: bool = True,
        activation: str = "gelu",
        attn_impl: str = "custom",
        use_attention_mask: bool = True,
        use_masked_pooling: bool = True,
        pad_idx: int = 0,
    ):
        super().__init__()
        dim_feedforward = dim_feedforward or 4 * d_model
        self.pad_idx = pad_idx
        self.use_attention_mask = use_attention_mask
        self.use_masked_pooling = use_masked_pooling
        self.d_model = d_model

        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        # std = d_model**-0.5 so that after PositionalEncoding's sqrt(d_model)
        # scaling the embeddings have unit variance, matching the amplitude of
        # the sinusoids they are added to.
        nn.init.normal_(self.embedding.weight, std=d_model**-0.5)
        with torch.no_grad():
            self.embedding.weight[pad_idx].zero_()

        self.pos_encoding = PositionalEncoding(
            d_model, max_len, kind=pos_encoding, dropout=dropout
        )
        self.encoder = TransformerEncoder(
            d_model, num_heads, num_layers, dim_feedforward, dropout,
            norm_first=norm_first, activation=activation, attn_impl=attn_impl,
        )
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(
        self,
        input_ids: Tensor,
        key_padding_mask: Optional[Tensor] = None,
        need_weights: bool = False,
    ) -> Tuple[Tensor, list]:
        """``(N, L) -> (N, num_classes)``, plus per-layer attention if requested."""
        x = self.embedding(input_ids)
        x = self.pos_encoding(x)

        attn_mask_arg = key_padding_mask if self.use_attention_mask else None
        x, attentions = self.encoder(
            x, key_padding_mask=attn_mask_arg, need_weights=need_weights
        )

        pool_mask = key_padding_mask if self.use_masked_pooling else None
        pooled = masked_mean_pool(x, pool_mask)
        return self.classifier(pooled), attentions


class SequenceTagger(nn.Module):
    """Per-position classifier for the synthetic copy / reverse / sort tasks.

    Same encoder, different head: predicts a token at every position rather
    than one label for the sequence. The synthetic tasks need this because
    their targets are sequences.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        num_heads: int = 2,
        num_layers: int = 2,
        dim_feedforward: Optional[int] = None,
        dropout: float = 0.0,
        max_len: int = 32,
        pos_encoding: str = "sinusoidal",
        norm_first: bool = True,
        attn_impl: str = "custom",
        pad_idx: int = 0,
    ):
        super().__init__()
        dim_feedforward = dim_feedforward or 4 * d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        nn.init.normal_(self.embedding.weight, std=d_model**-0.5)
        self.pos_encoding = PositionalEncoding(
            d_model, max_len, kind=pos_encoding, dropout=dropout
        )
        self.encoder = TransformerEncoder(
            d_model, num_heads, num_layers, dim_feedforward, dropout,
            norm_first=norm_first, attn_impl=attn_impl,
        )
        self.head = nn.Linear(d_model, vocab_size)

    def forward(
        self,
        input_ids: Tensor,
        key_padding_mask: Optional[Tensor] = None,
        need_weights: bool = False,
    ) -> Tuple[Tensor, list]:
        x = self.embedding(input_ids)
        x = self.pos_encoding(x)
        x, attentions = self.encoder(
            x, key_padding_mask=key_padding_mask, need_weights=need_weights
        )
        return self.head(x), attentions
