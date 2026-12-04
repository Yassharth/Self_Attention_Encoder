"""Attention heatmaps, loss curves and attention rollout.

Plotting notes that matter for marks
------------------------------------
* Plot a 20-40 token excerpt, not 256. A 256x256 heatmap is unreadable at
  figure size and tells the reader nothing.
* Plot per-head maps, not just the head-average. Averaging hides exactly the
  specialisation that makes the figure interesting (Voita et al. 2019).
* Plot before AND after training. An untrained model gives a near-uniform map;
  the contrast is the strongest cheap visual in the project.
* Frame these as a picture of the computation, not as evidence of what the
  model "pays attention to" -- see Jain & Wallace (2019) and the reply by
  Wiegreffe & Pinter (2019).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

__all__ = [
    "plot_attention_heatmap",
    "plot_head_grid",
    "plot_loss_curves",
    "attention_rollout",
    "plot_ablation_bars",
    "attention_entropy",
]


def _lazy_plt():
    import matplotlib

    matplotlib.use("Agg")  # no display in a container or on a cloud GPU box
    import matplotlib.pyplot as plt

    return plt


# ---------------------------------------------------------------------------
# Heatmaps
# ---------------------------------------------------------------------------


def plot_attention_heatmap(
    attn: torch.Tensor,
    tokens: Sequence[str],
    out_path: str | Path,
    title: str = "Attention",
    max_tokens: int = 32,
    cmap: str = "viridis",
    vmax: Optional[float] = None,
) -> Path:
    """Plot one ``(L, L)`` attention matrix with token labels on both axes.

    Args:
        attn: ``(L, L)`` attention probabilities, queries on rows.
        tokens: token strings, same length as the matrix.
        vmax: share this across heads when comparing them, otherwise each head
            is normalised to its own maximum and they are not comparable.
    """
    plt = _lazy_plt()
    attn = attn.detach().cpu().float().numpy()

    n = min(max_tokens, len(tokens), attn.shape[0])
    attn, tokens = attn[:n, :n], list(tokens[:n])

    fig, ax = plt.subplots(figsize=(max(6, n * 0.3), max(5, n * 0.28)))
    im = ax.imshow(attn, cmap=cmap, vmin=0.0, vmax=vmax, aspect="auto")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(tokens, rotation=90, fontsize=7)
    ax.set_yticklabels(tokens, fontsize=7)
    ax.set_xlabel("key (attended to)")
    ax.set_ylabel("query (attending from)")
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_head_grid(
    attn: torch.Tensor,
    tokens: Sequence[str],
    out_path: str | Path,
    title: str = "Per-head attention",
    max_tokens: int = 24,
    cmap: str = "viridis",
) -> Path:
    """Grid of all heads for one layer, on a shared colour scale.

    The shared scale is the point: heads differ enormously in how peaked they
    are, and per-head normalisation would hide that.
    """
    plt = _lazy_plt()
    attn = attn.detach().cpu().float().numpy()
    H = attn.shape[0]
    n = min(max_tokens, len(tokens), attn.shape[-1])
    attn, tokens = attn[:, :n, :n], list(tokens[:n])

    vmax = float(attn.max())
    ncols = min(4, H)
    nrows = (H + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.6 * nrows), squeeze=False)
    for h in range(nrows * ncols):
        ax = axes[h // ncols][h % ncols]
        if h >= H:
            ax.axis("off")
            continue
        im = ax.imshow(attn[h], cmap=cmap, vmin=0.0, vmax=vmax, aspect="auto")
        ent = attention_entropy(torch.from_numpy(attn[h]))
        ax.set_title(f"head {h}  (entropy {ent:.2f})", fontsize=9)
        if n <= 24:
            ax.set_xticks(range(n))
            ax.set_yticks(range(n))
            ax.set_xticklabels(tokens, rotation=90, fontsize=6)
            ax.set_yticklabels(tokens, fontsize=6)
        else:
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(title, fontsize=11)
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def attention_entropy(attn: torch.Tensor) -> float:
    """Mean entropy of the attention rows, in nats.

    A useful scalar summary: a peaked head has low entropy, a diffuse one high.
    At initialisation every head sits near ``log(L)``; training should pull
    some of them down. Plotting this before and after is a compact way to show
    that the model learned something structural.
    """
    p = attn.detach().cpu().float().clamp_min(1e-12)
    return float((-(p * p.log()).sum(dim=-1)).mean())


# ---------------------------------------------------------------------------
# Attention rollout
# ---------------------------------------------------------------------------


def attention_rollout(attentions: List[torch.Tensor], add_residual: bool = True) -> torch.Tensor:
    """Aggregate attention across layers (Abnar & Zuidema, 2020).

    Raw per-layer maps do not compose: what layer 2 attends to is already a
    mixture produced by layer 1. Rollout accounts for that by multiplying the
    per-layer matrices, with ``0.5 * A + 0.5 * I`` to model the residual
    connection carrying information forward unchanged.

    Args:
        attentions: list of ``(N, H, L, L)`` tensors, one per layer.

    Returns:
        ``(N, L, L)`` rolled-out attention.
    """
    if not attentions:
        raise ValueError("no attention tensors given")

    result = None
    for attn in attentions:
        a = attn.detach().cpu().float().mean(dim=1)  # average heads -> (N, L, L)
        if add_residual:
            eye = torch.eye(a.size(-1)).unsqueeze(0).expand_as(a)
            a = 0.5 * a + 0.5 * eye
            a = a / a.sum(dim=-1, keepdim=True)
        result = a if result is None else torch.bmm(a, result)
    return result


# ---------------------------------------------------------------------------
# Curves and bars
# ---------------------------------------------------------------------------


def plot_loss_curves(
    histories: Dict[str, List[Dict]],
    out_path: str | Path,
    title: str = "Training loss",
    key: str = "train_loss",
) -> Path:
    """Overlay loss curves from several runs.

    Pass ``{label: history}``. For multi-seed arms, pass the mean and draw the
    standard deviation as a band -- a single seed is not a curve, it is one
    sample from one.
    """
    plt = _lazy_plt()
    fig, ax = plt.subplots(figsize=(7, 4.5))

    for label, history in histories.items():
        ys = [h[key] for h in history if key in h]
        ax.plot(range(1, len(ys) + 1), ys, marker="o", markersize=3, label=label)

    ax.set_xlabel("epoch")
    ax.set_ylabel(key.replace("_", " "))
    ax.set_title(title)
    ax.grid(alpha=0.3)
    if len(histories) > 1:
        ax.legend(fontsize=8)
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_ablation_bars(
    results: Dict[str, List[float]],
    out_path: str | Path,
    title: str = "Ablation",
    ylabel: str = "test accuracy",
    noise_floor: Optional[float] = None,
) -> Path:
    """Bar chart with error bars and individual seed points.

    Args:
        results: ``{arm_label: [accuracy per seed]}``.
        noise_floor: draw a band of this half-width around the best arm, to
            make visible which differences are inside the noise.

    Showing the individual points matters: a mean with an error bar can hide a
    bimodal arm, where two seeds diverged for a real reason.

    Drawn as points with whiskers rather than bars. A bar has to start at zero
    to be honest, and on a zero-based axis differences of a few tenths of a
    point -- the scale every arm here lives on -- are invisible.
    """
    plt = _lazy_plt()
    labels = list(results.keys())
    means = [float(np.mean(results[k])) for k in labels]
    stds = [float(np.std(results[k], ddof=1)) if len(results[k]) > 1 else 0.0 for k in labels]

    fig, ax = plt.subplots(figsize=(max(5, 1.4 * len(labels)), 4.5))
    x = np.arange(len(labels))
    ax.errorbar(x, means, yerr=stds, fmt="s", markersize=8, capsize=6, color="#2B5F86",
                label="mean ± std", zorder=2)

    for i, k in enumerate(labels):
        pts = results[k]
        jitter = np.linspace(-0.12, 0.12, len(pts)) if len(pts) > 1 else [0.0]
        ax.scatter(i + np.asarray(jitter), pts, color="#C0531F", zorder=3, s=18,
                   label="individual seeds" if i == 0 else None)
    ax.set_xlim(-0.6, len(labels) - 0.4)

    if noise_floor is not None:
        best = max(means)
        ax.axhspan(best - noise_floor, best + noise_floor, alpha=0.12, color="grey",
                   label=f"+/-{noise_floor:.3f} noise floor")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
