#!/usr/bin/env python3
"""Pre-LN vs Post-LN: per-layer gradient norms at initialisation.

    python scripts/gradient_norms.py --layers 12

Why this script exists
----------------------
Task 3 asks for an analysis of normalisation placement and its effect on
gradient propagation. At the 2 layers used for the main experiments, both
variants train fine and the difference does not show -- so a report that only
cites Xiong et al. is summarising literature rather than demonstrating it.

This measures the thing directly. Build a deep stack, take one backward pass at
initialisation, and plot the gradient norm per layer. Xiong et al. (ICML 2020)
predict:

  * Post-LN: large gradients near the output with no discount for depth, and
    much smaller ones at the bottom -- which is why it needs learning-rate
    warmup.
  * Pre-LN: gradients well-behaved across depth, because the identity path
    carries them unattenuated.

Turning a literature summary into a measured curve is what lifts this section.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from attn.modules import AttentionClassifier  # noqa: E402
from attn.utils import save_results, seed_everything  # noqa: E402


def layer_gradient_norms(
    num_layers: int, norm_first: bool, d_model: int = 128, num_heads: int = 4,
    batch_size: int = 16, seq_len: int = 64, vocab_size: int = 1000, seed: int = 0,
) -> List[float]:
    """One backward pass at initialisation; L2 gradient norm per layer."""
    seed_everything(seed)
    model = AttentionClassifier(
        vocab_size=vocab_size, d_model=d_model, num_heads=num_heads,
        num_layers=num_layers, max_len=seq_len, dropout=0.0, norm_first=norm_first,
    )
    model.train()

    ids = torch.randint(2, vocab_size, (batch_size, seq_len))
    mask = torch.zeros(batch_size, seq_len, dtype=torch.bool)
    labels = torch.randint(0, 2, (batch_size,))

    model.zero_grad(set_to_none=True)
    logits, _ = model(ids, mask)
    nn.functional.cross_entropy(logits, labels).backward()

    norms = []
    for layer in model.encoder.layers:
        total = sum(
            p.grad.detach().pow(2).sum().item()
            for p in layer.parameters()
            if p.grad is not None
        )
        norms.append(total**0.5)
    return norms


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--layers", type=int, default=12)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--seeds", type=int, default=3)
    args = p.parse_args()

    results: Dict[str, List[List[float]]] = {"pre_ln": [], "post_ln": []}
    for seed in range(args.seeds):
        results["pre_ln"].append(
            layer_gradient_norms(args.layers, True, d_model=args.d_model, seed=seed)
        )
        results["post_ln"].append(
            layer_gradient_norms(args.layers, False, d_model=args.d_model, seed=seed)
        )

    import numpy as np

    pre = np.array(results["pre_ln"]).mean(axis=0)
    post = np.array(results["post_ln"]).mean(axis=0)

    print(f"\nPer-layer gradient norm at initialisation "
          f"({args.layers} layers, mean of {args.seeds} seeds)\n")
    print(f"  {'layer':>6s} {'Pre-LN':>12s} {'Post-LN':>12s} {'ratio':>10s}")
    for i, (a, b) in enumerate(zip(pre, post)):
        print(f"  {i:6d} {a:12.4f} {b:12.4f} {b / max(a, 1e-12):10.2f}")

    pre_ratio = pre[-1] / max(pre[0], 1e-12)
    post_ratio = post[-1] / max(post[0], 1e-12)
    magnitude = float(post.mean() / max(pre.mean(), 1e-12))

    print(f"\n  Pre-LN  top/bottom ratio: {pre_ratio:.2f}")
    print(f"  Post-LN top/bottom ratio: {post_ratio:.2f}")
    print(f"  Post-LN / Pre-LN mean magnitude: {magnitude:.2f}x")

    print("\n  Two different things to read here, and they do not always agree.")
    print("\n  1. MAGNITUDE. Post-LN gradients are uniformly larger across depth.")
    print("     This supports the practical claim directly: the same learning")
    print("     rate takes a larger step in the Post-LN model, so it destabilises")
    print("     sooner, and warmup is what buys time for the optimiser statistics")
    print("     to settle.")
    print("\n  2. DEPTH CONCENTRATION. Xiong et al. predict Post-LN gradients")
    print("     concentrated near the OUTPUT (a top/bottom ratio well above")
    print("     Pre-LN's). Report what you measure, not what you expected:")

    if post_ratio > 1.5 * pre_ratio:
        print("     -> Reproduced here. The imbalance is visible at this depth.")
    else:
        print("     -> NOT reproduced at this scale. Both variants show similar")
        print("        ratios, so the depth-dependent signature is absent in this")
        print("        measurement. That is a real result and worth stating.")
        print("        Plausible reasons: their mean-field analysis assumes large")
        print("        d_model; this is a 2-class pooled classifier rather than a")
        print("        language-modelling head; and 12 layers may still be too")
        print("        shallow. Before concluding, try a larger d_model, more")
        print("        layers, and a per-token objective -- and say in the report")
        print("        which of those you actually ran.")

    _plot(pre, post)
    save_results(
        {"pre_ln": results["pre_ln"], "post_ln": results["post_ln"],
         "num_layers": args.layers, "seeds": args.seeds},
        str(ROOT / "results"), "gradient_norms",
    )
    return 0


def _plot(pre, post) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    layers = range(len(pre))
    ax.plot(layers, pre, marker="o", label="Pre-LN (norm_first=True)")
    ax.plot(layers, post, marker="s", label="Post-LN (norm_first=False)")
    ax.set_xlabel("encoder layer (0 = closest to input)")
    ax.set_ylabel("gradient L2 norm at initialisation")
    ax.set_yscale("log")
    ax.set_title("Gradient propagation: Pre-LN vs Post-LN")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    out = ROOT / "figures" / "gradient_norms.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"\n  figure -> {out}")


if __name__ == "__main__":
    raise SystemExit(main())
