#!/usr/bin/env python3
"""Plot the IMDb review-length histogram with the truncation cutoffs marked.

    python scripts/plot_length_histogram.py

Choose the cutoff from this plot, then report what fraction of reviews it
truncates. The number bounds what the accuracy can mean: a model that never
sees the last third of a review cannot be judged as if it did.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from attn.data import load_imdb, tokenize  # noqa: E402
from attn.utils import save_results  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cutoffs", nargs="+", type=int, default=[128, 256, 512])
    p.add_argument("--cache-dir", default=None)
    args = p.parse_args()

    print("loading IMDb and tokenising the training split...")
    ds = load_imdb(cache_dir=args.cache_dir)
    lengths = np.array([len(tokenize(t)) for t in ds["train"]["text"]])

    stats = {
        "count": int(lengths.size),
        "mean": float(lengths.mean()),
        "median": float(np.median(lengths)),
        "p90": float(np.percentile(lengths, 90)),
        "p95": float(np.percentile(lengths, 95)),
        "p99": float(np.percentile(lengths, 99)),
        "max": int(lengths.max()),
        "truncated_fraction": {
            str(c): float((lengths > c).mean()) for c in args.cutoffs
        },
    }

    print(f"\n  reviews       {stats['count']:,}")
    print(f"  mean length   {stats['mean']:.0f} tokens")
    print(f"  median        {stats['median']:.0f}")
    print(f"  p90 / p95     {stats['p90']:.0f} / {stats['p95']:.0f}")
    print(f"  p99 / max     {stats['p99']:.0f} / {stats['max']}")
    print("\n  truncation cost:")
    for c in args.cutoffs:
        frac = stats["truncated_fraction"][str(c)]
        print(f"    at {c:5d} tokens: {frac:6.1%} of reviews are cut")

    _plot(lengths, args.cutoffs)
    save_results(stats, str(ROOT / "results"), "length_histogram")
    return 0


def _plot(lengths: np.ndarray, cutoffs: list[int]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(lengths, bins=120, range=(0, 1500), color="#2B5F86", alpha=0.8)

    colors = ["#C0531F", "#8A3A14", "#5C2609"]
    for c, colour in zip(cutoffs, colors):
        frac = (lengths > c).mean()
        ax.axvline(c, color=colour, linestyle="--", linewidth=1.5,
                   label=f"{c} tokens ({frac:.0%} truncated)")

    ax.set_xlabel("review length (tokens)")
    ax.set_ylabel("number of reviews")
    ax.set_title("IMDb training review lengths, with truncation cutoffs")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()

    out = ROOT / "figures" / "length_histogram.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"\n  figure -> {out}")


if __name__ == "__main__":
    raise SystemExit(main())
