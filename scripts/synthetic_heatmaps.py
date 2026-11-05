#!/usr/bin/env python3
"""Train on the synthetic tasks and plot the attention maps.

    python scripts/synthetic_heatmaps.py

The point of these figures is that the required computation is known in advance,
so the map can be checked rather than merely admired. What each task actually
demands differs, and the difference is itself worth reporting:

    reverse  THE ORACLE. Information must cross the sequence, so attention is
             the only path. Expect a clean anti-diagonal.
    copy     Attention is NOT needed -- the residual stream already carries
             token i to position i. Expect a diffuse map even at 100%
             accuracy. This is the instructive negative control.
    sort     Attention is needed but the solution is not unique. Expect
             column structure, not a crisp permutation.

The copy result is the one worth putting in the report: a model can score 100%
with attention that learned nothing, which is exactly why a good score on IMDb
proves nothing about the attention map.

Also plots the untrained model, because the before/after contrast demonstrates
learning at a glance.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from attn.data import SyntheticSequenceDataset, build_collate_fn  # noqa: E402
from attn.modules import SequenceTagger  # noqa: E402
from attn.train import train_synthetic  # noqa: E402
from attn.utils import seed_everything  # noqa: E402
from attn.viz import attention_entropy, plot_head_grid  # noqa: E402

EXPECTED = {
    "copy": "a DIFFUSE map -- the residual stream solves this without attention",
    "reverse": "a clean ANTI-DIAGONAL -- attention is the only path across positions",
    "sort": "COLUMN structure on value-bearing positions, not a clean permutation",
}


def attention_for(model, task: str, seq_len: int, num_symbols: int, seed: int = 7):
    ds = SyntheticSequenceDataset(task, 1, seq_len, num_symbols, seed=seed)
    collate = build_collate_fn(sequence_targets=True)
    input_ids, pad_mask, _ = collate([ds[0]])

    model.eval()
    with torch.no_grad():
        _, attentions = model(input_ids, pad_mask, need_weights=True)
    tokens = [str(t - 2) for t in input_ids[0].tolist()]
    return attentions, tokens


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", nargs="+", default=["copy", "reverse", "sort"])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--seq-len", type=int, default=12)
    p.add_argument("--num-symbols", type=int, default=10)
    args = p.parse_args()

    figures = ROOT / "figures"

    for task in args.tasks:
        print(f"\n{'=' * 60}\n{task.upper()}  (expected pattern: {EXPECTED[task]})\n{'=' * 60}")

        # --- before training ---
        seed_everything(0)
        untrained = SequenceTagger(
            vocab_size=args.num_symbols + 2, d_model=64, num_heads=2,
            num_layers=2, max_len=args.seq_len + 8, dropout=0.0,
        )
        attentions, tokens = attention_for(
            untrained, task, args.seq_len, args.num_symbols
        )
        plot_head_grid(
            attentions[0][0], tokens,
            figures / f"synthetic_{task}_untrained.png",
            title=f"{task}: layer 0, BEFORE training (near-uniform)",
        )
        print(f"  untrained layer-0 entropy: "
              f"{attention_entropy(attentions[0][0]):.3f} "
              f"(uniform would be {torch.tensor(float(args.seq_len)).log():.3f})")

        # --- train ---
        result = train_synthetic(
            task=task, epochs=args.epochs, seq_len=args.seq_len,
            num_symbols=args.num_symbols, verbose=True,
        )
        acc = result["final_token_acc"]
        print(f"  final token accuracy: {acc:.4f}")
        if acc < 0.99:
            print("  WARNING: below 99%. The implementation may be wrong, or the "
                  "task needs more epochs.")

        # --- after training ---
        attentions, tokens = attention_for(
            result["model"], task, args.seq_len, args.num_symbols
        )
        for li, attn in enumerate(attentions):
            plot_head_grid(
                attn[0], tokens,
                figures / f"synthetic_{task}_layer{li}_trained.png",
                title=f"{task}: layer {li} after training "
                      f"(expect {EXPECTED[task]})",
            )
        print(f"  trained layer-0 entropy:   "
              f"{attention_entropy(attentions[0][0]):.3f}  (lower = more peaked)")

    print(f"\nfigures -> {figures}")
    print("\nReverse is the gate: a trained reverse model that does not show an "
          "anti-diagonal has a bug, however good its loss curve looks.")
    print("Copy is the control: it reaches 100% with a diffuse map, because the "
          "residual path carries each token to its own position. That is the "
          "reason a good IMDb score says nothing about the attention map.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
