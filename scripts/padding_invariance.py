#!/usr/bin/env python3
"""Padding invariance on trained models: the number accuracy cannot show.

    python scripts/padding_invariance.py --epochs 3 --seed 0

Trains one seed of each padding arm (A-D), then scores every test review
twice:

  * unpadded -- reviews grouped by exact length, so no batch contains padding
  * padded   -- every review right-padded to max_len (256) with its pad mask

A correct model (arm A: attention mask + masked pooling) must give the same
logits both ways, to float tolerance. Arms B-D need not, and the question is by
how much: what fraction of test predictions *flip* purely because of how much
padding the review shares a batch with.

Also measures how much attention mass real query tokens place on padding keys
in the padded condition -- exactly zero wherever the mask is applied.

Writes ``results/padding_invariance.json``.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from attn.data import PAD_IDX, make_imdb_loaders  # noqa: E402
from attn.train import train_classifier  # noqa: E402
from attn.utils import get_device, load_config, save_results  # noqa: E402

ARMS = {
    "pad_both": "A: mask + masked mean",
    "pad_nomask": "B: no mask + masked mean",
    "pad_nopool": "C: mask + plain mean",
    "pad_neither": "D: no mask + plain mean",
}


@torch.no_grad()
def logits_unpadded(model, sequences: List[List[int]], device, batch: int = 256) -> torch.Tensor:
    """Score each review in a batch of reviews of identical length: no padding at all."""
    by_len: Dict[int, List[int]] = defaultdict(list)
    for i, s in enumerate(sequences):
        by_len[len(s)].append(i)
    out = torch.empty(len(sequences), 2)
    for length, idx in by_len.items():
        for k in range(0, len(idx), batch):
            chunk = idx[k : k + batch]
            ids = torch.tensor([sequences[i] for i in chunk], device=device)
            mask = torch.zeros(len(chunk), length, dtype=torch.bool, device=device)
            logits, _ = model(ids, mask)
            out[chunk] = logits.float().cpu()
    return out


@torch.no_grad()
def logits_padded(model, sequences: List[List[int]], pad_to: int, device, batch: int = 128):
    """Score each review right-padded to ``pad_to``; also return attention mass on pads."""
    out = torch.empty(len(sequences), 2)
    pad_mass: List[float] = []
    for k in range(0, len(sequences), batch):
        chunk = sequences[k : k + batch]
        ids = torch.full((len(chunk), pad_to), PAD_IDX, dtype=torch.long)
        mask = torch.ones(len(chunk), pad_to, dtype=torch.bool)
        for i, s in enumerate(chunk):
            ids[i, : len(s)] = torch.tensor(s)
            mask[i, : len(s)] = False
        ids, mask = ids.to(device), mask.to(device)

        want_attn = k < 1024  # attention mass on a 1,024-review subset is plenty
        logits, attns = model(ids, mask, need_weights=want_attn)
        out[k : k + len(chunk)] = logits.float().cpu()

        if want_attn:
            real_q = (~mask)[:, None, :, None].float()  # (N, 1, L, 1): real queries only
            for a in attns:  # (N, H, L, S) per layer
                on_pad = (a * mask[:, None, None, :].float()).sum(-1, keepdim=True)
                pad_mass.append(float((on_pad * real_q).sum() / (real_q.sum() * a.size(1))))
    return out, (float(np.mean(pad_mass)) if pad_mass else None)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    args = p.parse_args()
    device = get_device(args.device)

    base = load_config(str(ROOT / "configs" / "base.yaml"))
    print("building data pipeline...", flush=True)
    train_loader, val_loader, test_loader, vocab, stats = make_imdb_loaders(
        vocab_size=base.vocab_size, min_freq=base.min_freq, max_len=base.max_len,
        batch_size=base.batch_size, truncation=base.truncation, seed=0,
        num_workers=base.num_workers,
    )
    test_ds = test_loader.dataset
    sequences = [s for s in test_ds.sequences]
    labels = torch.tensor(test_ds.labels)
    frac_short = float(np.mean([len(s) < base.max_len for s in sequences]))
    print(f"  test reviews: {len(sequences):,}; shorter than {base.max_len} tokens "
          f"(so padded in the padded condition): {100 * frac_short:.1f}%", flush=True)

    rows = {}
    for arm, desc in ARMS.items():
        cfg = load_config(str(ROOT / "configs" / f"{arm}.yaml"), seed=args.seed,
                          epochs=args.epochs)
        print(f"\n{desc}: training seed {args.seed}...", flush=True)
        result = train_classifier(cfg, train_loader, val_loader, test_loader,
                                  vocab_size=len(vocab), device=device, verbose=False)
        model = result["model"].eval()

        a = logits_unpadded(model, sequences, device)
        b, pad_mass = logits_padded(model, sequences, base.max_len, device)
        pred_a, pred_b = a.argmax(-1), b.argmax(-1)
        diff = (a - b).abs().max(-1).values
        short = torch.tensor([len(s) < base.max_len for s in sequences])

        row = {
            "arm": desc,
            "test_acc_standard_batches": result["test_acc"],
            "test_acc_unpadded": float((pred_a == labels).float().mean()),
            "test_acc_padded_to_max_len": float((pred_b == labels).float().mean()),
            "prediction_flip_rate": float((pred_a != pred_b).float().mean()),
            "prediction_flip_rate_among_padded_reviews": float((pred_a != pred_b)[short].float().mean()),
            "max_abs_logit_diff": float(diff.max()),
            "median_abs_logit_diff_padded_reviews": float(diff[short].median()),
            "attention_mass_on_pad_keys": pad_mass,
        }
        rows[arm] = row
        print(f"  standard {row['test_acc_standard_batches']:.4f}  unpadded "
              f"{row['test_acc_unpadded']:.4f}  padded {row['test_acc_padded_to_max_len']:.4f}  "
              f"flips {100 * row['prediction_flip_rate']:.2f}%  "
              f"max|dlogit| {row['max_abs_logit_diff']:.2e}  "
              f"pad attention {pad_mass:.4f}", flush=True)

    path = save_results(
        {"rows": rows, "seed": args.seed, "epochs": args.epochs,
         "test_size": len(sequences), "fraction_shorter_than_max_len": frac_short,
         "max_len": base.max_len},
        str(ROOT / "results"), "padding_invariance",
    )
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
