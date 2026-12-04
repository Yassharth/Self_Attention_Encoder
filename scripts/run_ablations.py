#!/usr/bin/env python3
"""Task 4: the ablation grid, with seeds and error bars.

    python scripts/run_ablations.py --arms heads --seeds 5

The noise floor, computed first
-------------------------------
At roughly 85% accuracy on 25,000 test examples, the binomial standard error is
about 0.23 percentage points, so a 95% interval spans about +/-0.44 points. Any
single-seed difference smaller than that is noise, which is why every arm runs
over multiple seeds and reports mean +/- std.

This also means a *null* result is a legitimate finding here, and reporting one
honestly ("delta = +0.12 +/- 0.31 points over 5 seeds, the interval includes
zero") is better science than promoting noise to a conclusion.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from attn.data import make_imdb_loaders  # noqa: E402
from attn.train import train_classifier  # noqa: E402
from attn.utils import get_device, load_config, save_results  # noqa: E402

ARMS: Dict[str, List[str]] = {
    "heads": ["heads_2.yaml", "heads_4.yaml", "heads_8.yaml"],
    "pe": ["pe_sinusoidal.yaml", "pe_learned.yaml", "pe_none.yaml"],
    "padding": ["pad_both.yaml", "pad_nomask.yaml", "pad_nopool.yaml", "pad_neither.yaml"],
    "norm": ["base.yaml", "postln.yaml"],
    # Task 5's "final test performance": the same model trained with each
    # attention implementation. Not an ablation in the Task 4 sense, but the
    # same seeds-and-error-bars discipline applies.
    "impl": ["impl_custom.yaml", "impl_torch_weights.yaml", "impl_torch_fast.yaml"],
}


def noise_floor(accuracy: float, n: int) -> float:
    """Half-width of the 95% binomial interval at this accuracy and sample size."""
    se = math.sqrt(accuracy * (1 - accuracy) / n)
    return 1.96 * se


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arms", nargs="+", default=["padding"], choices=list(ARMS) + ["all"])
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--csv", default=None,
                   help="load IMDb from a local CSV instead of Hugging Face")
    p.add_argument("--resume", action="store_true",
                   help="skip (arm, seed) runs whose results JSON already exists")
    args = p.parse_args()

    arm_names = list(ARMS) if "all" in args.arms else args.arms
    device = get_device(args.device)

    # Data is built once and shared across arms, so every arm sees exactly the
    # same examples in the same order -- one less thing that could differ.
    base = load_config(str(ROOT / "configs" / "base.yaml"))
    print("building data pipeline (shared across all arms)...")
    if args.csv:
        from attn.imdb_csv import make_imdb_csv_loaders

        train_loader, val_loader, test_loader, vocab, stats = make_imdb_csv_loaders(
            args.csv, vocab_size=base.vocab_size, min_freq=base.min_freq,
            max_len=base.max_len, batch_size=base.batch_size,
            truncation=base.truncation, seed=0, num_workers=base.num_workers,
        )
        print(f"  {stats['note']}")
    else:
        train_loader, val_loader, test_loader, vocab, stats = make_imdb_loaders(
            vocab_size=base.vocab_size, min_freq=base.min_freq, max_len=base.max_len,
            batch_size=base.batch_size, truncation=base.truncation, seed=0,
            num_workers=base.num_workers, cache_dir=args.cache_dir,
        )
    n_test = stats["test_size"]
    print(f"  vocab {len(vocab):,}, test set {n_test:,}\n")

    all_results: Dict[str, Dict[str, List[float]]] = {}

    for arm in arm_names:
        print(f"{'=' * 68}\nARM: {arm}\n{'=' * 68}")
        arm_results: Dict[str, List[float]] = {}

        for config_name in ARMS[arm]:
            cfg_path = ROOT / "configs" / config_name
            label = cfg_path.stem
            accuracies: List[float] = []

            for seed in range(args.seeds):
                save_name = f"ablation_{label}_seed{seed}"
                done = ROOT / "results" / f"{save_name}.json"

                # Resume: an overnight queue that dies at run 37 of 50 should
                # not restart from zero.
                if args.resume and done.exists():
                    try:
                        with open(done) as fh:
                            acc = json.load(fh)["test_acc"]
                        accuracies.append(acc)
                        print(f"  {label}  seed {seed}  test_acc {acc:.4f}  (cached)")
                        continue
                    except (KeyError, json.JSONDecodeError):
                        print(f"  {label}  seed {seed}  cached file unreadable, rerunning")

                cfg = load_config(str(cfg_path), seed=seed, epochs=args.epochs)
                print(f"\n  {label}  seed {seed}", flush=True)
                result = train_classifier(
                    cfg, train_loader, val_loader, test_loader,
                    vocab_size=len(vocab), device=device, verbose=False,
                    save_name=save_name,
                )
                acc = result["test_acc"]
                accuracies.append(acc)
                print(f"    test_acc {acc:.4f}  params {result['num_parameters']:,}",
                      flush=True)

            arm_results[label] = accuracies
            mean = float(np.mean(accuracies))
            if len(accuracies) > 1:
                std = float(np.std(accuracies, ddof=1))
                print(f"  {label}: {mean:.4f} +/- {std:.4f}  (n={len(accuracies)})")
            else:
                # A single seed has no sample standard deviation. Say so rather
                # than printing nan -- and treat the number as provisional.
                print(f"  {label}: {mean:.4f}  (n=1, no spread -- rerun with "
                      f"--seeds 5 before reporting)")

        all_results[arm] = arm_results
        _report_arm(arm, arm_results, n_test)

    save_results(
        {"results": all_results, "seeds": args.seeds, "test_size": n_test},
        str(ROOT / "results"), "ablations",
    )
    _plot(all_results, n_test)
    return 0


def _report_arm(arm: str, results: Dict[str, List[float]], n_test: int) -> None:
    """Print the arm as a table, with every difference judged against the noise."""
    print(f"\n  --- {arm} summary ---")
    print(f"  {'arm':20s} {'mean':>8s} {'std':>8s} {'n':>4s}")
    for label, accs in results.items():
        mean = float(np.mean(accs))
        std = float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0
        print(f"  {label:20s} {mean:8.4f} {std:8.4f} {len(accs):4d}")

    best_label = max(results, key=lambda k: float(np.mean(results[k])))
    best_mean = float(np.mean(results[best_label]))
    floor = noise_floor(best_mean, n_test)
    print(f"\n  95% binomial interval at {best_mean:.3f} on n={n_test:,}: "
          f"+/-{floor:.4f} ({floor * 100:.2f} points)")

    for label, accs in results.items():
        if label == best_label:
            continue
        delta = best_mean - float(np.mean(accs))
        verdict = "INSIDE the noise floor" if delta < floor else "outside the noise floor"
        print(f"  {best_label} - {label} = {delta:+.4f}  ->  {verdict}")


def _plot(all_results: Dict[str, Dict[str, List[float]]], n_test: int) -> None:
    try:
        from attn.viz import plot_ablation_bars
    except ImportError:
        return
    for arm, results in all_results.items():
        best = max(float(np.mean(v)) for v in results.values())
        plot_ablation_bars(
            results,
            ROOT / "figures" / f"ablation_{arm}.png",
            title=f"Ablation: {arm}",
            noise_floor=noise_floor(best, n_test),
        )
    print(f"\n  figures -> {ROOT / 'figures'}")


if __name__ == "__main__":
    raise SystemExit(main())
