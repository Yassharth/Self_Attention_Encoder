#!/usr/bin/env python3
"""The Phase 4 gate, as one command.

    python scripts/verify.py

Runs the equivalence check against ``nn.MultiheadAttention``, the property
suite, and the synthetic reverse task. Nothing downstream -- no ablation, no
benchmark -- should be run until this prints PASS, because an experiment on an
unverified model measures bugs rather than effects.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from attn.modules import MultiHeadAttention, copy_weights_to_torch_mha  # noqa: E402
from attn.train import train_synthetic  # noqa: E402
from attn.utils import count_parameters, run_metadata, seed_everything  # noqa: E402


def banner(text: str) -> None:
    print(f"\n{'=' * 68}\n{text}\n{'=' * 68}", flush=True)


def check_equivalence(embed_dim: int = 64, num_heads: int = 4) -> bool:
    """Load identical weights into both modules; assert they agree to 1e-6."""
    banner("1. Numerical equivalence with nn.MultiheadAttention")

    seed_everything(0)
    mine = MultiHeadAttention(embed_dim, num_heads, dropout=0.0).eval()
    theirs = nn.MultiheadAttention(
        embed_dim, num_heads, dropout=0.0, batch_first=True
    ).eval()
    copy_weights_to_torch_mha(mine, theirs)

    N, L = 4, 24
    x = torch.randn(N, L, embed_dim)
    mask = torch.zeros(N, L, dtype=torch.bool)
    for i, keep in enumerate([24, 18, 11, 5]):
        mask[i, keep:] = True

    ok = True
    with torch.no_grad():
        out_m, attn_m = mine(x, key_padding_mask=mask, need_weights=True)
        out_t, attn_t = theirs(
            x, x, x, key_padding_mask=mask, need_weights=True,
            average_attn_weights=False,
        )

    out_diff = (out_m - out_t).abs().max().item()
    attn_diff = (attn_m - attn_t).abs().max().item()
    print(f"  max |output  difference| = {out_diff:.3e}   (tolerance 1e-6)")
    print(f"  max |weights difference| = {attn_diff:.3e}   (tolerance 1e-6)")
    ok &= out_diff < 1e-6 and attn_diff < 1e-6

    p_mine, p_theirs = count_parameters(mine), count_parameters(theirs)
    expected = 4 * embed_dim**2 + 4 * embed_dim
    print(f"  parameters: ours {p_mine:,}  theirs {p_theirs:,}  "
          f"expected 4E^2+4E = {expected:,}")
    ok &= p_mine == p_theirs == expected

    print(f"\n  -> {'PASS' if ok else 'FAIL'}")
    return ok


def check_test_suite() -> bool:
    banner("2. Property and correctness suite")
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--no-header", str(ROOT / "tests")],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    print(proc.stdout[-3000:])
    if proc.returncode != 0:
        print(proc.stderr[-2000:])
    print(f"  -> {'PASS' if proc.returncode == 0 else 'FAIL'}")
    return proc.returncode == 0


def check_synthetic(epochs: int = 30, threshold: float = 0.99) -> bool:
    """Reverse with PE should reach ~100%; without PE it must fail.

    Both halves matter. The first shows the implementation works; the second
    shows positional encoding is doing the job the theory says it does.
    """
    banner("3. Synthetic reverse task (the correctness oracle)")

    print("  with sinusoidal positional encoding:")
    with_pe = train_synthetic(
        task="reverse", pos_encoding="sinusoidal", epochs=epochs, verbose=True
    )
    acc_with = with_pe["final_token_acc"]

    print("\n  with NO positional encoding (must fail -- the model is a bag of words):")
    without_pe = train_synthetic(
        task="reverse", pos_encoding="none", epochs=epochs, verbose=True
    )
    acc_without = without_pe["final_token_acc"]

    ok = acc_with >= threshold and acc_without < 0.5
    print(f"\n  reverse WITH    PE: {acc_with:.4f}  (need >= {threshold})")
    print(f"  reverse WITHOUT PE: {acc_without:.4f}  (need < 0.5)")
    print(f"  -> {'PASS' if ok else 'FAIL'}")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-synthetic", action="store_true",
                        help="skip the slowest check (~1 minute on CPU)")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--threshold", type=float, default=0.99,
                        help="token accuracy the reverse task must reach")
    args = parser.parse_args()

    print("Environment:")
    for k, v in run_metadata().items():
        print(f"  {k}: {v}")

    results = {
        "equivalence": check_equivalence(),
        "test_suite": check_test_suite(),
    }
    if not args.skip_synthetic:
        results["synthetic"] = check_synthetic(
            epochs=args.epochs, threshold=args.threshold
        )

    banner("GATE")
    for name, passed in results.items():
        print(f"  {name:14s} {'PASS' if passed else 'FAIL'}")

    if all(results.values()):
        print("\n  Gate PASSED. Ablations and benchmarks may now be run.")
        return 0
    print("\n  Gate FAILED. Do not run experiments until this is green:\n"
          "  numbers from an unverified model measure bugs, not effects.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
