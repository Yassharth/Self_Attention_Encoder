#!/usr/bin/env python3
"""Task 5: benchmark the custom encoder against PyTorch's native primitives.

    python scripts/benchmark.py --seq-lens 128 256 512 1024

Run every arm in ONE session on ONE device. Mixing results from a T4 and a
P100 makes the table meaningless.

What to expect
--------------
  * Parameter counts identical across arms (asserted -- otherwise the
    comparison is between two different models).
  * Accuracy statistically indistinguishable: all three arms compute the same
    mathematical function.
  * ``custom`` close to ``torch_weights``: with need_weights=True, PyTorch runs
    the same materialise-the-matrix algorithm we do. A small edge remains from
    the fused QKV GEMM and lower dispatch overhead.
  * ``torch_fast`` faster and much lighter, with the gap WIDENING with sequence
    length, because fused kernels never write the (N, H, L, L) probability
    matrix to HBM.
  * ``custom`` may OOM at long sequence lengths where ``torch_fast`` does not.
    That is a result, not a failure.

A small gap at L=256 on a T4 is a correct observation, not a broken benchmark:
at short lengths GEMMs and Python overhead dominate, and FlashAttention is
gated to newer architectures than the T4 anyway.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from attn.bench import (  # noqa: E402
    detect_sdpa_backend,
    format_benchmark_table,
    run_benchmark_suite,
)
from attn.utils import get_device, load_config, run_metadata  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    p.add_argument("--seq-lens", nargs="+", type=int, default=[128, 256, 512, 1024])
    p.add_argument("--impls", nargs="+",
                   default=["custom", "torch_weights", "torch_fast"])
    p.add_argument("--dtypes", nargs="+", default=None)
    p.add_argument("--modes", nargs="+", default=["train", "eval"])
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    device = get_device(args.device)
    cfg = load_config(args.config)

    print("Environment")
    for k, v in run_metadata().items():
        print(f"  {k}: {v}")

    if device.type == "cuda":
        print("\nSDPA backend availability on this device")
        for k, v in detect_sdpa_backend(device=str(device)).items():
            print(f"  {k}: {v}")
        print("  (FlashAttention is gated to newer architectures than the T4/P100;\n"
              "   the memory-efficient kernel still demonstrates the scaling story.)")
    else:
        print("\nWARNING: running on CPU. Task 5 asks for peak GPU VRAM, which\n"
              "  only exists on a CUDA device. Timings here are indicative only --\n"
              "  run the real suite on Kaggle (P100 / 2xT4) or Colab.")

    print(f"\nBenchmarking {len(args.impls)} arms x {len(args.seq_lens)} lengths")
    payload = run_benchmark_suite(
        cfg=cfg, seq_lens=args.seq_lens, impls=args.impls, dtypes=args.dtypes,
        modes=args.modes, batch_size=args.batch_size, warmup=args.warmup,
        iters=args.iters, device=device, save_name="benchmark",
    )

    print("\n" + "=" * 68)
    print("TABLES FOR THE REPORT")
    print("=" * 68)
    dtypes = args.dtypes or (["fp32", "fp16"] if device.type == "cuda" else ["fp32"])
    for dtype in dtypes:
        for mode in args.modes:
            print("\n" + format_benchmark_table(payload, dtype=dtype, mode=mode))

    print(f"\nparameter counts match across arms: {payload['parameter_counts_match']}")
    if not payload["parameter_counts_match"]:
        print(f"  counts: {payload['parameter_counts']}")
        print("  Fix this before reporting anything -- the arms are not comparable.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
