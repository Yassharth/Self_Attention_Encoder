#!/usr/bin/env python3
"""Which CUDA kernels does each benchmark arm actually launch?

    python scripts/probe_kernels.py

``detect_sdpa_backend`` says which SDPA backends this GPU *admits* for a bare
fp16 call. That is not the same as which one a benchmark row *used*: the
encoder always passes a key-padding mask, FlashAttention accepts no explicit
mask, and FlashAttention has no fp32 kernel. So this profiles one real
training step per (arm, dtype) -- same model, batch and mask as
``attn/bench.py`` -- and records the kernel names, which settles it.

The same trace gives the evidence for the fused QKV projection: the number of
GEMM launches per step, custom against torch_weights.

Writes ``results/kernels.json``.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402

from attn.modules import AttentionClassifier  # noqa: E402
from attn.utils import load_config, run_metadata, seed_everything  # noqa: E402

# Fused SDPA kernels only. (A bare "attention" would also match kernels that
# merely live in attention.cu, such as transform_bias_rescale_qkv.)
ATTENTION = re.compile(r"flash|fmha|efficient_attention|mem_eff", re.I)
# The native inference fast path (torch._native_multi_head_attention) starts
# with this kernel: it adds the in-projection bias and pre-scales q.
NATIVE_FAST_PATH = re.compile(r"transform_bias_rescale_qkv", re.I)
GEMM = re.compile(r"gemm|xmma|cublas|cutlass(?!.*fmha)", re.I)
SOFTMAX = re.compile(r"softmax", re.I)


def classify_attention(names):
    joined = " ".join(names).lower()
    if "flash" in joined:
        return "flash"
    if any(k in joined for k in ("fmha", "efficient_attention", "mem_eff")):
        return "mem_efficient"
    return "none (explicit matmul + softmax)"


def _device_us(evt) -> float:
    for attr in ("device_time_total", "cuda_time_total"):
        value = getattr(evt, attr, None)
        if value:
            return float(value)
    return 0.0


def category(name: str) -> str:
    if ATTENTION.search(name):
        return "fused_attention"
    if GEMM.search(name):
        return "gemm"
    if SOFTMAX.search(name):
        return "softmax"
    return "elementwise_and_other"


def probe(impl: str, dtype: str, seq_len: int, mode: str, cfg, device) -> dict:
    seed_everything(cfg.seed)
    model = AttentionClassifier(
        vocab_size=25_000, d_model=cfg.d_model, num_heads=cfg.num_heads,
        num_layers=cfg.num_layers, dim_feedforward=cfg.dim_feedforward,
        dropout=cfg.dropout, max_len=max(seq_len, cfg.max_len),
        pos_encoding=cfg.pos_encoding, norm_first=cfg.norm_first, attn_impl=impl,
    ).to(device)
    ids = torch.randint(2, 25_000, (32, seq_len), device=device)
    mask = torch.zeros(32, seq_len, dtype=torch.bool, device=device)
    labels = torch.randint(0, 2, (32,), device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    use_amp = dtype == "fp16"

    # Exactly the two step functions attn/bench.py times.
    if mode == "train":
        model.train()

        def step():
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits, _ = model(ids, mask)
                loss = nn.functional.cross_entropy(logits, labels)
            loss.backward()
            opt.step()
    else:
        model.eval()

        def step():
            with torch.inference_mode():
                with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    model(ids, mask)

    for _ in range(3):
        step()
    torch.cuda.synchronize()

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        step()
        torch.cuda.synchronize()

    kernels, times = {}, {}
    for evt in prof.key_averages():
        if evt.device_type is not None and "CUDA" in str(evt.device_type):
            kernels[evt.key] = kernels.get(evt.key, 0) + evt.count
            times[evt.key] = times.get(evt.key, 0.0) + _device_us(evt)

    by_cat: dict = {}
    for k, us in times.items():
        by_cat[category(k)] = by_cat.get(category(k), 0.0) + us / 1000.0

    attn = sorted(k for k in kernels if ATTENTION.search(k))
    return {
        "attn_impl": impl,
        "dtype": dtype,
        "mode": mode,
        "seq_len": seq_len,
        "attention_backend": classify_attention(attn),
        "attention_kernels": attn,
        "native_inference_fast_path": any(NATIVE_FAST_PATH.search(k) for k in kernels),
        "kernel_launches": sum(kernels.values()),
        "gemm_launches": sum(c for k, c in kernels.items() if category(k) == "gemm"),
        "softmax_launches": sum(c for k, c in kernels.items() if category(k) == "softmax"),
        "device_ms_by_category": {k: round(v, 3) for k, v in sorted(by_cat.items())},
        "device_ms_total": round(sum(by_cat.values()), 3),
        "top_kernels_ms": [
            [k[:120], round(us / 1000.0, 3), kernels[k]]
            for k, us in sorted(times.items(), key=lambda kv: -kv[1])[:8]
        ],
    }


def main() -> int:
    if not torch.cuda.is_available():
        print("needs a CUDA device")
        return 1
    device = torch.device("cuda")
    cfg = load_config(str(ROOT / "configs" / "base.yaml"))

    rows = []
    for seq_len in (256, 1024):
        for mode in ("train", "eval"):
            for dtype in ("fp32", "fp16"):
                for impl in ("custom", "torch_weights", "torch_fast"):
                    row = probe(impl, dtype, seq_len, mode, cfg, device)
                    rows.append(row)
                    cats = "  ".join(f"{k}={v:.2f}" for k, v in row["device_ms_by_category"].items())
                    fast = " [native fast path]" if row["native_inference_fast_path"] else ""
                    print(f"L={seq_len:<5d} {mode:5s} {dtype} {impl:14s} "
                          f"backend={row['attention_backend'] + fast:50s} "
                          f"launches={row['kernel_launches']:4d} gemm={row['gemm_launches']:3d}  "
                          f"device ms: {cats}")
                    for k in row["attention_kernels"]:
                        print(f"      {k[:110]}")

    out = ROOT / "results" / "kernels.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"rows": rows, "metadata": run_metadata(),
                   "note": ("one step per row (the same train / eval step attn/bench.py "
                            "times), batch 32, key-padding mask present; device time "
                            "summed per kernel category from torch.profiler")},
                  fh, indent=2)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
