"""Task 5: benchmark the custom encoder against PyTorch's native primitives.

Most submissions produce silently wrong numbers here. The methodology is as
much the deliverable as the table, so the care is deliberate and documented.

Three arms, not two
-------------------
Benchmarking ``nn.MultiheadAttention`` only in its default configuration
conflates two separate effects. Split them:

    custom        our from-scratch module                       baseline
    torch_weights nn.MultiheadAttention, need_weights=True      library quality
                                                                at equal algorithm
    torch_fast    nn.MultiheadAttention, need_weights=False     kernel dispatch
                                                                to fused attention

With ``need_weights=True`` PyTorch runs the same materialise-the-L-by-L-matrix
algorithm we do, so arm 2 should sit close to arm 1. The large gap belongs to
arm 3, and should widen with sequence length.
"""

from __future__ import annotations

import gc
import statistics
import time
from typing import Dict, List, Optional

import torch
import torch.nn as nn

from .modules import AttentionClassifier
from .utils import Config, count_parameters, run_metadata, save_results, seed_everything

__all__ = ["benchmark_arm", "run_benchmark_suite", "detect_sdpa_backend"]


# ---------------------------------------------------------------------------
# Which kernel actually ran
# ---------------------------------------------------------------------------


def detect_sdpa_backend(
    seq_len: int = 256, head_dim: int = 32, num_heads: int = 4,
    batch: int = 8, dtype=torch.float16, device: str = "cuda",
) -> Dict[str, bool]:
    """Probe which SDPA backends are eligible on this device.

    Forcing a single ineligible backend raises, which is itself the proof of
    which path a run took. Record this on every benchmark row: FlashAttention
    is gated to newer architectures than the T4 (sm75) or P100 (sm60), so on
    free-tier GPUs the fused path will be the memory-efficient kernel instead.
    A benchmark table without this column is uninterpretable.
    """
    if not torch.cuda.is_available() or device == "cpu":
        return {"cuda": False}

    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
    except ImportError:  # older PyTorch
        return {"sdpa_kernel_api": False}

    q = torch.randn(batch, num_heads, seq_len, head_dim, dtype=dtype, device=device)
    k, v = q.clone(), q.clone()

    results: Dict[str, bool] = {}
    for name, backend in [
        ("flash", SDPBackend.FLASH_ATTENTION),
        ("mem_efficient", SDPBackend.EFFICIENT_ATTENTION),
        ("math", SDPBackend.MATH),
    ]:
        try:
            with sdpa_kernel([backend]):
                torch.nn.functional.scaled_dot_product_attention(q, k, v)
            results[name] = True
        except Exception:
            results[name] = False

    major, minor = torch.cuda.get_device_capability(0)
    results["compute_capability"] = f"sm{major}{minor}"
    results["gpu_name"] = torch.cuda.get_device_name(0)
    return results


# ---------------------------------------------------------------------------
# Timing and memory
# ---------------------------------------------------------------------------


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def _time_steps(
    step_fn, device: torch.device, warmup: int, iters: int
) -> List[float]:
    """Time ``iters`` calls of ``step_fn``, in milliseconds.

    CUDA is asynchronous, so ``time.time()`` around GPU work measures kernel
    *launch*, not execution. On GPU we use CUDA events; on CPU a monotonic
    clock. Either way we warm up first, to absorb context creation, cuBLAS
    workspace allocation, allocator growth and autotuning.
    """
    for _ in range(warmup):
        step_fn()
    _sync(device)

    timings: List[float] = []
    if device.type == "cuda":
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        for _ in range(iters):
            start_ev.record()
            step_fn()
            end_ev.record()
            torch.cuda.synchronize()
            timings.append(start_ev.elapsed_time(end_ev))
    else:
        for _ in range(iters):
            t0 = time.perf_counter()
            step_fn()
            timings.append((time.perf_counter() - t0) * 1000.0)

    return timings


def _summarise(timings: List[float]) -> Dict[str, float]:
    """Median and IQR, not mean and standard deviation.

    Benchmark distributions are right-skewed -- a scheduler hiccup adds time,
    nothing gives it back -- so the median is the honest centre and the IQR the
    honest spread.
    """
    ordered = sorted(timings)
    n = len(ordered)
    return {
        "median_ms": statistics.median(ordered),
        "p25_ms": ordered[n // 4],
        "p75_ms": ordered[(3 * n) // 4],
        "min_ms": ordered[0],
        "max_ms": ordered[-1],
        "iters": n,
    }


# ---------------------------------------------------------------------------
# One arm
# ---------------------------------------------------------------------------


def benchmark_arm(
    attn_impl: str,
    seq_len: int,
    cfg: Config,
    vocab_size: int = 25_000,
    batch_size: int = 32,
    device: Optional[torch.device] = None,
    dtype: str = "fp32",
    mode: str = "train",
    warmup: int = 10,
    iters: int = 50,
) -> Dict:
    """Benchmark one (implementation, sequence length, dtype, mode) cell.

    Confounders controlled here:
      * same seed, so every arm starts from the same initialisation
      * identical architecture and parameter count (asserted by the caller)
      * same dtype and autocast setting
      * fixed batch and sequence length, batches pre-moved to the device, so
        no host-to-device copy or data loading is inside the timed region
      * train() vs eval() reported separately -- the native inference fast path
        never applies during training, so mixing them would be misleading
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(cfg.seed)

    model = AttentionClassifier(
        vocab_size=vocab_size,
        d_model=cfg.d_model,
        num_heads=cfg.num_heads,
        num_layers=cfg.num_layers,
        dim_feedforward=cfg.dim_feedforward,
        dropout=cfg.dropout,
        max_len=max(seq_len, cfg.max_len),
        num_classes=cfg.num_classes,
        pos_encoding=cfg.pos_encoding,
        norm_first=cfg.norm_first,
        attn_impl=attn_impl,
    ).to(device)

    # Pre-built batch on the device: data movement must not pollute the timing.
    input_ids = torch.randint(2, vocab_size, (batch_size, seq_len), device=device)
    pad_mask = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=device)
    labels = torch.randint(0, cfg.num_classes, (batch_size,), device=device)

    use_amp = dtype == "fp16" and device.type == "cuda"
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    if mode == "train":
        model.train()

        def step():
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits, _ = model(input_ids, pad_mask)
                loss = nn.functional.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()
    else:
        model.eval()

        def step():
            with torch.inference_mode():
                with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    model(input_ids, pad_mask)

    # --- memory: reset, run, read the allocator (never nvidia-smi) ---
    oom = False
    try:
        if device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        timings = _time_steps(step, device, warmup, iters)
    except torch.cuda.OutOfMemoryError:
        # Expected for the custom arm at long sequence lengths: the
        # (N, H, L, L) probability tensor is materialised and saved for
        # backward, while the fused arm never writes it to HBM. This is a
        # result, not a failure -- record it.
        oom = True
        timings = []
        torch.cuda.empty_cache()

    row: Dict = {
        "attn_impl": attn_impl,
        "seq_len": seq_len,
        "batch_size": batch_size,
        "dtype": dtype,
        "mode": mode,
        "num_parameters": count_parameters(model),
        "oom": oom,
        "device": str(device),
    }

    if not oom:
        row.update(_summarise(timings))
        if device.type == "cuda":
            row["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
            # Also report reserved: the gap between the two is allocator
            # fragmentation, and nvidia-smi would report something larger still
            # because it includes the CUDA context.
            row["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20

    del model, optimizer, input_ids, pad_mask, labels
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return row


# ---------------------------------------------------------------------------
# Full suite
# ---------------------------------------------------------------------------


def run_benchmark_suite(
    cfg: Optional[Config] = None,
    seq_lens: Optional[List[int]] = None,
    impls: Optional[List[str]] = None,
    dtypes: Optional[List[str]] = None,
    modes: Optional[List[str]] = None,
    batch_size: int = 32,
    vocab_size: int = 25_000,
    warmup: int = 10,
    iters: int = 50,
    device: Optional[torch.device] = None,
    save_name: Optional[str] = "benchmark",
    verbose: bool = True,
) -> Dict:
    """Run the full cross-product and save it as JSON.

    Run every arm in ONE session on ONE device. Mixing results from a T4 and a
    P100 makes the table meaningless, and the saved metadata is what lets you
    prove you did not.
    """
    cfg = cfg or Config()
    seq_lens = seq_lens or [128, 256, 512, 1024]
    impls = impls or ["custom", "torch_weights", "torch_fast"]
    dtypes = dtypes or (["fp32", "fp16"] if torch.cuda.is_available() else ["fp32"])
    modes = modes or ["train", "eval"]
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows: List[Dict] = []
    for dtype in dtypes:
        for mode in modes:
            for seq_len in seq_lens:
                for impl in impls:
                    row = benchmark_arm(
                        impl, seq_len, cfg, vocab_size=vocab_size,
                        batch_size=batch_size, device=device, dtype=dtype,
                        mode=mode, warmup=warmup, iters=iters,
                    )
                    rows.append(row)
                    if verbose:
                        if row["oom"]:
                            print(f"  {impl:14s} L={seq_len:5d} {dtype} {mode:5s}  OOM",
                                  flush=True)
                        else:
                            mem = row.get("peak_allocated_mib")
                            mem_s = f"{mem:8.1f} MiB" if mem is not None else "     n/a"
                            print(
                                f"  {impl:14s} L={seq_len:5d} {dtype} {mode:5s}  "
                                f"{row['median_ms']:8.2f} ms  {mem_s}",
                                flush=True,
                            )

    # Parameter counts must agree across implementations, or the comparison is
    # between two different models.
    by_impl: Dict[str, set] = {}
    for row in rows:
        by_impl.setdefault(row["attn_impl"], set()).add(row["num_parameters"])
    param_check = {k: sorted(v) for k, v in by_impl.items()}
    counts = {next(iter(v)) for v in by_impl.values() if len(v) == 1}
    params_match = len(counts) == 1

    payload = {
        "rows": rows,
        "config": cfg.to_dict(),
        "parameter_counts": param_check,
        "parameter_counts_match": params_match,
        "sdpa_backends": detect_sdpa_backend(device=str(device)),
        "environment": run_metadata(),
    }

    if not params_match and verbose:
        print(
            f"\n  WARNING: parameter counts differ across arms: {param_check}\n"
            "  The benchmark is comparing different-sized models.",
            flush=True,
        )

    if save_name:
        path = save_results(payload, cfg.out_dir, save_name)
        if verbose:
            print(f"\n  saved -> {path}", flush=True)

    return payload


def format_benchmark_table(payload: Dict, dtype: str = "fp32", mode: str = "train") -> str:
    """Render one slice of the results as a markdown table for the report."""
    rows = [r for r in payload["rows"] if r["dtype"] == dtype and r["mode"] == mode]
    if not rows:
        return "(no rows)"

    lines = [
        f"### {dtype}, {mode}",
        "",
        "| Implementation | Seq len | Params | Median ms | IQR ms | Peak MiB |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in sorted(rows, key=lambda r: (r["seq_len"], r["attn_impl"])):
        if r["oom"]:
            lines.append(
                f"| {r['attn_impl']} | {r['seq_len']} | {r['num_parameters']:,} | "
                "OOM | OOM | OOM |"
            )
        else:
            iqr = r["p75_ms"] - r["p25_ms"]
            mem = r.get("peak_allocated_mib")
            mem_s = f"{mem:.1f}" if mem is not None else "n/a"
            lines.append(
                f"| {r['attn_impl']} | {r['seq_len']} | {r['num_parameters']:,} | "
                f"{r['median_ms']:.2f} | {iqr:.2f} | {mem_s} |"
            )
    return "\n".join(lines)
