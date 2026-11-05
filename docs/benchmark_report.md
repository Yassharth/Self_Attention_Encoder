# Task 5 — Benchmark Report

> **Status: skeleton.** Run `python scripts/benchmark.py` on a GPU, then fill in
> the bracketed slots from `results/benchmark.json`. Every number in this
> document should be traceable to that file, not retyped from a terminal.

---

## 1. What is being compared, and why three arms

| Arm | Configuration | What it isolates |
| --- | --- | --- |
| `custom` | our from-scratch `MultiHeadAttention` | baseline |
| `torch_weights` | `nn.MultiheadAttention`, `need_weights=True` | library quality **at equal algorithm** |
| `torch_fast` | `nn.MultiheadAttention`, `need_weights=False` | **kernel dispatch** to fused attention |

Benchmarking the native module only in its default configuration — which is
what most write-ups of this project do — conflates two separate effects and
produces the uninformative conclusion that "PyTorch is optimised".

Splitting them makes a falsifiable claim: with `need_weights=True`, PyTorch
must materialise the `(N, H, L, S)` probability matrix, which is the same thing
our implementation does, so arm 2 should sit close to arm 1. The large gap
should belong to arm 3 alone, and should **widen with sequence length**.

---

## 2. Methodology

### 2.1 Timing

CUDA is asynchronous, so `time.time()` around GPU work measures kernel *launch*,
not execution. Timings use `torch.cuda.Event(enable_timing=True)` with an
explicit `synchronize()`.

- **Warmup:** [10] iterations, discarded. Absorbs CUDA context creation, cuBLAS
  workspace allocation, caching-allocator growth and autotuning.
- **Measured:** [50] iterations.
- **Reported:** median and interquartile range. Benchmark distributions are
  right-skewed — a scheduler hiccup adds time, nothing gives it back — so the
  median is the honest centre and the IQR the honest spread. A mean over a
  handful of runs is neither.

A full training step is timed: forward, loss, backward, `optimizer.step()`,
`zero_grad(set_to_none=True)`.

### 2.2 Memory

```python
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
# ... run N steps ...
peak = torch.cuda.max_memory_allocated()
```

`max_memory_allocated()` is actual tensor bytes. `max_memory_reserved()` is the
allocator pool; the gap between them is fragmentation. **`nvidia-smi` is not
reported**, because it includes the CUDA context (hundreds of MB) and
reserved-but-free blocks, and so over-states usage by an amount that varies
between runs.

### 2.3 Confounders controlled

- [ ] Same seed and deterministic flags across arms
- [ ] **Parameter counts asserted equal** — `4E² + 4E` per attention block.
      Note `nn.TransformerEncoderLayer` defaults `dim_feedforward` to 2048
      regardless of `d_model`, a 16× expansion at `d_model=128`; our encoder
      uses `4·d_model` for every arm
- [ ] Same dtype and autocast setting
- [ ] Fixed batch size and sequence length, batches pre-moved to the device, so
      no host-to-device copy sits inside the timed region
- [ ] `train()` and `eval()` reported separately — the native inference fast
      path never applies during training, so mixing them would mislead
- [ ] No forward hooks attached (they disable the fast path)
- [ ] TF32, `cudnn.benchmark` and `torch.compile` state recorded

### 2.4 Which kernel actually ran

`attn/bench.py::detect_sdpa_backend` forces each backend in turn with
`torch.nn.attention.sdpa_kernel`. Forcing an ineligible backend raises, so the
exception *is* the evidence.

> **Device:** [GPU name], compute capability [smXX]
> **Backends available:** flash [yes/no], mem_efficient [yes/no], math [yes]
> **PyTorch:** [version], CUDA [version]

⚠ FlashAttention is gated to newer architectures than the T4 (sm75) or P100
(sm60). On free-tier hardware expect the memory-efficient kernel as the fused
path. That changes the expected *magnitude* of the gap, not its direction.

---

## 3. Results

### 3.1 Training step, fp32

> *Paste the table printed by `scripts/benchmark.py`.*

| Implementation | Seq len | Params | Median ms | IQR ms | Peak MiB |
| --- | --- | --- | --- | --- | --- |
| | | | | | |

### 3.2 Training step, fp16 autocast

| Implementation | Seq len | Params | Median ms | IQR ms | Peak MiB |
| --- | --- | --- | --- | --- | --- |
| | | | | | |

### 3.3 Inference

| Implementation | Seq len | Median ms | Peak MiB |
| --- | --- | --- | --- |
| | | | |

### 3.4 Accuracy

All three arms compute the same mathematical function, so accuracy should be
statistically indistinguishable. If it is not, something is wrong with the
comparison, not with attention.

| Implementation | Test accuracy (mean ± std, n seeds) |
| --- | --- |
| custom | |
| torch_weights | |
| torch_fast | |

### 3.5 Memory scaling

> *Insert `figures/scaling.png`.*

Fitted log-log slope of peak memory against sequence length:

| Implementation | Exponent | Interpretation |
| --- | --- | --- |
| custom | [~2.0] | quadratic — the `(N,H,L,L)` matrix is materialised and saved for backward |
| torch_fast | [~1.0] | linear — fused kernels never write it to HBM |

The arithmetic behind this: one fp32 probability tensor at batch 32, 8 heads,
L=256 is `32 × 8 × 256² × 4 B` = **64 MiB per layer**, and autograd saves two to
three times that. At L=1024 it is **1 GiB per layer per saved tensor**.

---

## 4. Explanation of the differences

Write this by **mechanism**, each with its evidence, rather than as a narrative
about one library being better.

### 4.1 Fused QKV projection
Q, K and V come from the same input, so PyTorch computes them as one
`(N·L, E) × (E, 3E)` GEMM. Same FLOPs, better arithmetic intensity, one kernel
launch, one read of `X`.
*Evidence:* profiler kernel counts, `custom` vs `torch_weights`.

### 4.2 Fused attention kernels
With `need_weights=False`, SDPA dispatches to a kernel that tiles Q/K/V in SRAM
with an online softmax and recomputes in backward. Same FLOPs, far fewer HBM
round-trips, and memory linear rather than quadratic in sequence length.
*Evidence:* the `torch_weights` → `torch_fast` gap, and the slope table above.

### 4.3 Python and dispatch overhead
Visible at short sequence lengths, where GEMMs are small and per-op overhead is
a larger share of the step.
*Evidence:* the gap at L=128 relative to L=1024.

### 4.4 Hardware gating
`detect_sdpa_backend` reports which kernels this device admits at all.
*Evidence:* section 2.4.

---

## 5. Threats to validity

- [ ] Single GPU type; results may not transfer to other architectures —
      especially where FlashAttention is eligible and was not here
- [ ] Shared cloud GPU: other tenants can perturb timings. Mitigated by
      interleaving arms and by reporting the median and IQR
- [ ] One model size (`d_model=128`, 2 layers); the gap may scale differently
      at larger widths
- [ ] [Any arm that OOM'd and so has no timing]

---

## 6. When the custom implementation is still preferable

Worth stating, because the honest conclusion is not "always use the library":

- It is the only one of the three that returns **per-head attention weights**,
  which the visualisation deliverables need. `nn.TransformerEncoder` never
  returns them at all.
- It can be modified freely — a custom mask, a different scaling, a new
  positional scheme. This is precisely the motivation behind FlexAttention.
- It is readable. The performance gap is a deliberate trade for that.

---

## 7. Conclusion

> *Three or four sentences. State what was measured, what explained it, and what
> you would do differently. If the measured gap was small at the lengths you
> could run, say so — a small gap at L=256 on a T4 is a correct observation, not
> a failed experiment.*
