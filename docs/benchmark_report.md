# Task 5 — Benchmark Report

> **Status: complete.** Measured on an NVIDIA GeForce RTX 4070 (sm89, 12 GB),
> PyTorch 2.15.0+cu132, CUDA 13.2, at git `2108b09`. Every number below comes
> from `results/benchmark.json`, `results/kernels.json` or the
> `results/ablation_impl_*.json` runs, via `scripts/summarize_results.py`
> (`results/summary.md`). None is retyped from a terminal.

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

**How the prediction fared.** The memory half held exactly; the time half did
not. `torch_weights` uses the same memory as `custom` at every length, as
predicted — but in training at L ≥ 512 it is **1.4–1.55× faster**, a gap the
"equal algorithm" framing did not anticipate. §4.1 traces it to three elementwise
passes over the `L × L` tensor that our implementation makes and PyTorch's
avoids. The fused arm's advantage does widen with length, as predicted.

---

## 2. Methodology

### 2.1 Timing

CUDA is asynchronous, so `time.time()` around GPU work measures kernel *launch*,
not execution. Timings use `torch.cuda.Event(enable_timing=True)` with an
explicit `synchronize()`.

- **Warmup:** 10 iterations, discarded. Absorbs CUDA context creation, cuBLAS
  workspace allocation, caching-allocator growth and autotuning.
- **Measured:** 100 iterations per cell.
- **Reported:** median and interquartile range. Benchmark distributions are
  right-skewed — a scheduler hiccup adds time, nothing gives it back — so the
  median is the honest centre and the IQR the honest spread.

A full training step is timed: forward, loss, backward, `optimizer.step()`,
`zero_grad(set_to_none=True)`. Inference is timed separately under
`model.eval()` and `torch.inference_mode()`.

Grid: 3 arms × L ∈ {128, 256, 512, 1024} × {fp32, fp16 autocast} ×
{train, eval} = 48 cells, batch 32, `d_model` 128, 4 heads, 2 layers. All in
one session on one device.

### 2.2 Memory

```python
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
# ... run the warmup and measured steps ...
peak = torch.cuda.max_memory_allocated()
```

`max_memory_allocated()` is actual tensor bytes. `max_memory_reserved()` (the
allocator pool) is recorded in the JSON too. **`nvidia-smi` is not reported**:
it includes the CUDA context and reserved-but-free blocks.

### 2.3 Confounders controlled

- [x] Same seed and deterministic flags across arms (`seed_everything`)
- [x] **Parameter counts asserted equal** — 3,597,058 in every arm
      (`parameter_counts_match: true`). Our encoder uses `4·d_model` for the
      feed-forward in every arm, not `TransformerEncoderLayer`'s default 2048
- [x] Same dtype and autocast setting within each table
- [x] Fixed batch size and sequence length, batches pre-moved to the device
- [x] `train()` and `eval()` reported separately
- [x] No forward hooks attached
- [x] TF32 matmul **off**, `cudnn.benchmark` **off**, no `torch.compile` —
      recorded in `results/benchmark.json`

### 2.4 Which kernel actually ran

There are two questions here, and they have different answers.

**Which backends does this GPU admit?** `detect_sdpa_backend` forces each one on
a bare fp16 call: FlashAttention, memory-efficient and math are **all
available** on the RTX 4070.

> **Device:** NVIDIA GeForce RTX 4070, compute capability sm89
> **Backends available (fp16):** flash yes, mem_efficient yes, math yes.
> In fp32, flash is not available (it has no fp32 kernel).
> **PyTorch:** 2.15.0+cu132, CUDA 13.2

**Which kernel did each benchmark row use?** `scripts/probe_kernels.py` profiles
the exact step `attn/bench.py` times and records the CUDA kernels launched
(`results/kernels.json`):

| Arm | Training, fp32 | Training, fp16 | Inference, fp32 | Inference, fp16 |
| --- | --- | --- | --- | --- |
| `custom` | explicit matmul + softmax | explicit | explicit | explicit |
| `torch_weights` | explicit | explicit | **native fast path**, explicit softmax | explicit |
| `torch_fast` | **memory-efficient** (`fmha_cutlass`) | **memory-efficient** | **native fast path**, explicit softmax | **memory-efficient** |

Three consequences, each visible in the results:

1. **FlashAttention never ran.** The encoder always passes a key-padding mask,
   `nn.MultiheadAttention` turns it into an explicit attention mask, and Flash
   accepts none. Every fused row is the memory-efficient kernel — the same one
   a T4 would use.
2. **In fp32 inference the two library arms run the same kernels.** In
   `eval()` + `inference_mode()` without autocast, `nn.MultiheadAttention`
   takes its native inference fast path (`_native_multi_head_attention`,
   identified by its `transform_bias_rescale_qkv` kernel). With a mask present
   that path computes an explicit masked softmax, so `need_weights=False`
   buys nothing there — see §3.3.
3. **Autocast disables that fast path**, which is why fp16 inference
   dispatches to the memory-efficient SDPA kernel instead.

---

## 3. Results

Speed-up and memory ratios are relative to `custom` at the same length.

### 3.1 Training step, fp32

| Seq len | Implementation | Median ms | IQR ms | Speed-up | Peak MiB | Memory |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | custom | 5.35 | 1.60 | 1.00× | 168 | 1.00× |
| 128 | torch_weights | 5.55 | 2.14 | 0.96× | 172 | 1.02× |
| 128 | torch_fast | 5.22 | 2.07 | 1.03× | 136 | 0.81× |
| 256 | custom | 10.11 | 0.35 | 1.00× | 358 | 1.00× |
| 256 | torch_weights | 7.73 | 0.56 | 1.31× | 366 | 1.02× |
| 256 | torch_fast | 6.85 | 0.96 | 1.48× | 222 | 0.62× |
| 512 | custom | 31.42 | 0.44 | 1.00× | 1072 | 1.00× |
| 512 | torch_weights | 22.09 | 0.26 | 1.42× | 1057 | 0.99× |
| 512 | torch_fast | 17.33 | 0.37 | 1.81× | 403 | 0.38× |
| 1024 | custom | 109.66 | 0.24 | 1.00× | 3767 | 1.00× |
| 1024 | torch_weights | 70.63 | 0.28 | 1.55× | 3671 | 0.97× |
| 1024 | torch_fast | 51.91 | 0.25 | **2.11×** | 765 | **0.20×** |

### 3.2 Training step, fp16 autocast

| Seq len | Implementation | Median ms | IQR ms | Speed-up | Peak MiB | Memory |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | custom | 6.84 | 3.92 | 1.00× | 131 | 1.00× |
| 128 | torch_weights | 4.73 | 0.95 | 1.45× | 139 | 1.06× |
| 128 | torch_fast | 4.55 | 1.63 | 1.50× | 102 | 0.78× |
| 256 | custom | 6.60 | 1.26 | 1.00× | 294 | 1.00× |
| 256 | torch_weights | 6.28 | 2.10 | 1.05× | 320 | 1.09× |
| 256 | torch_fast | 5.50 | 2.12 | 1.20× | 157 | 0.53× |
| 512 | custom | 22.97 | 0.38 | 1.00× | 913 | 1.00× |
| 512 | torch_weights | 16.21 | 0.44 | 1.42× | 951 | 1.04× |
| 512 | torch_fast | 7.96 | 1.71 | 2.89× | 264 | 0.29× |
| 1024 | custom | 79.76 | 0.38 | 1.00× | 3256 | 1.00× |
| 1024 | torch_weights | 53.71 | 0.37 | 1.48× | 3268 | 1.00× |
| 1024 | torch_fast | 19.72 | 0.43 | **4.04×** | 485 | **0.15×** |

### 3.3 Inference (`eval()` + `inference_mode()`)

| Seq len | Implementation | fp32 median ms | fp32 peak MiB | fp16 median ms | fp16 peak MiB |
| --- | --- | --- | --- | --- | --- |
| 128 | custom | 2.37 | 54 | 1.59 | 43 |
| 128 | torch_weights | 1.79 | 56 | 2.82 | 52 |
| 128 | torch_fast | 1.77 | 42 | 1.39 | 32 |
| 256 | custom | 3.45 | 134 | 2.55 | 112 |
| 256 | torch_weights | 1.99 | 134 | 2.53 | 122 |
| 256 | torch_fast | 2.05 | 102 | 2.48 | 48 |
| 512 | custom | 10.84 | 446 | 8.15 | 370 |
| 512 | torch_weights | 5.01 | 446 | 4.59 | 383 |
| 512 | torch_fast | 5.00 | 318 | 2.39 | 82 |
| 1024 | custom | 38.71 | 1647 | 29.13 | 1367 |
| 1024 | torch_weights | 15.70 | 1647 | 14.73 | 1383 |
| 1024 | torch_fast | 15.70 | 1135 | **4.17** | **151** |

IQRs are in `results/summary.md`. At L ≥ 512 every IQR in the benchmark is
under 0.7 ms except one (1.71 ms, `torch_fast` fp16 training at L=512); at
L ≤ 256 they reach 1–4 ms, the same size as the gaps there.

In **fp32** inference `torch_weights` and `torch_fast` take the same time at
every length, within 0.06 ms (15.70 ms each at L=1024). That is §2.4's second consequence:
both run the native fast path. Their memory differs by exactly **512 MiB** at
L=1024 — one `32 × 4 × 1024 × 1024` fp32 tensor, the attention weights
`torch_weights` is asked to return.

In **fp16** inference the fused kernel is in play, and the gap at L=1024 is
the largest in the whole benchmark: **7.0× faster, 0.11× the memory**.

### 3.4 Accuracy

All three arms compute the same mathematical function, so accuracy should be
statistically indistinguishable. Each was trained on IMDb with the same
configuration (official split, 3 epochs, 5 seeds):

| Implementation | Test accuracy % (mean ± std, n=5) | Paired Δ vs custom (points) | 95% CI |
| --- | --- | --- | --- |
| custom | 87.76 ± 0.08 | — | — |
| torch_weights | 87.67 ± 0.09 | −0.09 | [−0.18, −0.00] |
| torch_fast | 87.68 ± 0.05 | −0.08 | [−0.17, +0.01] |

All three lie within 0.1 points, a quarter of the ±0.41-point binomial
uncertainty of a single accuracy on 25,000 reviews. One interval touches zero
from below. Two caveats keep that from being a finding. Nine paired
comparisons were made across Tasks 4 and 5, so one marginal interval is
expected by chance. And seeds pair less tightly across implementations than
within the other ablations. Floating-point order differs between the
implementations, and the fused kernel draws its own dropout masks, so runs
with identical seeds drift apart after the first steps. **Conclusion: no
accuracy difference between the implementations.**

### 3.5 Memory scaling

![Peak memory and time against sequence length](../figures/scaling.png)

Log–log slope of peak memory against L, training step. "All L" fits all four
points; "last two" is the slope from L=512 to 1024, where the attention term
dominates the fixed cost of parameters and optimiser state.

| Implementation | fp32, all L | fp32, last two | fp16, last two | Interpretation |
| --- | --- | --- | --- | --- |
| custom | 1.50 | **1.81** | 1.83 | quadratic term dominating — `(N,H,L,L)` materialised and saved for backward |
| torch_weights | 1.48 | 1.80 | 1.78 | same algorithm, same scaling |
| torch_fast | 0.83 | **0.92** | 0.88 | linear — the fused kernel never writes the matrix to HBM |

The arithmetic: one fp32 probability tensor at batch 32, **4 heads**, L=1024
is `32 × 4 × 1024² × 4 B` = **512 MiB per layer**. `custom` peaks 3,002 MiB
above `torch_fast` at L=1024 — about six such tensors, or three per layer held
for backward. Nothing ran out of memory: the 12 GB card held every cell.

---

## 4. Explanation of the differences

By mechanism, each with its evidence.

### 4.1 Elementwise passes over the `L × L` tensor — the `custom` → `torch_weights` gap

*Prediction:* the fused QKV projection would explain this gap.
*Measured:* it explains almost none of it. GEMM time is **equal** between the
two arms (24.4 ms vs 26.7 ms of device time per fp32 training step at L=1024,
`results/kernels.json`). The difference sits in elementwise kernels: **72.3 ms
vs 31.0 ms**.

Attributing `custom`'s step to operators (fp32, L=1024, one training step):

| Operator in `custom` | Device time | Calls | Where it comes from |
| --- | --- | --- | --- |
| `masked_fill_` | 18.5 ms | 8 | padding mask on the scores, and the zeroing of fully-masked rows — forward and backward, two layers |
| device-to-device copy | 18.6 ms | 8 | `masked_fill` is out-of-place, so each call first clones the `L × L` tensor |
| `div` on the `L × L` tensor | 9.3 ms | 4 | `scores / √d_k`, forward and backward, two layers |

That is **46 ms of a 108 ms step**, spent on three full passes over a 512 MiB
tensor that `nn.MultiheadAttention` never makes:

- it **pre-scales `q`** (an `L × d_k` tensor) instead of dividing the scores;
- it **folds the mask into the matmul** as an additive term (`baddbmm`) instead
  of a separate `masked_fill`;
- it has **no fully-masked-row guard**, which is exactly why it returns NaN for
  such rows (Task 3 report §4.2). Our guard is a correctness feature with a
  measurable price.

The gap grows with L because these passes are memory-bound and the tensor they
touch is `O(L²)`. At L=128 there is no gap at all.

The fused QKV projection does show up, just not in time. `torch_weights`
launches 16 fewer GEMMs per step (50 vs 66), 12 of them from packing three
projections into one. At `d_model=128` those GEMMs are small, and the device
time they save is lost in the noise.

### 4.2 Fused attention kernels — the `torch_weights` → `torch_fast` gap

With `need_weights=False` (and outside the fp32 inference fast path), SDPA
dispatches to the memory-efficient kernel, which tiles Q/K/V on-chip with an
online softmax and recomputes the probabilities in backward. Same FLOPs, far
fewer HBM round-trips, and memory linear in L.

*Evidence:* memory exponent 0.92 vs 1.80 (§3.5). At L=1024 in training,
**4.8× less memory** than `torch_weights` in fp32, and 2.7× faster in fp16.
The profiler shows no softmax kernel at all for this arm: it happens inside
`fmha_cutlassF` / `fmha_cutlassB`.

### 4.3 Dispatch overhead at short lengths

At L=128 the GPU work per step is a few milliseconds and the step is bound by
kernel launches and Python-side dispatch, not arithmetic. The three fp32
training arms sit within 0.33 ms of each other with IQRs of 1.6–2.1 ms:
indistinguishable.

fp16 at L=128 is *slower* than fp32 for `custom` (6.84 vs 5.35 ms). Autocast
adds cast kernels: 311 launches per step against 234. The one row where a
library arm loses to `custom` is fp16 inference at L=128 (2.82 vs 1.59 ms for
`torch_weights`). Its device-side kernel count is lower, not higher, so the
cost is on the CPU side. The CPU side was not profiled, so the precise cause is
not established.

### 4.4 Hardware gating and what it did not decide

The 4070 admits FlashAttention, but the configuration benchmarked never
reaches it: the padding mask rules it out, and in fp32 it has no kernel. So
the measured fused-path gap is the **memory-efficient** gap. On this point the
result would transfer to a T4 unchanged. A batch with no padding, passed with
`key_padding_mask=None` in fp16, would be Flash-eligible here. That
configuration was not part of the benchmark.

---

## 5. Threats to validity

- **One GPU type** (RTX 4070, consumer card, sm89). Absolute numbers will
  differ elsewhere; the mechanisms in §4 should not.
- **Desktop GPU, not a dedicated server.** Mitigated by 100 iterations and
  median/IQR. At L ≥ 512 IQRs are small next to the gaps; at L ≤ 256 they are
  not, and differences there are not claimed.
- **One model size** (`d_model=128`, 2 layers, 4 heads). With wider models the
  GEMMs grow and the fused-QKV saving (§4.1) could matter more; the `L × L`
  effects would not shrink.
- **FlashAttention not exercised**, for the reasons in §4.4.
- **No arm ran out of memory.** The `L=1024` ceiling was a choice, not a
  constraint, so the OOM behaviour the plan anticipated on 16 GB cards was not
  reached on this 12 GB card either.

---

## 6. When the custom implementation is still preferable

Worth stating, because the honest conclusion is not "always use the library":

- It is the only one of the three that returns **per-head attention weights**,
  which the visualisation deliverables need. `nn.TransformerEncoder` never
  returns them at all.
- It returns **zeros, not NaN**, for a fully-masked row. §4.1 measured what
  that guard costs.
- It can be modified freely — a custom mask, a different scaling, a new
  positional scheme. This is precisely the motivation behind FlexAttention.
- It is readable. The performance gap is a deliberate trade for that, and
  §4.1 shows most of the non-fused part of it could be recovered by scaling
  `q` instead of the scores and masking in place.

---

## 7. Conclusion

On an RTX 4070, the from-scratch encoder trains to the same accuracy as both
library variants (all within 0.1 points over 5 seeds). At L=1024 it takes 2.1×
longer and 4.9× the memory of the fused path in fp32 training, and 4.0× the
time and 6.7× the memory in fp16. The memory gap is entirely kernel dispatch:
`need_weights=False` reaches the memory-efficient kernel, whose memory grows
linearly in L where the explicit path grows quadratically. The time gap has a
second, unpredicted component: even at equal algorithm, `custom` trains
1.4–1.55× slower than `nn.MultiheadAttention` at L ≥ 512. Profiling traced that to three
memory-bound passes over the `L × L` tensor (scaling, out-of-place masking,
and the fully-masked-row guard), not to the fused QKV projection the plan
expected. Done again, the benchmark would add a no-padding arm to exercise
FlashAttention, and a variant of `custom` that pre-scales `q` and masks in
place, to confirm the §4.1 attribution by removing it.
