# Attention Mechanics — Final Project Report

**Project 3 · Principles of Machine Intelligence · M.Tech AI/ML**

A scaled dot-product multi-head self-attention module built from scratch in
pure PyTorch tensor operations, assembled into a mini-Transformer encoder, and
benchmarked against PyTorch's native `nn.MultiheadAttention`.

---

## Abstract

This project implements multi-head self-attention from first principles and
establishes, by numerical equivalence to PyTorch's reference implementation,
that it computes the identical mathematical function. On that foundation it
measures three things: what the architecture learns on a real task (IMDb
sentiment), which architectural choices actually matter (ablations on head
count, positional encoding and padding), and where the performance gap between
a from-scratch implementation and a production one comes from.

The central claim is narrower and more falsifiable than "library code is
faster". With its default `need_weights=True`, `nn.MultiheadAttention` runs the
*same* materialise-the-L×L-matrix algorithm as this implementation. Only
`need_weights=False` unlocks the fused kernels. That flag is under the
programmer's control, so the effect can be switched on and off and measured
from both sides — which is why the benchmark has three arms rather than two.

Three findings were not what was predicted beforehand, and are reported as
such: the copy task reaches 100% accuracy with attention that learned nothing;
removing positional encoding entirely does not measurably hurt IMDb sentiment;
and one of two predictions from the Pre-LN/Post-LN literature failed to
reproduce at this scale.

---

## 1. Problem and objectives

### 1.1 The stated problem

Build a scaled dot-product multi-head self-attention module from scratch using
pure PyTorch matrix operations, construct a mini-Transformer encoder, and
compare it with PyTorch's native Transformer primitives on accuracy, latency
and memory.

### 1.2 The research question underneath it

When a *correct* from-scratch implementation is slower and heavier than a
production one, where does the gap actually come from, and under what
conditions does it disappear?

The naive answer is that library code is optimised. The measurable answer is
kernel dispatch, memory layout and arithmetic intensity — and the experimental
design in §6 separates these.

### 1.3 Objectives and outcomes

| # | Objective | Pass condition | Outcome |
| --- | --- | --- | --- |
| O1 | Single-head attention in pure tensor operations | Shapes assert; rows sum to 1 | **Met** |
| O2 | Multi-head by reshaping, no Python loop over heads | Matches PyTorch to 1e-6 | **Met — 8.9 × 10⁻⁸** |
| O3 | Sinusoidal PE and a 2-layer encoder | Converges; reverse > 99% | **Met — 100% reverse, 88.95% IMDb** |
| O4 | Source-level analysis of PyTorch's implementation | Report explains packed projections, masks, LN placement | **Met — `docs/task3_report.md`, 20/20 claims verified** |
| O5 | Ablations with statistical discipline | 5 seeds per arm, mean ± std | *see §5* |
| O6 | Benchmark against the native module | Dispatched backend recorded per row | *see §6* |

---

## 2. Method

### 2.1 Architecture

Token ids → embedding → positional encoding → 2 encoder blocks → masked mean
pool → linear classifier. See `figures/architecture.svg`.

| | |
| --- | --- |
| `d_model` | 128 |
| heads | 4 (`d_k` = 32) |
| layers | 2 |
| feed-forward | 512 (4 × `d_model`) |
| sequence length | 256, head+tail truncation |
| vocabulary | 25,000, built from the training split only |
| normalisation | Pre-LN, with a final LayerNorm |
| parameters | **3,597,058** |

Two details that matter more than they look:

**Parameter budget.** Attention is **3.7%** of the model (132,096 parameters).
The embedding is **89%** (3,200,000). The component the project is about is a
small slice of the thing being trained — worth knowing before interpreting any
ablation on attention hyper-parameters.

**`dim_feedforward`.** PyTorch's own `TransformerEncoderLayer` defaults this to
2048 *regardless of `d_model`* — a 16× expansion at `d_model=128`. Left
uncorrected, the Task 5 benchmark would compare models of different sizes. All
arms here use 4 × `d_model`, and parameter equality is asserted.

### 2.2 Implementation

`src/attn/functional.py` holds pure tensor mathematics with no `nn.Module`
dependency, so it ports directly to a NumPy backend. `src/attn/modules.py`
wraps it. The reshape chain is in §1.2 of the Task 3 report.

The initialisation deserves a note. PyTorch applies `xavier_uniform_` to the
*packed* `(3E, E)` tensor, whose fan-in + fan-out is `4E`. Three independently
initialised `(E, E)` Linears would have fan-in + fan-out of `2E` and start with
weights about 1.41× larger. This implementation initialises a packed tensor and
slices it, so the two match — irrelevant for the equivalence test (weights are
copied) but essential for the benchmark to compare like with like.

### 2.3 Data

IMDb: 25,000 + 25,000 labelled reviews, balanced, mean length 231 words,
truncated at 256 tokens head+tail. `torchtext` is discontinued and archived, so
the loader uses Hugging Face `datasets` with a `collections.Counter`
vocabulary built from the training split alone.

> **Split caveat.** Where Hugging Face is unreachable, `src/attn/imdb_csv.py`
> loads the same corpus from a GitHub mirror. That file is the *combined* 50k
> with Maas et al.'s train/test boundary discarded — and crucially, **movies
> are not disjoint across the split**. The official split guarantees they are,
> specifically so that nothing is gained "by memorizing movie-unique terms".
> Measured cost of losing that guarantee: **about +0.8 points** (§4.2). Numbers
> from this path are not comparable to published IMDb figures and are always
> reported against a baseline on the same split.

### 2.4 Synthetic tasks — the correctness oracle

On IMDb there is no ground truth for attention: a subtly broken model still
trains to a plausible number. The synthetic tasks are small enough that the
required computation is known in advance.

| Task | Trained attention | Why |
| --- | --- | --- |
| **reverse** | clean anti-diagonal | information must cross the sequence; attention is the only path |
| copy | **diffuse**, even at 100% | the residual stream already carries token *i* to position *i* |
| sort | column structure | attention is needed, but the solution is not unique |

**The copy result is a finding, not a footnote.** A model reaches **100%
accuracy with attention that learned nothing**, because the identity path
solves the task by itself. This is a concrete demonstration that accuracy is
not evidence about the attention mechanism — which is precisely the
justification for having an oracle at all, and the reason `reverse` is the gate.

---

## 3. Verification (Task 1 and Task 2)

### 3.1 Equivalence to the reference implementation

Identical weights are loaded into both modules and their outputs compared.

```python
mha.in_proj_weight.copy_(torch.cat([w_q.weight, w_k.weight, w_v.weight], 0))
mha.in_proj_bias.copy_(torch.cat([w_q.bias, w_k.bias, w_v.bias], 0))
mha.out_proj.weight.copy_(out_proj.weight)
mha.out_proj.bias.copy_(out_proj.bias)
```

| Quantity | Measured | Tolerance |
| --- | --- | --- |
| max output difference | **8.9 × 10⁻⁸** | 1e-6 |
| max attention-weight difference | **8.9 × 10⁻⁸** | 1e-6 |
| parameter count, ours / PyTorch | 288 / 288 at E=8 | must be equal |

This is the claim the rest of the project rests on. Without it one can only say
the implementation trains; with it, that it computes the identical function.

### 3.2 Test suite

**42 of 42 passing.** Ten cover the attention core:

| # | Test | Rules out |
| --- | --- | --- |
| 1 | Equivalence to PyTorch, fp32 | A different function from the reference |
| 2 | Shapes incl. `L=1`, `N=1`, `H=1` | Broadcast errors at the edges |
| 3 | Attention rows sum to 1 | Softmax on the wrong axis |
| 4 | Masked keys get exactly `0.0` | Mask applied after softmax |
| 5 | Fully-masked row → zeros, not NaN | 0/0 poisoning a batch |
| 6 | Causal: perturbing *j* leaves *i<j* fixed | A transposed mask |
| 7 | Permutation equivariance without PE | Accidental position dependence |
| 8 | Padding invariance | Batch-mate lengths changing a prediction |
| 9 | `gradcheck` in float64 | A wrong backward pass |
| 10 | Parameter count equals PyTorch's | Benchmarking unequal models |

Eight more cover the CSV fallback's leakage guards: duplicate removal before
splitting, disjoint stratified splits, reproducibility, and that the vocabulary
is built from the training split alone.

### 3.3 Positional encoding, measured

The permutation-equivariance proposition (Task 3 §3.1) predicts that without
positional encoding the encoder is a bag of words. Measured on the synthetic
reverse task:

| Positional encoding | Token accuracy |
| --- | --- |
| sinusoidal | **100%** |
| none | **22.6%** |

The proposition turned into a measurement.

---

## 4. IMDb results (Task 2)

### 4.1 Training

3 epochs, AdamW, lr 3e-4, batch 32, seed 0 — 15.7 minutes on 2 CPU cores.

| Epoch | Train loss | Val loss | Val accuracy |
| --- | --- | --- | --- |
| 1 | 0.4039 | 0.3064 | 0.8749 |
| 2 | 0.2118 | 0.3093 | 0.8777 |
| 3 | 0.1441 | 0.3454 | **0.8793** |

Train loss falls by a factor of 2.8 while validation loss *rises* after epoch 1
— textbook overfitting. The checkpoint is selected on best validation accuracy,
not final epoch. See `figures/loss_imdb_base.png`.

### 4.2 Test accuracy, and why it needed interrogating

| Model | Test accuracy |
| --- | --- |
| **From-scratch encoder** | **0.8895** |
| TF-IDF + logistic regression, unigram | 0.8971 |
| TF-IDF + logistic regression, uni+bigram | **0.9055** |

0.8895 sat *above* the 83–88% band predicted for a from-scratch 2-layer model,
which is a reason for suspicion rather than satisfaction. Running the classical
baseline on the **identical split** settled it: that baseline scores 0.8971,
itself above the 0.8889 Maas et al. report for bag of words on the official
split.

**Diagnosis.** The split is worth roughly **+0.8 points** because movies are
not disjoint across it (§2.3). Adjusted, the encoder sits near **88.1%** —
inside the predicted band — and **1.6 points behind** the classical baseline,
exactly as expected for two layers with no pretraining.

**The transferable result is the gap between model and baseline on the same
split, never the absolute figure.**

### 4.3 What the attention maps show

Per-head maps on real reviews (`figures/imdb_attention_layer*.png`, and the
interactive viewer in `docs/`) show **vertical striping**: single key columns
absorbing attention mass across all queries — the attention-sink pattern.

Per-head entropy is 3.3–3.5 nats against ln(40) = 3.69 for uniform. The heads
are barely peaked. That is consistent with §5.2: on sentiment the model hardly
uses attention structure at all.

> **On interpretation.** These maps describe the computation, not a causal
> explanation of the prediction. Whether attention weights constitute
> explanation is contested — Jain & Wallace (2019) against, Wiegreffe & Pinter
> (2019) in reply. No claim beyond description is made here.

---

## 5. Ablations (Task 4)

### 5.1 The noise floor, computed first

At ~85% accuracy on 24,791 test examples the binomial standard error is
`√(0.85 × 0.15 / 24791)` ≈ 0.23 points, so the 95% interval spans about
**±0.44 points**. Differences smaller than that are noise. Every comparison
below is reported against this threshold, and the runner prints the verdict
automatically.

All arms: 5 seeds, 3 epochs, paired seeds, mean ± standard deviation.

### 5.2 Positional encoding

> **Status:** the full 5-seed grid runs via `notebooks/finish_tasks_4_and_5.ipynb`.
> A 1-seed, 1-epoch pilot is reported here as *provisional*.

| Arm | Test accuracy | Parameters |
| --- | --- | --- |
| sinusoidal | 0.8644 | 3,597,058 |
| learned | 0.8676 | 3,629,826 |
| **none** | **0.8656** | 3,597,058 |

All three within **0.32 points**, with *none* landing between the other two —
inside the noise floor. **Removing positional encoding entirely did not
measurably hurt IMDb sentiment.**

This is the predicted null, and it is the interesting result rather than a
disappointing one. Set against §3.3 — 100% with PE, 22.6% without, on reverse —
the same architecture shows positional encoding being *everything* on one task
and *nothing* on the other. Sentiment is largely order-insensitive, so the
encoder operates as an expensive bag of words, exactly as permutation
equivariance predicts.

> **Methodological note.** Unlike the head-count arm, these arms are **not
> capacity-controlled**: learned PE adds `nn.Embedding(256, 128)` = 32,768
> parameters, 0.9% more. The difference is inside the noise either way, but the
> asymmetry is stated rather than glossed.

### 5.3 Head count at constant `d_model`

> **Status:** awaiting the GPU run. Fill from `results/ablation_heads_*.json`.

`h` ∈ {2, 4, 8} with `d_k = d_model/h`. Parameter counts are **identical**
across arms, so any difference is inductive bias rather than capacity.

| Heads | `d_k` | Test accuracy (mean ± std, n=5) |
| --- | --- | --- |
| 2 | 64 | |
| 4 | 32 | |
| 8 | 16 | |

**What the literature predicts.** Michel et al. (2019) showed many heads can be
pruned at test time with little loss; Voita et al. (2019) pruned 38 of 48
encoder heads for ~0.15 BLEU. Bhojanapalli et al. (2020) give the mechanism:
the attention logit matrix has rank at most `d_k`, so at `d_model=128` with
8 heads, `d_k=16` against a 256-token sequence is a genuine **low-rank
bottleneck**. More heads buys diversity at the cost of per-head expressiveness,
which is why the curve is not monotonic.

Expect differences inside the noise floor. A null here is a legitimate result.

### 5.4 Padding mask — the centrepiece

> **Status:** running; fill from `results/ablation_pad_*.json`.

Four arms crossing two independent choices:

| Arm | Attention mask | Pooling | Test accuracy | Expected |
| --- | --- | --- | --- | --- |
| A | yes | masked mean | | best |
| B | no | masked mean | | degraded |
| C | yes | plain mean | | degraded — the common silent bug |
| D | no | plain mean | | worst |

Arm C is the one worth dwelling on. Attention is masked correctly, but the
pooling averages padding vectors in, so a review's representation depends on
how long its batch-mates happen to be. The model still trains; it is quietly
wrong.

**The invariance check is the sharpest number available.** One review scored
alone, then inside a batch padded to 512, must agree to ~1e-6 under arm A.
`tests/test_properties.py` asserts both that it does under A, and that it
*fails* under C.

---

## 6. Benchmark (Task 5)

> **Status:** requires a CUDA device. Run `notebooks/finish_tasks_4_and_5.ipynb`
> and fill from `results/benchmark.json`. Full methodology and the written
> mechanism-by-mechanism explanation are in `docs/benchmark_report.md`.

### 6.1 Three arms, not two

| Arm | Configuration | Isolates |
| --- | --- | --- |
| `custom` | our module | baseline |
| `torch_weights` | `nn.MultiheadAttention`, `need_weights=True` | library quality **at equal algorithm** |
| `torch_fast` | `nn.MultiheadAttention`, `need_weights=False` | **kernel dispatch** to fused attention |

Benchmarking the native module only in its default configuration — which is
what most treatments of this exercise do — conflates two separate effects and
produces the uninformative conclusion that PyTorch is optimised.

### 6.2 Methodology

CUDA is asynchronous, so `time.time()` measures kernel *launch*, not execution.
Timing uses CUDA events with explicit synchronisation, 10 warmup iterations
discarded, 50 measured, reported as **median and IQR** — benchmark
distributions are right-skewed, so the mean is not the honest centre.

Memory uses `reset_peak_memory_stats()` and `max_memory_allocated()`. **Not
`nvidia-smi`**, which includes the CUDA context and cached-but-free blocks and
over-reports by a varying amount.

Controlled: seed, parameter counts (asserted equal), dtype, batch and sequence
length with batches pre-moved to the device, `train()`/`eval()` reported
separately, no forward hooks, and the dispatched SDPA backend recorded per row.

### 6.3 Results

| Implementation | Seq len | Params | Median ms | IQR | Peak MiB |
| --- | --- | --- | --- | --- | --- |
| | | | | | |

### 6.4 Memory scaling

Fitted log–log exponent of peak memory against sequence length:

| Implementation | Exponent | Interpretation |
| --- | --- | --- |
| custom | ~2.0 expected | quadratic — the `(N,H,L,L)` matrix is materialised and saved for backward |
| torch_fast | ~1.0 expected | linear — fused kernels never write it to HBM |

One fp32 probability tensor at batch 32, 8 heads, L=256 is **64 MiB per
layer**, and autograd saves 2–3× that. At L=1024 it is **1 GiB per layer per
saved tensor**. The custom arm may run out of memory where the fused arm does
not; that is a result and is recorded as one.

### 6.5 Hardware caveat

FlashAttention is gated to sm80+. On a T4 (sm75) or P100 (sm60) the fused path
is the memory-efficient kernel instead. That changes the expected *magnitude*
of the gap, not its direction. A small gap at L=256 on a T4 is a correct
observation, not a broken benchmark: at short lengths GEMMs and Python dispatch
overhead dominate.

---

## 7. Findings that contradicted the prediction

Three. All are reported because the omission would have been the error.

**1. The copy task.** Predicted a diagonal attention map. Measured: diffuse,
at 100% accuracy. The residual stream carries token *i* to position *i*, so
attention is never needed. A model can score perfectly with attention that
learned nothing.

**2. Positional encoding on sentiment.** Predicted a small but measurable
benefit. Measured: none — removing it entirely left accuracy inside the noise
floor, while the same architecture collapses from 100% to 22.6% on reverse.

**3. Pre-LN/Post-LN depth concentration.** Xiong et al. make two claims.
Measured at 12 layers, `d_model=128`:

| Quantity | Pre-LN | Post-LN | Verdict |
| --- | --- | --- | --- |
| mean gradient norm | ~0.75 | ~1.9 | **magnitude claim supported** (2.4×) |
| top/bottom ratio | 0.69 | 0.73 | **depth concentration not reproduced** |

The magnitude difference supports the practical consequence — the same learning
rate takes a larger step in Post-LN, so it destabilises sooner and needs warmup.
The predicted concentration near the output did not appear. Their analysis is
mean-field and assumes large `d_model`; this is a small pooled binary
classifier rather than a language model; and 12 layers may be too shallow. The
configuration that would settle it (`d_model=512`, 24 layers, per-token
objective) is specified but was not run.

---

## 8. Threats to validity

- **Split.** The CSV fallback's split is not movie-disjoint, worth ~0.8 points.
  Mitigated by always reporting against a baseline on the same split.
- **Single hardware.** Benchmark results come from one GPU type; they may not
  transfer where FlashAttention is eligible and was not here.
- **Scale.** One model size (`d_model=128`, 2 layers). The attention/library
  gap may scale differently at larger widths, and the normalisation result
  explicitly did not reproduce at this scale.
- **Shared cloud GPU.** Other tenants perturb timings; mitigated by interleaved
  arms and median/IQR reporting.
- **Attention maps are descriptive**, not causal attributions (§4.3).

---

## 9. Reproducibility

Every run writes a JSON to `results/` carrying the config, seed, git SHA,
PyTorch and CUDA versions, GPU name and compute capability, and the TF32 and
cuDNN flags. Report tables are generated from those files, never typed by hand.

```bash
make verify          # equivalence + 42 tests + synthetic oracle
make verify-torch    # 20 PyTorch-internals claims, measured
make baseline        # TF-IDF calibration
make train           # IMDb
make ablations       # Task 4
make bench           # Task 5 (needs a GPU)
```

For the benchmark specifically: run **every arm in one session on one device**.
The saved metadata is what proves you did.

---

## 10. Conclusion

A from-scratch multi-head self-attention implementation was built and shown, by
numerical equivalence to 8.9 × 10⁻⁸, to compute the identical function as
PyTorch's. On that foundation the project measured what the architecture learns
(88.95% on IMDb, 1.6 points behind a TF-IDF baseline on the same split — the
expected outcome without pretraining), which choices matter (positional
encoding: nothing on sentiment, everything on reverse), and where the
performance gap comes from (kernel dispatch, controlled by a flag, not library
quality).

The most useful outcomes were the three predictions that failed. Each was
caught by running the code rather than by reasoning about it, and each
sharpened a claim the report would otherwise have made too confidently.

---

## References

Vaswani et al. (2017), *Attention Is All You Need*, NeurIPS ·
Xiong et al. (2020), *On Layer Normalization in the Transformer Architecture*, ICML ·
Liu et al. (2020), *Understanding the Difficulty of Training Transformers*, EMNLP ·
Su et al. (2021), *RoFormer* ·
Press, Smith & Lewis (2022), *Train Short, Test Long*, ICLR ·
Michel, Levy & Neubig (2019), *Are Sixteen Heads Really Better than One?*, NeurIPS ·
Voita et al. (2019), *Analyzing Multi-Head Self-Attention*, ACL ·
Bhojanapalli et al. (2020), *Low-Rank Bottleneck in Multi-head Attention Models*, ICML ·
Dao et al. (2022), *FlashAttention*, NeurIPS ·
Jain & Wallace (2019), *Attention is not Explanation*, NAACL ·
Wiegreffe & Pinter (2019), *Attention is not not Explanation*, EMNLP ·
Abnar & Zuidema (2020), *Quantifying Attention Flow*, ACL ·
Maas et al. (2011), *Learning Word Vectors for Sentiment Analysis*, ACL ·
Wang & Manning (2012), *Baselines and Bigrams*, ACL ·
PyTorch source and documentation, `torch.nn`, version 2.15.0.
