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

Tasks 4 and 5 ran on an RTX 4070 with the official IMDb split, five paired
seeds per arm. The from-scratch encoder reaches **87.76 ± 0.08%**, the same as
both library variants. At L=1024 the fused path trains **2.1× faster in fp32
(4.0× in fp16) in a fifth of the memory**. Five findings went against the
prediction made beforehand, and are reported as such:

- the copy task reaches 100% accuracy with attention that learned nothing;
- the padding-mask ablation, expected to be the clearest effect, is invisible
  in accuracy and shows up only as 1.5–2.3% of predictions flipping with batch
  padding;
- at equal algorithm the library is still 1.4–1.55× faster, because of three
  elementwise passes over the L×L tensor, not the fused QKV projection;
- the gap to a same-split baseline did not transfer between splits;
- one of two Pre-LN/Post-LN predictions failed to reproduce at this scale.

A provisional single-seed claim from earlier, that positional encoding does
nothing for sentiment, was overturned by the full grid. Removing it costs a
small but consistent 0.39 points.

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
| O3 | Sinusoidal PE and a 2-layer encoder | Converges; reverse > 99% | **Met — 100% reverse; 87.76% IMDb (official split)** |
| O4 | Source-level analysis of PyTorch's implementation | Report explains packed projections, masks, LN placement | **Met — `docs/task3_report.md`, 20/20 claims verified on CPU, 22/22 on GPU** |
| O5 | Ablations with statistical discipline | 5 seeds per arm, mean ± std | **Met — 4 groups × 5 seeds, paired 95% intervals (§5)** |
| O6 | Benchmark against the native module | Dispatched backend recorded per row | **Met — RTX 4070, kernel identified by profiler (§6)** |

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

**Which split each number comes from.** Tasks 4 and 5 (§5, §6, and §4.4) use
the **official split** from Hugging Face: 22,500 train, 2,500 validation carved
from train, 25,000 test, with train and test drawn from disjoint movies. The
first Task 2 run (§4.1–4.2) used the CSV fallback below, because Hugging Face
was unreachable from the machine it ran on.

> **Split caveat for the CSV path.** `src/attn/imdb_csv.py` loads the corpus
> from a GitHub mirror. That file is the *combined* 50k with Maas et al.'s
> train/test boundary discarded — and crucially, **movies are not disjoint
> across the split**. The official split guarantees they are, specifically so
> that nothing is gained "by memorizing movie-unique terms". Numbers from this
> path are not comparable to published IMDb figures. §4.4 measures what the
> overlap was worth.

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
(Re-run on the RTX 4070 by `scripts/verify.py`: 1.2 × 10⁻⁷ on outputs and
6.0 × 10⁻⁸ on weights, with a padding mask.)

### 3.2 Test suite

**45 of 45 passing.** Ten cover the attention core:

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

Three more (`tests/test_data.py`) were added when the GPU runs exposed two bugs
the suite could not see, because it only ever built loaders with no worker
processes and ran one training job per loader:

- **DataLoader workers crashed on Windows.** The collate function was a closure,
  and spawned workers cannot unpickle one. Every script using `num_workers=2`
  died at the first batch. It is now a module-level class.
- **The data order did not follow the seed.** The ablation runner shares one
  set of loaders across all runs, and nothing re-seeded the shuffle. Seed *k*
  therefore saw different batches in different arms, and a resumed grid could
  not reproduce an uninterrupted one. Each run now re-seeds the shuffle from
  its own seed, which is what makes the Task 4 comparisons genuinely paired.

Each new test was confirmed to fail on the old code.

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

3 epochs, AdamW, lr 3e-4, batch 32, seed 0 — 15.7 minutes on 2 CPU cores, CSV
split.

| Epoch | Train loss | Val loss | Val accuracy |
| --- | --- | --- | --- |
| 1 | 0.4039 | 0.3064 | 0.8749 |
| 2 | 0.2118 | 0.3093 | 0.8777 |
| 3 | 0.1441 | 0.3454 | **0.8793** |

Train loss falls by a factor of 2.8 while validation loss *rises* after epoch 1
— textbook overfitting. The checkpoint is selected on best validation accuracy,
not final epoch. See `figures/loss_imdb_base.png`.

### 4.2 Test accuracy on the CSV split, and why it needed interrogating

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

**Diagnosis at the time.** The split was estimated to be worth roughly **+0.8
points** because movies are not disjoint across it (§2.3), putting the encoder
near 88.1% on the official split and 1.6 points behind the bigram baseline.
§4.4 tests that estimate.

### 4.3 What the attention maps show

Per-head maps on real reviews (`figures/imdb_attention_layer*.png`, and the
interactive viewer in `docs/`) show **vertical striping**: single key columns
absorbing attention mass across all queries — the attention-sink pattern.

Per-head entropy is 3.3–3.5 nats against ln(40) = 3.69 for uniform. The heads
are barely peaked. That is consistent with §5: on sentiment, none of the
attention-side choices moves accuracy by more than half a point.

> **On interpretation.** These maps describe the computation, not a causal
> explanation of the prediction. Whether attention weights constitute
> explanation is contested — Jain & Wallace (2019) against, Wiegreffe & Pinter
> (2019) in reply. No claim beyond description is made here.

### 4.4 The official split, measured

The same configuration on the official split, on the GPU, 5 seeds (38.6 s per
3-epoch run on the RTX 4070), against baselines on the same official split:

| Model | CSV split | Official split | Change |
| --- | --- | --- | --- |
| **From-scratch encoder** (5 seeds on official) | 88.95 | **87.76 ± 0.08** | −1.19 |
| TF-IDF + logreg, unigram | 89.71 | 88.78 | −0.93 |
| TF-IDF + logreg, uni+bigram | 90.55 | 90.46 | −0.09 |
| *Maas et al. (2011), bag of words* | — | *88.89* | |

Three readings:

1. **The pipeline is sound.** The unigram baseline lands at 88.78% against the
   88.89% Maas et al. published for bag of words on this split.
2. **The +0.8-point estimate held for the model it was measured on**, the
   unigram baseline (−0.93). The encoder landed at 87.76%, 0.35 below the
   88.1% predicted, and inside the expected 83–88% band.
3. **The gap to the baseline did not transfer.** On the CSV split the encoder
   trailed the bigram baseline by 1.6 points; on the official split it trails
   by **2.7**. The movie overlap helped the transformer (−1.19 when removed)
   far more than the bigram model (−0.09). The likely reason is that a model
   with a learned embedding can memorise movie-specific terms that linear
   bigram features weight less heavily. That is an inference, not something
   this project tested. The earlier advice to compare "the gap, never the
   absolute" was better than comparing absolutes, but it was not
   split-invariant either.

Validation accuracy runs well above test (89.5% vs 87.8% at epoch 3). That is
consistent with the same mechanism: validation is carved from the training
movies, test is not. With 2,500 validation reviews (±1.2 points) and
checkpoint selection on validation, it is consistent with the mechanism, not
proof of it.

---

## 5. Ablations (Task 4)

### 5.1 Method and noise floor

All arms: official split, 3 epochs, **5 seeds, paired**. Seed *k* gets the same
initialisation and the same batch order in every arm (§3.2), so each arm is
compared with its reference through the per-seed differences. Reported: the
mean difference with a 95% t-interval over the five seeds. Pairing removes the
variance the arms share, which is what lets it detect differences smaller than
any single run can.

For scale: at 87.8% on 25,000 test reviews the binomial standard error is
`√(0.878 × 0.122 / 25000)` ≈ 0.21 points, so one run's accuracy is only good to
about **±0.41 points**. The seed-paired intervals capture training randomness
on this fixed test set; they do not include test-set sampling error, which is
what the ±0.41 describes.

Four arms in different groups are the same configuration under different
names. Their per-seed accuracies agree to **0.01 points or exactly**
(`results/summary.md`, reproducibility table), which is the check that the
pairing is real.

Every number below is generated by `scripts/summarize_results.py` from the
per-run JSON files. Figures: `figures/ablation_deltas.png` (all paired
differences on one axis) and `figures/ablation_<group>.png` (per seed).

![Paired differences, all ablations](../figures/ablation_deltas.png)

### 5.2 Positional encoding

| Arm | Params | Test accuracy % (n=5) | Paired Δ vs sinusoidal | 95% CI | Seeds below sinusoidal |
| --- | --- | --- | --- | --- | --- |
| sinusoidal | 3,597,058 | 87.76 ± 0.08 | — | — | — |
| learned | 3,629,826 | 87.45 ± 0.23 | −0.31 | [−0.66, +0.04] | 5 of 5 |
| **none** | 3,597,058 | **87.37 ± 0.10** | **−0.39** | **[−0.48, −0.29]** | 5 of 5 |

**Removing positional encoding costs 0.39 points**, consistently: every seed
lost between 0.29 and 0.46. That is below what a single run can resolve
(±0.41), so a one-seed comparison could not have seen it — and the earlier
1-seed, 1-epoch pilot, which reported "no measurable effect", did not. The
pilot's conclusion is withdrawn.

The effect is small next to the synthetic reverse task (§3.3), where removing
PE takes accuracy from 100% to 22.6%. Both are what permutation equivariance
predicts. Without position the encoder is a bag of words. Sentiment is mostly
carried by which words occur, so position adds little; reversal is carried
entirely by position.

Learned PE also scored lower on all five seeds, but one seed drove most of the
difference (−0.79), and its interval includes zero. It is **inconclusive** at
five seeds. These arms are **not capacity-controlled**: learned PE adds
`nn.Embedding(256, 128)` = 32,768 parameters, 0.9% more. The planned
train-at-256 / evaluate-at-512 extrapolation test was not run.

### 5.3 Head count at constant `d_model`

`h` ∈ {2, 4, 8} with `d_k = d_model/h`. Parameter counts are **identical**
across arms, so any difference is inductive bias rather than capacity.

| Heads | `d_k` | Params | Test accuracy % (n=5) | Paired Δ vs h=4 | 95% CI |
| --- | --- | --- | --- | --- | --- |
| 2 | 64 | 3,597,058 | 87.82 ± 0.11 | +0.06 | [−0.13, +0.25] |
| 4 | 32 | 3,597,058 | 87.76 ± 0.08 | — | — |
| 8 | 16 | 3,597,058 | 87.83 ± 0.09 | +0.07 | [−0.07, +0.20] |

Training curves, mean ± std over the five seeds:

| Heads | Epoch | Train loss | Val loss | Val accuracy % |
| --- | --- | --- | --- | --- |
| 2 | 1 | 0.4026 ± 0.0011 | 0.2909 ± 0.0232 | 88.10 ± 0.75 |
| | 2 | 0.2054 ± 0.0029 | 0.2858 ± 0.0117 | 89.18 ± 0.36 |
| | 3 | 0.1386 ± 0.0024 | 0.3146 ± 0.0093 | 89.29 ± 0.38 |
| 4 | 1 | 0.4037 ± 0.0016 | 0.2904 ± 0.0177 | 87.93 ± 0.53 |
| | 2 | 0.2055 ± 0.0033 | 0.2866 ± 0.0096 | 89.14 ± 0.31 |
| | 3 | 0.1388 ± 0.0027 | 0.3156 ± 0.0050 | 89.46 ± 0.37 |
| 8 | 1 | 0.4058 ± 0.0019 | 0.2880 ± 0.0163 | 88.13 ± 0.51 |
| | 2 | 0.2065 ± 0.0044 | 0.2845 ± 0.0103 | 89.10 ± 0.28 |
| | 3 | 0.1397 ± 0.0032 | 0.3129 ± 0.0087 | 89.37 ± 0.31 |

![Training loss across head counts](../figures/loss_heads.png)

**No detectable effect, as predicted.** The step-level loss curves lie on top
of one another for all three head counts, and both intervals include zero.
Michel et al. (2019) showed many heads can be pruned at test time with little
loss; Voita et al. (2019) pruned 38 of 48 encoder heads for ~0.15 BLEU.
Bhojanapalli et al. (2020) give the mechanism that *could* have made `h=8`
worse: the attention logit matrix has rank at most `d_k`, and `d_k=16` against
256 tokens is a genuine low-rank bottleneck. At this scale, on this task, it
does not bind — consistent with §5.2's evidence that the model barely uses
attention structure for sentiment.

### 5.4 Padding mask — the centrepiece

Four arms crossing two independent choices:

| Arm | Attention mask | Pooling | Test accuracy % (n=5) | Paired Δ vs A | 95% CI | Expected |
| --- | --- | --- | --- | --- | --- | --- |
| A | yes | masked mean | 87.76 ± 0.08 | — | — | best |
| B | no | masked mean | 87.79 ± 0.20 | +0.02 | [−0.24, +0.29] | degraded |
| C | yes | plain mean | 87.73 ± 0.12 | −0.04 | [−0.21, +0.14] | degraded — the common silent bug |
| D | no | plain mean | 87.69 ± 0.16 | −0.07 | [−0.34, +0.20] | worst |

**In accuracy, the predicted effect does not exist.** All four arms are within
0.1 points, and every interval includes zero. The bugs cost a little early in
training (epoch-1 validation accuracy: A 88.27%, D 87.22%), but three epochs
are enough for each arm to learn its way around them.

**Accuracy is the wrong instrument for this bug.** A correct model must give a
review the same score however much padding shares its batch. So each trained
model (seed 0) scored every test review twice: once unpadded, batched only with
reviews of identical length, and once right-padded to 256 tokens. 71.9% of
test reviews are shorter than 256 and so receive padding.

| Arm | Accuracy, unpadded | Accuracy, padded | Predictions that flip | Max logit change | Attention on pad keys |
| --- | --- | --- | --- | --- | --- |
| A: mask + masked mean | 87.74% | 87.74% | **0 of 25,000** | 1.4 × 10⁻⁶ | 0.0% |
| B: no mask + masked mean | 87.99% | 88.13% | **380** (1.52%) | 3.98 | 15.6% |
| C: mask + plain mean | 87.42% | 87.71% | **413** (1.65%) | 2.04 | 0.0% |
| D: no mask + plain mean | 87.40% | 87.70% | **577** (2.31%) | 4.44 | 12.2% |

This is the result the ablation exists for:

- **Only arm A is a function of the review alone.** Its logits agree to float
  precision with or without padding.
- In B, C and D, **between one review in 66 and one in 43 gets a different
  label depending on its batch-mates' lengths**, with logits moving by up to
  4.4. Mean accuracy hides
  it: the flips go both ways.
- Without the attention mask (B, D), real tokens put **12–16% of their
  attention on padding**.
- C and D score about **0.3 points lower when served one review at a time**
  than their test number claims. They learned under padding, and an unpadded
  request is a distribution shift. That is the practical cost of "quietly
  wrong": the offline number overstates the deployed one.

Script: `scripts/padding_invariance.py`; results: `results/padding_invariance.json`;
`tests/test_properties.py` asserts the same invariance for arm A and its
failure for arm C on an untrained model.

---

## 6. Benchmark (Task 5)

Full methodology, all four tables, the profiler evidence and the
mechanism-by-mechanism explanation are in `docs/benchmark_report.md`. The
summary:

### 6.1 Three arms, not two

| Arm | Configuration | Isolates |
| --- | --- | --- |
| `custom` | our module | baseline |
| `torch_weights` | `nn.MultiheadAttention`, `need_weights=True` | library quality **at equal algorithm** |
| `torch_fast` | `nn.MultiheadAttention`, `need_weights=False` | **kernel dispatch** to fused attention |

### 6.2 Methodology

CUDA events with explicit synchronisation, 10 warmup iterations, 100 measured,
**median and IQR**. Memory from `max_memory_allocated()` after
`reset_peak_memory_stats()`, never `nvidia-smi`. Controlled: seed, parameter
counts (3,597,058 in every arm, asserted), dtype, batch and length with
batches pre-moved to the device, `train()`/`eval()` separately, no hooks, TF32
and `cudnn.benchmark` off. All 48 cells in one session on one RTX 4070.

**Which kernel ran** was established with the profiler, not inferred
(`scripts/probe_kernels.py`). `torch_fast` used the **memory-efficient** SDPA
kernel in training. FlashAttention, though available on this GPU, never ran:
the padding mask rules it out, and it has no fp32 kernel.

### 6.3 Results

Training step, batch 32, L=1024:

| Implementation | fp32 ms | fp32 peak MiB | fp16 ms | fp16 peak MiB |
| --- | --- | --- | --- | --- |
| custom | 109.66 | 3,767 | 79.76 | 3,256 |
| torch_weights | 70.63 | 3,671 | 53.71 | 3,268 |
| torch_fast | **51.91** | **765** | **19.72** | **485** |

| Implementation | Test accuracy % (n=5) |
| --- | --- |
| custom | 87.76 ± 0.08 |
| torch_weights | 87.67 ± 0.09 |
| torch_fast | 87.68 ± 0.05 |

Accuracy is indistinguishable (all within 0.1 points). The speed-up of the
fused path over `custom` grows with length: 1.03× at L=128, 1.48× at 256, 1.81×
at 512, 2.11× at 1024 (fp32 training).

### 6.4 Memory scaling

![Peak memory and time against sequence length](../figures/scaling.png)

Log–log slope of peak training memory against L, between L=512 and 1024:

| Implementation | fp32 | fp16 | Interpretation |
| --- | --- | --- | --- |
| custom | **1.81** | 1.83 | quadratic — the `(N,H,L,L)` matrix is materialised and saved for backward |
| torch_weights | 1.80 | 1.78 | same algorithm, same scaling |
| torch_fast | **0.92** | 0.88 | linear — the fused kernel never writes it to HBM |

One fp32 probability tensor at batch 32, 4 heads, L=1024 is **512 MiB per
layer**. The custom arm peaks 3,002 MiB above the fused one — about six of
them. Nothing ran out of memory on the 12 GB card.

### 6.5 Where the gaps come from

- **`torch_weights` → `torch_fast`: kernel dispatch**, as designed. Memory
  exponent 0.92 against 1.80.
- **`custom` → `torch_weights`: not the fused QKV projection.** GEMM time is
  equal in the two arms. The gap is three memory-bound passes over the `L × L`
  tensor that our implementation makes and PyTorch's avoids. They take 46 ms of
  the 108 ms custom step at L=1024: dividing the scores by √d_k (PyTorch
  pre-scales `q`), out-of-place `masked_fill` (PyTorch folds the mask into
  `baddbmm`), and the fully-masked-row guard (PyTorch has none, and returns NaN
  there).
- **fp32 inference is a special case.** Both library arms take the native
  inference fast path, which with a mask computes an explicit softmax, so
  `need_weights=False` changes nothing there except returning 512 MiB less.

---

## 7. Findings that contradicted the prediction

Five. All are reported because the omission would have been the error.

**1. The copy task.** Predicted a diagonal attention map. Measured: diffuse,
at 100% accuracy. The residual stream carries token *i* to position *i*, so
attention is never needed. A model can score perfectly with attention that
learned nothing.

**2. The padding mask.** Predicted the clearest accuracy effect of any
ablation, with arm D worst. Measured: no accuracy difference at all (every
paired interval includes zero). The damage is real but lives elsewhere: 1.5–2.3%
of predictions flip with batch padding in arms B–D, against none in arm A
(§5.4). Accuracy was the wrong instrument.

**3. Equal algorithm, unequal speed.** Predicted `custom` ≈ `torch_weights`,
since both materialise the same matrix. Memory matched exactly; time did not.
The library trains 1.4–1.55× faster at L ≥ 512, and the predicted cause (the
fused QKV projection) was not the real one. Three elementwise passes over the
`L × L` tensor were (§6.5).

**4. The baseline gap across splits.** Predicted that the gap between model and
a same-split baseline transfers between splits even when absolute accuracy
does not. Measured: 1.6 points behind the bigram baseline on the CSV split,
2.7 on the official split. The movie overlap inflated the transformer more
than the baseline (§4.4).

**5. Pre-LN/Post-LN depth concentration.** Xiong et al. make two claims.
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

**A correction, not a contradiction.** An earlier draft reported from a 1-seed,
1-epoch pilot that removing positional encoding did not measurably hurt IMDb.
The 5-seed paired grid shows it does, by 0.39 points [0.29, 0.48] (§5.2). The
original prediction, a small but measurable benefit, was right; the pilot was
too weak to see it.

---

## 8. Threats to validity

- **Two splits.** Tasks 4–5 use the official split; the first Task 2 run used
  the CSV split, which is not movie-disjoint and inflated the encoder by 1.2
  points (§4.4). Comparisons are only ever made within one split.
- **Paired intervals and test-set noise.** Seed-paired intervals capture
  training randomness on one fixed test set, not sampling of the test set
  itself. Nine paired comparisons were made, so one marginal interval at 95%
  is expected by chance (the `torch_weights` accuracy interval, §6.3, touches
  zero).
- **Three epochs.** Every arm trained for 3 epochs. Validation loss rises after
  epoch 1–2, so longer training would not change the ranking, but effects that
  only emerge with more training are not ruled out.
- **Single hardware.** One RTX 4070. FlashAttention was admitted but never ran
  in the configuration benchmarked (§6.2), so the fused-path gap is the
  memory-efficient kernel's.
- **Scale.** One model size (`d_model=128`, 2 layers). The attention/library
  gap may scale differently at larger widths, and the normalisation result
  explicitly did not reproduce at this scale.
- **Padding invariance on one seed.** The flip rates in §5.4 come from one
  trained model per arm.
- **Attention maps are descriptive**, not causal attributions (§4.3).

---

## 9. Reproducibility

Every run writes a JSON to `results/` carrying the config, seed, git SHA,
PyTorch and CUDA versions, GPU name and compute capability, and the TF32 and
cuDNN flags. The JSON files for every number in §4.4–§6 are committed, and the
tables are generated from them by `scripts/summarize_results.py`, never typed
by hand. Tasks 4–5 ran at git `2108b09`.

```bash
make verify          # equivalence + 45 tests + synthetic oracle
make verify-torch    # PyTorch-internals claims, measured (22 on a GPU)
make baseline        # TF-IDF calibration
make train           # IMDb
make ablations       # Task 4, 5 seeds per arm
python scripts/run_ablations.py --arms impl --seeds 5 --epochs 3   # Task 5 accuracy
make bench           # Task 5 timing and memory (needs a GPU)
python scripts/probe_kernels.py        # which kernel each arm launched
python scripts/padding_invariance.py   # §5.4 flip rates
python scripts/summarize_results.py    # every table and figure in §5-6
```

For the benchmark specifically: run **every arm in one session on one device**.
The saved metadata is what proves you did.

---

## 10. Conclusion

A from-scratch multi-head self-attention implementation was built and shown, by
numerical equivalence to 8.9 × 10⁻⁸, to compute the identical function as
PyTorch's.

On the official IMDb split it reaches 87.76% — inside the predicted band, 2.7
points behind a bigram TF-IDF baseline, and indistinguishable from the same
model built on `nn.MultiheadAttention`. Across 65 paired runs, positional
encoding is worth a small but consistent 0.39 points on sentiment against
everything on reversal. Head count makes no difference. The padding mask makes
no difference to accuracy, while deciding whether a prediction depends on its
batch-mates.

The performance gap comes in two parts:

- **Kernel dispatch, controlled by a flag.** It is linear against quadratic
  memory, and 2.1–4.0× faster at L=1024.
- **Three avoidable passes over the attention matrix.** This part was found
  only by profiling, and it overturned the explanation the plan had assumed.

The most useful outcomes were again the predictions that failed. Each was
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
