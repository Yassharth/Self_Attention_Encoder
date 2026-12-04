# Attention Mechanics — Custom Self-Attention Encoder

Project 3, **Principles of Machine Intelligence** (M.Tech AI/ML).

A scaled dot-product multi-head self-attention module built from scratch in
pure PyTorch tensor operations, assembled into a mini-Transformer encoder, and
benchmarked against PyTorch's native `nn.MultiheadAttention`.

No high-level attention wrappers appear anywhere in the custom path — only
`nn.Module`, `nn.Linear`, `matmul`, `softmax`, `view` and `transpose`.

---

## Course deliverables

Every document the course brief asks for, and where it lives.

| Deliverable | Where |
| --- | --- |
| **Course brief** — the requirements being graded | [`docs/course_brief.md`](docs/course_brief.md) |
| **Report** | [`docs/final_report.md`](docs/final_report.md) · Task 3: [`docs/task3_report.md`](docs/task3_report.md) · Task 5: [`docs/benchmark_report.md`](docs/benchmark_report.md) |
| **Codebase on GitHub** | this repository |
| **github.io demo page** | [`docs/index.html`](docs/index.html) — per-head attention maps, served from `docs/` |
| **Visualizations** | [`figures/`](figures/) — architecture diagram, loss curves, attention heatmaps, ablation plots, memory/time scaling |
| **Presentations** | the review decks, below |
| **Action plan** | [`docs/action_plan.md`](docs/action_plan.md) — the phased plan and its gates |
| **Review 3 companion** | [`docs/review3_plain_language.md`](docs/review3_plain_language.md) — the notation (N, L, E, H, d_k) and every slide in plain language · [live copy](https://claude.ai/artifact/CMypEeP35UFJZSpeMzJB4x) |

Requirement-by-requirement status, including what still needs a CUDA device, is
in [`docs/course_brief.md` §6](docs/course_brief.md#6-requirement--deliverable-traceability).

### Presentations

The review decks are live documents rather than files here (links open for the
repository owner):

| Review | Covers | Link |
| --- | --- | --- |
| **Review 1** | Problem, literature, dataset, formulation | <https://claude.ai/artifact/R43aVp5CpGNsJBAe8Da9aJ> |
| **Review 2** | Tasks 1–3 with the verified implementation | <https://claude.ai/artifact/H9nW5eNsXVVoVPz5u6aXWb> |
| **Review 3** | Tasks 4 and 5, from the measured results | <https://claude.ai/artifact/V2PQQ8TyUGC9uBGAAupLsE> |

Each deck exports to PDF or PowerPoint from its own menu, which is the route to
a printed copy or a file committed here.

### Rebuilding the demo page

`docs/data/attention.json` is precomputed, so the demo page needs no model at
runtime. The committed copy came from an early CSV-split run. To rebuild it from
a model trained on the official split:

```bash
python scripts/train_imdb.py --config configs/base.yaml --seed 0 --save-checkpoint
python scripts/export_attention.py \
    --checkpoint results/model_base_seed0.pt \
    --vocab results/vocab_base.json
```

The first command prints the second with the paths filled in. Checkpoints are
gitignored, so neither the ablation runner nor the padding-invariance script
leaves one behind — they train in-process and discard the model. This flag is
the only thing that writes one on the official-split path.

---

## The claim this repository makes

Most write-ups of this project conclude that PyTorch is faster because it is
"optimised", which explains nothing. The measurable claim here is narrower and
falsifiable:

> The performance gap is governed by **which attention kernel gets dispatched**,
> not by library code quality. With its default `need_weights=True`,
> `nn.MultiheadAttention` runs the same materialise-the-L×L-matrix algorithm as
> this implementation. Only `need_weights=False` unlocks the fused backends —
> and that flag is under our control, so the effect can be switched on and off
> and measured from both sides.

Hence the benchmark has **three** arms, not two.

---

## Quick start

```bash
git clone https://github.com/Yassharth/Self_Attention_Encoder.git
cd Self_Attention_Encoder
pip install -r requirements.txt

# 1. The gate. Nothing downstream runs until this passes.
python scripts/verify.py

# 2. Classical baseline, for calibration (~1 minute)
python scripts/baseline.py

# 3. Train on IMDb
python scripts/train_imdb.py --config configs/base.yaml --save-figures

# 3b. ...and keep the model, if you want to rebuild the demo page from it
python scripts/train_imdb.py --config configs/base.yaml --save-checkpoint

# 4. Ablations (Task 4), plus Task 5's accuracy arm — 5 seeds per arm
python scripts/run_ablations.py --arms padding heads pe impl --seeds 5 --epochs 3 --resume

# 5. Benchmark (Task 5) — run on a GPU, all arms in one session
python scripts/benchmark.py --seq-lens 128 256 512 1024 --iters 100

# 6. Evidence the reports cite, then every table and figure from the JSON
python scripts/probe_kernels.py        # which attention kernel each arm launched
python scripts/padding_invariance.py   # do predictions depend on batch padding?
python scripts/summarize_results.py    # -> results/summary.md, figures/
```

Works on Linux, macOS and Windows. (On Windows, DataLoader workers are
spawned rather than forked; that used to crash every training script, and
`tests/test_data.py` now guards it.)

### Queueing Tasks 4 and 5 behind another GPU job

Both result-producing tasks need the GPU. If it is busy, start the queue now
and walk away — it waits, then runs both unattended:

```bash
# wait for whatever holds the GPU, then run everything
python scripts/gpu_queue.py --csv data/IMDB-Dataset.csv

# more reliable if you know the PID holding the GPU
python scripts/gpu_queue.py --csv data/IMDB-Dataset.csv --wait-pid 12345
```

It polls free GPU memory and requires it to *stay* free for 3 minutes before
starting, because memory dips between epochs and at checkpoints — a single
sample would happily start a second job on top of a running one. `--wait-pid`
avoids the guesswork entirely.

Everything is resumable: each ablation cell writes its own JSON and `--resume`
(on by default) skips completed ones, so an interrupted overnight run picks up
where it stopped. Output is tee'd to `results/queue_<timestamp>.log`.

### Verifying the Task 3 claims on your own machine

The report makes statements about PyTorch internals that have changed across
the 2.x line. Rather than quoting documentation, verify them:

```bash
python scripts/verify_pytorch_claims.py            # human-readable
python scripts/verify_pytorch_claims.py --markdown # table for the report
```

Each check is proved by construction or by catching the failure it predicts.
**20/20 pass on PyTorch 2.15.0 on CPU; 22/22 on an RTX 4070**, where section 5
(SDPA backend availability) expands to one check per backend.

### Measured results — Tasks 4 and 5 (official split, GPU)

NVIDIA GeForce RTX 4070, PyTorch 2.15.0+cu132, official Hugging Face split
(25,000 test reviews), 3 epochs, **5 paired seeds per arm**. Full write-up in
[`docs/final_report.md`](docs/final_report.md) §4.4–6 and
[`docs/benchmark_report.md`](docs/benchmark_report.md); every number is
generated from `results/*.json` into [`results/summary.md`](results/summary.md).

| Result | Measured |
| --- | --- |
| From-scratch encoder, test accuracy | **87.76 ± 0.08%** (TF-IDF unigram 88.78%, bigram 90.46%) |
| Same model on `nn.MultiheadAttention` (`need_weights` True / False) | 87.67 ± 0.09% / 87.68 ± 0.05% — indistinguishable |
| Heads 2 / 4 / 8 at `d_model` 128 | 87.82 / 87.76 / 87.83% — no detectable effect |
| Positional encoding: none vs sinusoidal | **−0.39 points**, 95% CI [−0.48, −0.29], lower on all 5 seeds |
| Padding mask / masked pooling removed | no accuracy effect — but **1.5–2.3% of predictions flip** with batch padding, vs 0 with both |
| Training step at L=1024, fp32: custom → fused | 109.7 → 51.9 ms (**2.1×**), 3,767 → 765 MiB (**0.20×**) |
| Same, fp16 autocast | 79.8 → 19.7 ms (**4.0×**), 3,256 → 485 MiB (**0.15×**) |
| Peak-memory growth in L (log–log slope, L=512→1024) | custom **1.81** (quadratic), fused **0.92** (linear) |

Two findings went against the plan. First, the library is 1.4–1.55× faster
than the custom module even at equal algorithm (`need_weights=True`). Profiling
puts that on three elementwise passes over the L×L matrix, not the fused QKV
projection. Second, FlashAttention, though available on this GPU, never ran:
the padding mask rules it out, so every fused row is the memory-efficient
kernel.

### Measured results — first Task 2 run (CSV split, CPU)

Run on PyTorch 2.15.0, CPU, 2 cores, 3 epochs, 15.7 min, seed 0. **Local CSV
split — see the caveats below.**

| Model | Test accuracy | Notes |
| --- | --- | --- |
| From-scratch encoder (2 layers, d_model 128) | **0.8895** | 3,597,058 params |
| TF-IDF + logreg, unigram | 0.8971 | same split |
| TF-IDF + logreg, uni+bigram | **0.9055** | same split — **beats the transformer** |

Training: epoch 1 val 0.8749 → epoch 3 val 0.8793, with train loss falling
0.404 → 0.144 against val loss *rising* 0.306 → 0.345. Classic overfitting after
epoch 1; the saved checkpoint is selected on best validation accuracy.

**Read these numbers carefully.** 0.8895 looks high against the 83–88% band
predicted for a from-scratch model, but the baseline on the *same split* scores
0.8971 — above the 0.8889 that Maas et al. report for bag of words on the
official split. The split is therefore worth roughly **+0.8 points** of free
accuracy, because the combined CSV cannot reproduce the official guarantee that
train and test contain disjoint *movies*. Adjusted for that, the encoder lands
at roughly 88.1% — inside the predicted band — and sits **1.6 points behind** the
classical baseline, exactly as expected for two layers with no pretraining.

The official-split run above tested this. The +0.8 estimate held for the
unigram baseline it came from (−0.93 on the official split). But the encoder
lost 1.2 points and the bigram baseline only 0.1, so the gap to the bigram
baseline grew from 1.6 to **2.7** points. Compare models on one split; even the
gap to a baseline does not transfer cleanly between splits.

### If Hugging Face is unreachable

Some networks block `huggingface.co`. Every script above has a CSV twin that
reads the same corpus from a local two-column file (`review,sentiment`):

```bash
python scripts/train_imdb_csv.py --csv path/to/IMDB-Dataset.csv --save-figures
```

Two caveats travel with any number produced this way, and both are printed at
the top of every run:

1. **Movies are not disjoint across the split — this inflates accuracy.** Maas
   et al. built the official split so train and test hold a *disjoint set of
   movies*, specifically so that nothing is gained "by memorizing movie-unique
   terms". The CSV carries no movie identifiers, so that cannot be rebuilt;
   reviews of the same film land on both sides and plot terms, actor names and
   titles become shortcuts. Measured cost: **about +0.8 points**.
2. **Not the official boundary.** The proportions are reconstructed locally and
   seeded, not inherited.
3. **Duplicates removed first.** That file contains 418 exactly-duplicated
   reviews. Left in, a duplicate can straddle the train/test boundary and leak
   outright.

The vocabulary is built from the training split only in both paths — building
it over the whole file would leak test vocabulary into the model, which
`tests/test_imdb_csv.py` asserts against.

Always pair a CSV run with the baseline on the identical split:

```bash
python scripts/baseline.py --csv path/to/IMDB-Dataset.csv --seed 0
```

---

## The correctness gate

The single most valuable thing in this repository is `scripts/verify.py`. It
loads **identical weights** into our module and PyTorch's, and asserts the
outputs agree to `1e-6`.

Without that test you can only claim the implementation trains. With it you can
claim it computes the **identical mathematical function** — a far stronger
statement, and the reason every experiment downstream means anything.

The weight mapping, which is also the answer to the most-asked viva question:

```python
# PyTorch packs Q, K, V into one (3E, E) tensor, in that row order.
mha.in_proj_weight.copy_(torch.cat([w_q.weight, w_k.weight, w_v.weight], dim=0))
mha.in_proj_bias.copy_(torch.cat([w_q.bias,   w_k.bias,   w_v.bias],   dim=0))
mha.out_proj.weight.copy_(out_proj.weight)
mha.out_proj.bias.copy_(out_proj.bias)
```

Three conditions must hold or the comparison is invalid: dropout 0 with both in
`.eval()`; `batch_first=True`; and contiguous head chunks, so head *h* owns
features `[h·d_k, (h+1)·d_k)`.

### The ten tests

| # | Test | What it rules out |
| --- | --- | --- |
| 1 | Equivalence to PyTorch, fp32 | A different function from the reference |
| 2 | Shapes, incl. `L=1`, `N=1`, `H=1` | Broadcast errors at the edges |
| 3 | Attention rows sum to 1 | Softmax on the wrong axis |
| 4 | Masked keys get exactly `0.0` | Mask applied after softmax |
| 5 | Fully-masked row → zeros, not NaN | The 0/0 case poisoning a batch |
| 6 | Causal: perturbing *j* leaves *i<j* fixed | A transposed mask |
| 7 | Permutation equivariance without PE | Accidental position dependence |
| 8 | Padding invariance | Batch-mate lengths changing a prediction |
| 9 | `gradcheck` in float64 | A wrong backward pass |
| 10 | Parameter count equals PyTorch's | Benchmarking unequal models |

Plus eight more in `tests/test_imdb_csv.py` covering the CSV fallback: duplicate
removal, disjoint stratified splits, reproducibility, and that the vocabulary is
built from the training split alone. And three in `tests/test_data.py`: the
collate function survives pickling into spawned DataLoader workers, a real
two-worker loader runs, and a run's data order is set by its own seed rather
than by how many runs shared the loader before it. **45 tests in all.**

Test 8 is the most convincing single number: one review scored alone, then
inside a batch padded to 512, must agree to ~1e-6. On trained IMDb models it
holds for every one of 25,000 test reviews with the mask and masked pooling,
and fails for 1.5–2.3% of them without (`scripts/padding_invariance.py`).

### The synthetic oracle

On IMDb there is no ground truth for attention — a subtly broken model still
trains to a plausible number. The synthetic tasks are small enough that the
required computation is known in advance, so the map can be checked.

What each task actually demands — **measured, not assumed**:

| Task | Trained attention | Why |
| --- | --- | --- |
| **reverse** | clean anti-diagonal | information must cross the sequence; attention is the only path |
| copy | **diffuse**, even at 100% | the residual stream already carries token *i* to position *i* |
| sort | column structure | attention is needed, but the solution is not unique |

The copy result is worth putting in the report. A model reaches **100% accuracy
with attention that learned nothing**, because the identity path solves the task
by itself. That is precisely why a good IMDb score proves nothing about the
attention map — and why `reverse` is the gate.

`verify.py` additionally asserts that reverse **fails** without positional
encoding (measured: 100% with, 22.6% without), which turns the
permutation-equivariance argument from a claim in the report into a fact.

---

## Repository layout

```
src/attn/
  functional.py   pure tensor maths — no nn.Module, ports to NumPy
  modules.py      SingleHeadAttention, MultiHeadAttention, encoder, classifier
  data.py         IMDb pipeline, vocabulary, synthetic tasks
  train.py        training loops for IMDb and synthetic
  bench.py        Task 5 benchmark: timing, memory, backend detection
  viz.py          heatmaps, per-head grids, rollout, ablation bars
  utils.py        seeding, config, run metadata
tests/            the ten-test suite, CSV leakage guards, data-loading guards
scripts/          verify, train_imdb, run_ablations, benchmark, baseline,
                  gradient_norms, export_attention, probe_kernels,
                  padding_invariance, summarize_results
configs/          one YAML per experimental arm
results/          one JSON per run, committed — tables are generated from these
                  (summary.md is the generated digest)
```

`functional.py` deliberately has no `nn.Module` dependency, so it ports
directly to a NumPy backend for a from-scratch ML library.

---

## Task mapping

| Task | Where |
| --- | --- |
| **T1** Single-head attention, shapes, heatmap | `modules.SingleHeadAttention`, `viz.plot_attention_heatmap` |
| **T2** Multi-head, positional encoding, 2-layer encoder | `modules.MultiHeadAttention`, `PositionalEncoding`, `TransformerEncoder` |
| **T3** PyTorch source analysis | `docs/task3_report.md`, plus `scripts/gradient_norms.py` for evidence |
| **T4** Ablations: heads, PE, padding | `scripts/run_ablations.py`, `configs/` |
| **T5** Benchmark vs native | `scripts/benchmark.py`, `attn/bench.py` |

The full version of this table — every individual requirement in the brief, the
file that answers it, and its current status — is in
[`docs/course_brief.md` §6](docs/course_brief.md#6-requirement--deliverable-traceability).

---

## Expected results

**IMDb accuracy.** A 2-layer, `d_model=128` model trained from random
embeddings should reach **83–88%**.

| Reading | Meaning |
| --- | --- |
| 83–88% | Expected band |
| < 80% | Likely a bug: pad mask, pooling mask, `batch_first`, or truncation |
| exactly 50% | Constant predictions |
| > 89% | Check for test leakage |

The TF-IDF baseline reaches roughly 88–90% and **will probably beat this
model**. That is the correct outcome for a from-scratch 2-layer Transformer on
25k reviews with no pretraining. Published reference points: 88.89% for bag of
words (Maas et al. 2011), 91.22% for NBSVM bigrams (Wang & Manning 2012), 94%+
for fine-tuned BERT.

**Ablations.** At ~85% accuracy on 25,000 test examples the binomial standard
error is about 0.23 points, so a 95% interval spans roughly **±0.44 points**.
Differences smaller than that are noise. Expect the head-count and
learned-vs-sinusoidal arms to land inside it; the padding arm is the one with a
clearly visible effect.

**Benchmark.** Parameter counts identical, accuracy indistinguishable, `custom`
close to `torch_weights`, and `torch_fast` pulling away as sequence length
grows. `custom` may run out of memory at `L=1024` where `torch_fast` does not —
that is a result, not a failure. A small gap at `L=256` on a T4 is also correct:
at short lengths GEMMs and Python overhead dominate, and FlashAttention is gated
to newer architectures than the T4 (sm75) or P100 (sm60) anyway.

---

## Reproducibility

Every run writes a JSON to `results/` carrying the config, the seed, the git
SHA, the PyTorch and CUDA versions, the GPU name and compute capability, and
the TF32 and cuDNN flags. Tables in the report are generated from those files,
never typed by hand.

For the benchmark specifically: run **every arm in one session on one device**.
Mixing T4 and P100 numbers makes the table meaningless, and the saved metadata
is what lets you prove you did not.

---

## Version sensitivity

Claims about PyTorch internals — fast-path conditions, SDPA backend gating,
fully-masked-row behaviour — have shifted across the 2.x line. Verify against
your installed version rather than quoting documentation:

```python
import inspect, torch.nn.functional as F
print(inspect.getsource(F.multi_head_attention_forward))
```

`scripts/benchmark.py` probes backend availability at runtime and records what
it finds, so the saved results state which kernel actually ran.

---

## References

Vaswani et al. (2017), *Attention Is All You Need* · Xiong et al. (2020), *On
Layer Normalization in the Transformer Architecture* · Liu et al. (2020),
*Understanding the Difficulty of Training Transformers* · Su et al. (2021),
*RoFormer* · Press et al. (2022), *Train Short, Test Long (ALiBi)* · Michel,
Levy & Neubig (2019), *Are Sixteen Heads Really Better than One?* · Voita et al.
(2019), *Analyzing Multi-Head Self-Attention* · Bhojanapalli et al. (2020),
*Low-Rank Bottleneck in Multi-head Attention Models* · Dao et al. (2022),
*FlashAttention* · Jain & Wallace (2019), *Attention is not Explanation* ·
Wiegreffe & Pinter (2019), *Attention is not not Explanation* · Abnar & Zuidema
(2020), *Quantifying Attention Flow* · Maas et al. (2011), *Learning Word
Vectors for Sentiment Analysis*.
