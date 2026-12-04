# Course Brief — Principles of Machine Intelligence (M.Tech)

> **Provenance.** This is a faithful transcription of the course handout
> `mtech_pmi_course_projects.md` (Project 3 appears on pages 7–8 of 14). It is
> committed here so that every requirement being graded is readable alongside
> the code that satisfies it, and so that nothing in this repository has to be
> taken on trust about what was actually asked for. The requirement wording
> below is the course's, not ours; §6 maps each requirement to the artifact in
> this repository that answers it.

---

## 1. Project structure

> To build deep architectural intuition before taking advanced specialization
> courses (Computer Vision, Natural Language Processing, Speech Processing,
> Reinforcement Learning), students must understand how core artificial
> intelligence primitives function.

Each project follows a **5-Task Workflow**:

| # | Task | Mode |
| --- | --- | --- |
| 1 | **Data Pipeline & Preprocessing** — step-by-step dataset setup, inspection, and pipeline construction. | Guided |
| 2 | **Custom Model Implementation** — building core neural network components from scratch using PyTorch `nn.Module` without high-level abstraction wrappers. | Guided |
| 3 | **Open-Source Model Architectural Breakdown** — writing an in-depth technical report analyzing the mathematical principles, layer mechanics, and pretraining objectives of a state-of-the-art open-source baseline. | Independent theory |
| 4 | **Architectural Experiments & Ablations** — modifying custom model hyper-parameters, layer topologies, or training routines to analyze performance tradeoffs. | Semi-independent |
| 5 | **Baseline Benchmarking & Error Analysis** — benchmarking the custom model against the open-source baseline across accuracy, latency, and memory footprint, followed by empirical error analysis. | Independent |

Students select **any one project** as their course project. This repository is
**Project 3: Attention Mechanics — Custom Self-Attention Encoder**.

## 2. Deliverables

> The Project Presentations, Report, Codebase on Github, Github.io demo page,
> visualizations.

## 3. Project readiness testing framework

> The students are expected to develop the required skills necessary to do the
> project while doing their project. They will be tested on this as part of
> their project assessment. For this, the students will do the following:

- Solve **10 easy and 10 medium** level problems on LeetCode in Python — **5 marks**
- Task 3 of all projects is theory related to the reference models being used in
  the projects, and practical implementation of these models in code. The
  students will be tested on these reference models towards the end of the
  course as part of the project assessment — **5 marks**

---

## 4. Project 3: Attention Mechanics — Custom Self-Attention Encoder

**Problem statement.** Build a scaled dot-product Multi-Head Self-Attention
(MHSA) module from scratch using pure PyTorch matrix operations, construct a
mini-Transformer encoder, and compare it with PyTorch's native `nn.Transformer`
primitives.

**Dataset.** IMDb Movie Reviews *or* a synthetic sequence sorting/translation
dataset.

### Task 1 — Query, Key, Value Attention from Scratch (Guided)

- Write a custom `SingleHeadAttention` module implementing

  $$\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^{\mathsf{T}}}{\sqrt{d_k}}\right)V$$

- Verify output tensor shapes manually given a dummy input
  `(batch_size, seq_len, embed_dim)`.
- Plot a heatmap visualization of the computed attention matrix for a sample
  text input.

**Deliverables:** PyTorch code snippet, visual attention map heatmap.

### Task 2 — Multi-Head Attention & Positional Encodings (Guided)

- Expand your single-head module into a `MultiHeadAttention` class using tensor
  reshaping and chunking.
- Implement sinusoidal Positional Encodings and add them to input embeddings.
- Construct a 2-layer mini-Transformer Encoder stack with Layer Normalization
  and Residual connections.

**Deliverables:** Architecture diagram / block summary, training loss curve on
classification task.

### Task 3 — Open-Source Model Architectural Breakdown (Independent Theory)

Analyze the official PyTorch implementation of `nn.TransformerEncoder` /
`nn.MultiheadAttention`. Write an architectural report detailing:

- How multi-head attention splits linear projections into $H \times D_k$ tensor
  dimensions **without** using python loops.
- Pre-Layer Normalization (Pre-LN) vs. Post-Layer Normalization (Post-LN) and
  their impact on gradient propagation stability.
- The mathematical function of Positional Encoding and why Transformers require
  explicit position injection unlike RNNs.

**Deliverables:** Technical breakdown report explaining tensor reshaping math
and normalization variations.

### Task 4 — Architectural Experiments (Semi-Independent)

Test **at least two** modifications to your self-attention implementation:

- Compare learned positional embeddings vs. fixed sinusoidal positional
  encodings.
- Vary the number of attention heads ($h = 2, 4, 8$) while keeping total
  $d_{model}$ constant.
- Mask out padding tokens manually in the softmax computation.

**Deliverables:** Table showing training loss curves and classification accuracy
across head variations.

### Task 5 — Benchmark Against Official PyTorch Modules (Independent)

Replace your custom attention block with PyTorch's built-in
`nn.MultiheadAttention`. Compare both models on:

- Memory allocation (peak GPU VRAM usage)
- Execution time per training iteration
- Final test performance

**Deliverables:** Performance benchmark table, summary report explaining
performance differences.

---

## 5. How this repository reads the brief

Three places where the brief leaves a choice, and what was chosen:

1. **Dataset — "IMDb *or* synthetic".** Both are implemented. The synthetic
   sequence-reversal task exists because it has a *known* correct answer, which
   makes it a correctness gate rather than a result: a model that cannot reach
   100% on reversal is broken, and no IMDb number from it would mean anything.
   IMDb is the reported classification task.
2. **"At least two modifications" in Task 4.** All three listed modifications are
   run, not two, because the padding-mask arm is what makes the head-count
   comparison trustworthy — an unmasked pool over padding is a confound that
   would sit inside every other number.
3. **"Without high-level abstraction wrappers" in Task 2.** Taken strictly: the
   attention mathematics lives in `src/attn/functional.py` as pure tensor
   operations with no `nn.Module` anywhere in the file, so the same functions
   port to a NumPy backend unchanged. `nn.Module` is used only for parameter
   bookkeeping in `src/attn/modules.py`.

## 6. Requirement → deliverable traceability

Every row is something a reviewer can run or open. Tasks 4 and 5 were run on an
NVIDIA GeForce RTX 4070 on 2026-12-04 (git `2108b09`); what is still open is
marked as such.

### Task 1

| Requirement | Where it lives | Status |
| --- | --- | --- |
| `SingleHeadAttention` with `softmax(QKᵀ/√d_k)V` | `src/attn/functional.py` (`scaled_dot_product_attention`), `src/attn/modules.py` (`SingleHeadAttention`) | ✅ |
| Shape verification on dummy `(batch, seq, embed)` | `tests/test_properties.py::test_single_head_shapes`, `::test_shapes` (parameterized over N, L, E, H) | ✅ |
| Attention heatmap on sample text | `figures/imdb_attention_layer0.png`, `figures/imdb_attention_layer1.png` — produced by `scripts/train_imdb.py` via `src/attn/viz.py` | ✅ |

### Task 2

| Requirement | Where it lives | Status |
| --- | --- | --- |
| `MultiHeadAttention` by reshaping/chunking | `src/attn/modules.py` (`MultiHeadAttention`) — `view`/`transpose` only, no per-head loop | ✅ |
| Sinusoidal positional encodings | `src/attn/functional.py` (`sinusoidal_positional_encoding`), `src/attn/modules.py` (`PositionalEncoding`) | ✅ |
| 2-layer encoder stack, LayerNorm + residuals | `src/attn/modules.py` (`EncoderLayer`, `TransformerEncoder`) — Pre-LN and Post-LN both selectable | ✅ |
| Architecture diagram | `figures/architecture.svg`, `figures/architecture.png` — `make hist` / `scripts/architecture_diagram.py` | ✅ |
| Block summary | `docs/block_summary.txt` (torchinfo per-layer table) | ✅ |
| Training loss curve | `figures/loss_imdb_base.png` | ✅ |

### Task 3

| Requirement | Where it lives | Status |
| --- | --- | --- |
| H × D_k split without python loops | `docs/task3_report.md` §2 — includes the measured `data_ptr` sharing proof | ✅ |
| Pre-LN vs Post-LN gradient stability | `docs/task3_report.md` §3 + `scripts/gradient_norms.py` (measured, including where our numbers *fail* to replicate Xiong et al.'s depth-concentration claim) | ✅ |
| Positional encoding math, why not RNN | `docs/task3_report.md` §4 — permutation-equivariance proof + the rotation property, both tested in `tests/test_properties.py` | ✅ |
| Every PyTorch claim verified, not quoted | `scripts/verify_pytorch_claims.py` — **20/20 pass** on CPU, **22/22** on an RTX 4070, PyTorch 2.15.0 | ✅ |
| SDPA backend availability table | `docs/task3_report.md` §6.1 (admitted backends) and §6.2 (which kernel each arm actually launched, from `scripts/probe_kernels.py`) | ✅ |

### Task 4

| Requirement | Where it lives | Status |
| --- | --- | --- |
| Learned vs sinusoidal PE | `docs/final_report.md` §5.2 — 5 seeds per arm, plus a no-PE arm; `configs/pe_*.yaml` | ✅ |
| Heads h = 2, 4, 8 at constant d_model | `docs/final_report.md` §5.3 — accuracy table, per-epoch loss table, `figures/loss_heads.png` | ✅ |
| Manual padding mask in softmax | `docs/final_report.md` §5.4 — four-arm ablation plus padding invariance on trained models (`scripts/padding_invariance.py`) | ✅ |
| Results table | `docs/final_report.md` §5, generated by `scripts/summarize_results.py` into `results/summary.md`; `figures/ablation_*.png` | ✅ |
| Runner | `make ablations` / `scripts/run_ablations.py` (resumable), or `notebooks/finish_tasks_4_and_5.ipynb` | ✅ |

### Task 5

| Requirement | Where it lives | Status |
| --- | --- | --- |
| Swap in `nn.MultiheadAttention` | `src/attn/modules.py` — `attn_impl` ∈ {`custom`, `torch_weights`, `torch_fast`}; weight transfer in `copy_weights_to_torch_mha` | ✅ |
| Numerical equivalence of the swap | `tests/test_equivalence.py` — max abs diff **8.9 × 10⁻⁸** | ✅ |
| Peak GPU VRAM | `docs/benchmark_report.md` §3, §3.5 (`max_memory_allocated`, not `nvidia-smi`); `figures/scaling.png` | ✅ |
| Time per training iteration | `docs/benchmark_report.md` §3.1–3.3 — CUDA events, 10 warmup, 100 measured, median + IQR | ✅ |
| Final test performance | `docs/benchmark_report.md` §3.4 — each implementation trained on IMDb, 5 seeds (`configs/impl_*.yaml`) | ✅ |
| Summary report explaining the differences | `docs/benchmark_report.md` §4, with profiler evidence (`results/kernels.json`) | ✅ |
| Runner | `make bench` / `scripts/benchmark.py`, or the notebook above | ✅ |

### Course-level deliverables

| Deliverable | Where it lives | Status |
| --- | --- | --- |
| Codebase on GitHub | this repository | ✅ |
| Report | `docs/final_report.md` (all 5 tasks), `docs/task3_report.md`, `docs/benchmark_report.md` | ✅ |
| Github.io demo page | `docs/index.html` + `docs/data/attention.json` | ✅ |
| Visualizations | `figures/` — 15 figures, tracked deliberately (see `.gitignore`) | ✅ |
| Presentations | Review 1 and Review 2 decks — links in `README.md` | ⚠️ Review 3 pending |
| 10 easy + 10 medium LeetCode (Python) | outside this repository | ⏳ |
| Task 3 viva on reference models | `docs/task3_report.md` is the study text | ✅ |

**Reproduce the whole repository state** with `make verify` (the gate: equivalence
+ properties + synthetic reversal). Nothing downstream should be believed until
it prints PASS.
