# Attention Mechanics — Step-wise Action Plan

Project 3, Principles of Machine Intelligence · M.Tech AI/ML

Nov 4, 2026 · @Ken

> **Provenance.** Exported from the live planning document
> (<https://claude.ai/artifact/7XytNtDgAvK6ZgTwt36Jzd>), which remains the
> editable copy. This file is a point-in-time snapshot committed so the plan
> travels with the repository; the checkboxes below are the plan as written at
> the start of the project, not a live status board. For current status see
> [`course_brief.md` §6](course_brief.md#6-requirement--deliverable-traceability).

## How to use this plan

Each phase ends in a gate: a check that either passes or does not. Work the gates rather than the calendar, because slippage inside a week is recoverable and a broken foundation is not.

> *A phase-dependency diagram sits here in the live document (4 stages, 1 gate,
> 2 parallel tracks). It does not survive export to markdown — see the link in
> the provenance note above.*

Phases 0 to 3 build the model, Phase 4 proves it correct, and only then do Phases 6 to 8 measure anything.

### The one rule worth keeping

Do not start Phase 6 until Phase 4 passes. An ablation on an unverified model measures bugs rather than effects, and you will not be able to tell which from the numbers.

### When a week slips

Protect Phase 4 and Phase 8 first — they carry what distinguishes this submission. Cut in this order:

1. The live ONNX demo: ship precomputed JSON instead, which satisfies the deliverable fully
2. The deep-stack normalisation experiment in Phase 5: the literature summary stands on its own
3. The effective-rank analysis in Phase 7
4. Sequence lengths 512 and 1024 in Phase 8: keep 128 and 256 and note the limitation

Never cut down to a single seed, and never cut the equivalence test. Those two are what make the rest mean anything.

### Review mapping

Review 1 covers problem identification, literature survey, dataset selection and formulation. Review 2 brings Tasks 1 to 3 with the verified implementation. Review 3 brings Tasks 4 and 5. Each review needs a deck, a viva and a printed document.

## Phase 0 — Repository and environment

**Week 1, days 1–2.** Build the scaffolding before any model code, because reproducibility added later is reproducibility you cannot trust.

Target layout:

```
attention-mechanics/
  configs/      base.yaml, heads_{2,4,8}.yaml, pe_{sin,learned,none}.yaml
  src/attn/
    functional.py   pure tensor math: attention, masks, positional encoding
    modules.py      nn.Module wrappers
    data.py         IMDb + synthetic datasets, collate_fn
    train.py        training loop
    bench.py        Task 5 benchmark suite
    viz.py          heatmaps, loss curves
  tests/          pytest suite
  results/        one JSON per run
  docs/           report sources, demo page
```

Keep `functional.py` free of any `nn.Module` dependency. It holds pure tensor math, which means it ports directly to a NumPy backend later for your own ML library.

Actions:

- [ ] Create the repo and push the skeleton with a pinned `requirements.txt`
- [ ] Write one `seed_everything(s)` helper covering `random`, `numpy`, `torch` and CUDA
- [ ] Add `generator=` and `worker_init_fn` to every DataLoader so data order is seeded too
- [ ] Log `torch.__version__`, `torch.version.cuda` and the GPU name into every results file
- [ ] Set up `pytest` and confirm an empty suite runs

Pin the PyTorch version and check it on every cloud run. Colab and Kaggle images change their installed PyTorch without notice, and the attention fast-path rules differ between 2.x releases.

**Gate:** `pytest` runs, the repo is pushed, and two consecutive runs of a dummy training script produce byte-identical loss values.

## Phase 1 — Data pipeline

**Week 1, days 2–4.** Start here: `torchtext` is discontinued and its repository was archived in September 2025, so every tutorial using `torchtext.datasets.IMDB` or `build_vocab_from_iterator` is a dead end.

Use Hugging Face `datasets` instead:

```python
from datasets import load_dataset
ds = load_dataset("stanfordnlp/imdb")   # pin revision=
```

Splits are 25,000 train, 25,000 test and 50,000 unsupervised, balanced across both labels. Carve a validation set out of train (22,500 / 2,500, fixed seed) and never tune on test.

### Tokenisation

Lowercase, strip the `<br />` tags that litter this dataset, split on a simple regex, then build the vocabulary with `collections.Counter` over the **training split only**. Minimum frequency 2–5, capped around 25,000 types, with `<pad>` at index 0 and `<unk>` at index 1.

This keeps the project genuinely from scratch and gives readable word-level attention heatmaps. A subword tokeniser would also work but makes the heatmaps harder to interpret, which costs you later.

### Lengths and padding

Plot the token length histogram before choosing a cutoff, and report what fraction you truncate. The average review runs around 231 words and the long tail extends well past 700 tokens.

Truncate at 256 using head-plus-tail (first 128 and last 128), which outperforms head-only on this dataset. Write a `collate_fn` that pads dynamically per batch and returns `input_ids`, `pad_mask` (True = pad) and `labels`.

Actions:

- [ ] Load IMDb, print split sizes and label balance
- [ ] Build and save the vocabulary; record its size
- [ ] Plot and save the length histogram with the 256 and 512 cutoffs marked
- [ ] Implement `collate_fn` with right-padding and a boolean pad mask
- [ ] Build the synthetic copy / reverse / sort generators in the same module
- [ ] Train a TF-IDF plus logistic regression baseline and record its accuracy

The classical baseline takes about ten minutes and will probably reach 88–90%. You want that number early, because it calibrates everything that follows.

**Gate:** histogram plotted, truncation fraction recorded, baseline accuracy in `results/`.

## Phase 2 — Task 1: single-head attention

**Week 1, days 5–7.** Implement `SingleHeadAttention` as an `nn.Module` with three `nn.Linear(embed_dim, embed_dim)` projections and nothing else.

The forward pass, with shapes at every step:

| Step | Operation | Output shape |
| --- | --- | --- |
| 1 | input `x` | `(N, L, E)` |
| 2 | `Q, K, V = Wq(x), Wk(x), Wv(x)` | `(N, L, E)` each |
| 3 | `scores = Q @ K.transpose(-2, -1)` | `(N, L, L)` |
| 4 | `scores = scores / math.sqrt(d_k)` | `(N, L, L)` |
| 5 | apply mask with `masked_fill` | `(N, L, L)` |
| 6 | `attn = scores.softmax(dim=-1)` | `(N, L, L)` |
| 7 | `out = attn @ V` | `(N, L, E)` |

Return both `out` and `attn`. You need the weights for the heatmap deliverable, and later you will deliberately turn that return off to study its cost.

### Masking, done correctly from the start

Use `torch.finfo(scores.dtype).min` rather than `-1e9`. Under fp16, `-1e9` exceeds the maximum representable value of 65,504 and the call fails or overflows. Getting this right now saves a confusing debugging session in Week 5.

Compute the softmax in fp32 even when the rest runs in half precision, then zero any row that was fully masked. An all-masked row produces 0/0 and yields NaN.

### Deliverables

- [ ] `SingleHeadAttention` module with docstrings giving shapes
- [ ] A shape-verification script asserting every row of the table above
- [ ] Assertion that attention rows sum to 1 within tolerance
- [ ] Heatmap of the attention matrix for one real review, 20–40 tokens, with token labels on both axes

Plot the heatmap **before and after training**. An untrained model gives a near-uniform map; the contrast is one of the strongest visuals in the whole project and costs you nothing extra.

**Gate:** shapes assert clean, rows sum to 1, and both heatmaps are saved.

## Phase 3 — Task 2: multi-head, position encoding, encoder

**Week 2, days 1–4.** The brief is explicit that head splitting must use tensor reshaping, not a Python loop over heads. Heads become an extra batch dimension, so all of them run as one batched matrix multiply.

The reshape chain, batch-first throughout:

| Step | Operation | Shape | Cost |
| --- | --- | --- | --- |
| 1 | `x` | `(N, L, E)` | — |
| 2 | `.view(N, L, H, d_k)` | `(N, L, H, d_k)` | metadata only |
| 3 | `.transpose(1, 2)` | `(N, H, L, d_k)` | stride swap, no copy |
| 4 | `Q @ K.transpose(-2,-1) / sqrt(d_k)` | `(N, H, L, L)` | batched GEMM |
| 5 | `softmax(-1) @ V` | `(N, H, L, d_k)` | batched GEMM |
| 6 | `.transpose(1, 2).contiguous()` | `(N, L, H, d_k)` | the one real copy |
| 7 | `.view(N, L, E)` then `out_proj` | `(N, L, E)` | one GEMM |

Step 6 needs `.contiguous()` because after the transpose, L and H are no longer adjacent in memory, so no single stride describes the merged E axis and `.view()` raises.

The mask broadcasts to `(N, 1, 1, L)` so it applies across all heads without being materialised per head.

### Positional encoding

```python
div_term = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
```

Register it as a buffer, not a parameter, so it moves with `.to(device)` but is not optimised. Decide explicitly whether you scale embeddings by `sqrt(d_model)` before adding, and state that choice in the report.

Build the learned variant at the same time as an `nn.Embedding(max_len, d_model)`. Make the choice a constructor flag so the Task 4 ablation runs on identical code.

### Encoder block

```
x = x + Dropout(MHSA(LN(x), mask))
x = x + Dropout(FFN(LN(x)))
```

Feed-forward is `d_model → 4 * d_model → d_model` with GELU. Put normalisation placement behind a `norm_first` flag so pre-norm and post-norm are one argument apart.

Pool with a **masked** mean: `(h * m).sum(1) / m.sum(1)`. A plain `h.mean(1)` averages in the padding vectors and makes a review's representation depend on its batch-mates.

Actions:

- [ ] `MultiHeadAttention` with per-head weights returnable for visualisation
- [ ] Sinusoidal and learned position encodings behind one flag
- [ ] `EncoderLayer` with a `norm_first` flag, and a 2-layer stack
- [ ] Masked mean pooling and a linear classification head
- [ ] `torchinfo.summary(...)` output saved as the block-summary deliverable
- [ ] Architecture diagram drawn in draw.io or Excalidraw

**Gate:** the model runs end to end on one batch and overfits 32 examples to near-zero loss in under 200 steps.

## Phase 4 — The correctness gate

**Week 2, days 5–7. Nothing downstream starts until this passes.** Ablations and benchmarks on an unverified model measure bugs, not effects.

### The equivalence test

PyTorch packs the three projections into one `in_proj_weight` of shape `(3E, E)`, ordered Q, K, V. Both use `(out, in)` layout, so the mapping is a concatenation:

```python
with torch.no_grad():
    mha.in_proj_weight.copy_(torch.cat([Wq.weight, Wk.weight, Wv.weight], 0))
    mha.in_proj_bias.copy_(torch.cat([Wq.bias, Wk.bias, Wv.bias], 0))
    mha.out_proj.weight.copy_(Wo.weight)
    mha.out_proj.bias.copy_(Wo.bias)
```

Then assert `torch.allclose(mine, theirs, atol=1e-6, rtol=1e-5)` in fp32 on the same input.

Three conditions must hold or the comparison is invalid: dropout set to 0 and both modules in `.eval()`; `batch_first` matching on both sides; and your head split using contiguous chunks, so head *h* owns features `[h*d_k, (h+1)*d_k)`.

When comparing attention weights, pass `average_attn_weights=False`. The default averages over heads, which silently hides per-head structure and will make a correct implementation look wrong.

### The full test suite

| # | Test | Why it matters |
| --- | --- | --- |
| 1 | Equivalence to PyTorch, fp32 | Proves identical mathematical function |
| 2 | Shapes, including `L=1`, `B=1`, `H=1` | Catches broadcast errors |
| 3 | Attention rows sum to 1 | Softmax applied on the right axis |
| 4 | Masked keys receive exactly 0.0 | Mask is applied before softmax |
| 5 | Fully masked row gives zeros, not NaN | The 0/0 case is handled |
| 6 | Causal: perturbing token *j* leaves *i* < *j* unchanged | Mask orientation is correct |
| 7 | Permutation equivariance without PE | The proposition in the report holds |
| 8 | Padding invariance | Batch-mate lengths do not change outputs |
| 9 | `gradcheck` in float64 | Backward pass is correct |
| 10 | Parameter count equals PyTorch's | The benchmark compares equal models |

Test 8 is the most convincing single number in the project: one review evaluated alone, then inside a batch padded to 512, must give logits agreeing to about 1e-6.

### The synthetic harness

Train on copy, reverse and sort over a vocabulary of 10–20 symbols with sequences of 10–20 tokens. Each trains in about a minute on CPU and should reach essentially 100%.

The attention map is a known oracle: diagonal for copy, anti-diagonal for reverse, a permutation for sort. Reverse is unsolvable without position encoding, which makes it the decisive test for that component.

**Gate:** all ten tests green, reverse above 99%, parameter counts equal. Only then does Phase 6 begin.

## Phase 5 — Task 3: source-level analysis

**Weeks 2–6, running in parallel.** This is reading and writing, not compute, so it never competes for a GPU slot. It also carries the 5-mark viva, so treat it as a first-class deliverable.

Read the actual source on your installed version rather than quoting blog posts:

```python
import inspect, torch.nn.functional as F
print(inspect.getsource(F.multi_head_attention_forward))
```

The three files that matter are `torch/nn/modules/activation.py` (the module), `torch/nn/functional.py` (the forward), and `torch/nn/modules/transformer.py` (the encoder layer).

### The three required sections

**1. Tensor reshaping without loops.** Explain `in_proj_weight` of shape `(3E, E)`, why Q/K/V are fused into one GEMM, and when PyTorch falls back to separate weights (the `_qkv_same_embed_dim` flag, used when `kdim` or `vdim` differ). Then give the reshape chain from Phase 3 with the stride reasoning for `.contiguous()`.

**2. Pre-LN against Post-LN.** Build this on Xiong et al. (ICML 2020). Their mean-field analysis shows Post-LN has large gradients near the output at initialisation with no discount for depth, while Pre-LN scales down with depth — which is why Post-LN needs learning-rate warmup and Pre-LN largely does not.

Give the residual-variance argument: in Pre-LN each branch adds order-1 variance so the identity path carries gradients unattenuated, while Post-LN places a LayerNorm Jacobian on the gradient path at every layer. Cite DeepNorm and Admin as the follow-up work.

**3. Positional encoding.** State permutation equivariance as a proposition with its proof sketch, then the sinusoidal formula and the rotation property `PE(p+k) = M_k PE(p)`. Note honestly that extrapolation was a hypothesis in the original paper and later work found degradation past the trained length.

### Worth including for credit

- The two mask arguments and their opposite boolean conventions between the module and the functional attention call
- Why `need_weights=True` forces the explicit path, and what `average_attn_weights` defaults to
- That `dim_feedforward` defaults to 2048 regardless of `d_model`, a 16-fold expansion at `d_model=128`
- The conditions under which the inference fast path is taken, and that it never applies during training

### Optional experiment that lifts this section

Two layers will not show the normalisation difference. Build a 6–12 layer stack, no warmup, large learning rate, and plot per-layer gradient norms at step 0 for both variants. That turns a literature summary into evidence.

**Gate:** report drafted by end of Week 4, with every version-sensitive claim verified against your installed PyTorch.

## Phase 6 — IMDb training and baselines

**Week 3.** Train the verified model and establish where it actually sits. Starting configuration: `d_model=128`, 4 heads, 2 layers, sequence length 256, vocabulary around 25,000, AdamW.

### What counts as a correct result

| Outcome | Reading |
| --- | --- |
| 83–88% | Expected band for a 2-layer model from random embeddings |
| Below 80% | Likely a bug: missing pad mask, unmasked pooling, `batch_first` confusion, or truncation too short |
| Exactly 50% | Constant predictions — check the loss and label balance |
| Above 89% | Check for test leakage before celebrating |

For context: bag-of-words approaches reported 88.89% in the original IMDb paper, NBSVM with bigrams reached 91.22%, and fine-tuned BERT exceeds 94%.

Your TF-IDF baseline will probably beat your Transformer. That is the correct result for this setting and reporting it honestly reads as maturity, not weakness.

### Actions

- [ ] Train to convergence with a fixed epoch budget and record the loss curve
- [ ] Save the training-loss-curve figure as the Task 2 deliverable
- [ ] Produce attention heatmaps before and after training, per-head and head-averaged
- [ ] Implement attention rollout across the two layers, roughly five lines
- [ ] Record accuracy, parameter count and wall-clock time into `results/`

### What to look for in the heatmaps

Watch for attention sinks — heads dumping most of their mass on the first token or on punctuation. This is a well-documented phenomenon and spotting it in your own model is worth noting in the report.

Plot per-head maps, not just the average. Averaging over heads hides exactly the specialisation that Voita et al. describe, and the contrast between a specialised head and a diffuse one is a good figure.

When you discuss these maps, frame them as a picture of the computation rather than as evidence of what the model attends to. The Jain and Wallace / Wiegreffe and Pinter exchange is the citation.

**Gate:** accuracy inside the target band, loss curve and both heatmap sets saved.

## Phase 7 — Task 4: ablations

**Week 4.** The brief asks for at least two modifications. Run three, and run them properly — five seeds per arm, reported as mean and standard deviation.

### The noise floor, computed first

At around 85% accuracy on 25,000 test examples, the binomial standard error is about 0.23 percentage points, so a 95% interval spans roughly ±0.44 points. Any single-seed difference smaller than that is noise.

This number governs the whole phase. Use paired seeds across arms and analyse per-seed differences rather than comparing two independent means.

### Arm 1 — head count at constant `d_model`

Run `h = 2, 4, 8` with `d_k = d_model / h`. Parameter counts stay identical, so any difference is inductive bias rather than capacity. State that explicitly in the report.

Expect differences within half a point, possibly inside the noise. The literature predicts this: Michel et al. showed many heads are prunable, and Bhojanapalli et al. gave the mechanism — attention logits have rank at most `d_k`, so at `d_model=128` with 8 heads, `d_k=16` against a 256-token sequence is a genuine low-rank bottleneck.

For extra credit, measure the effective rank of per-head pre-softmax logits (entropy of normalised singular values) across the three settings.

### Arm 2 — learned against sinusoidal position encoding

Add a third arm with no position encoding at all. Expect a null result on sentiment, because sentiment is largely order-insensitive.

Report the null properly: *"Δ = +0.12 ± 0.31 points, paired over 5 seeds; the 95% interval includes zero."* Then strengthen it by running the same three arms on the synthetic reverse task, where the no-PE arm should fail completely. That contrast is the real finding.

Also train at 256 and evaluate at 512 to test the extrapolation claim rather than repeating it.

### Arm 3 — padding mask, the centrepiece

Four arms crossing two independent choices:

| Arm | Attention mask | Pooling | Expected |
| --- | --- | --- | --- |
| A | yes | masked mean | best |
| B | no | masked mean | degraded |
| C | yes | plain mean | degraded (the common bug) |
| D | no | plain mean | worst |

This is the one ablation with a clearly visible effect, so make it the headline. Pair it with heatmaps showing attention mass flowing onto `<pad>` columns in arm B.

Add the padding-invariance check as a reported number: one review scored alone against the same review in a batch padded to 512, agreeing to 1e-6 in arm A and visibly diverging in arms C and D.

**Gate:** every arm reported with error bars, no single-seed claims anywhere.

## Phase 8 — Task 5: benchmarking

**Week 5.** Most submissions produce silently wrong numbers here. The methodology is the deliverable as much as the table.

### Three arms, not two

Benchmarking the native module only in its default configuration conflates two separate effects. Split them:

| Arm | Configuration | What it isolates |
| --- | --- | --- |
| 1 | Your custom module | Baseline |
| 2 | `nn.MultiheadAttention`, `need_weights=True` | Library quality at equal algorithm |
| 3 | `nn.MultiheadAttention`, `need_weights=False` | Kernel dispatch to fused attention |

Sweep sequence length over 128, 256, 512 and 1024, in fp32 and fp16 autocast. Arm 2 should sit close to arm 1; the large gap belongs to arm 3 and should widen with length.

### Timing, correctly

CUDA is asynchronous, so `time.time()` around GPU operations measures kernel launch, not execution. Use `torch.cuda.synchronize()` or CUDA events with `enable_timing=True`.

Run 10–20 warmup iterations before measuring, to absorb CUDA context creation, cuBLAS workspace allocation and autotuning. Then take at least 100 measured iterations and report **median and interquartile range**, not the mean.

`torch.utils.benchmark.Timer` handles warmup and synchronisation for you and `Compare` renders the cross-product table. Use it for block-level measurements and CUDA events for full training steps.

### Memory, correctly

```python
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
# ... run N steps ...
peak = torch.cuda.max_memory_allocated()
```

Report `max_memory_allocated()` (actual tensor bytes) and separately `max_memory_reserved()` (allocator pool). Do **not** report `nvidia-smi`, which over-reports by including the CUDA context and cached-but-free blocks.

The arithmetic worth putting in the report: one fp32 attention probability tensor at batch 32, 8 heads, length 256 is 64 MiB per layer, and autograd saves two to three times that. At length 1024 it is 1 GiB per layer per saved tensor, so arm 1 should run out of memory on a 16 GB card well before arm 3.

### Confounders to control

- [ ] Same seed and deterministic flags across arms
- [ ] Identical parameter counts (assert it — watch the `dim_feedforward=2048` default)
- [ ] Same dtype and autocast setting
- [ ] Fixed batch size and sequence length, no bucketing, batches pre-moved to GPU
- [ ] `train()` for training steps, `eval()` plus `inference_mode()` for inference, reported separately
- [ ] Record `torch.backends.cuda.matmul.allow_tf32`, `cudnn.benchmark` and whether `torch.compile` is on
- [ ] Remove any forward hooks before benchmarking — they disable the fast path

### Record which kernel actually ran

Confirm the backend with `torch.nn.attention.sdpa_kernel`. Forcing a single ineligible backend raises an error, which is itself the proof of which path was taken.

Expect FlashAttention to be unavailable on free-tier GPUs — it is gated to newer architectures than the T4 (sm75) or P100 (sm60). The memory-efficient backend still demonstrates the scaling argument. Record the GPU name and compute capability in every results file.

### GPU access

| Platform | GPU | Session | Notes |
| --- | --- | --- | --- |
| Kaggle | P100 16 GB or 2×T4 16 GB each | 12 h | Most predictable; weekly quota around 30 h |
| Colab free | Usually T4, \~15 GB usable | Up to 12 h | Resources not guaranteed; checkpoint often |
| Colab Pro | T4 / L4 / A100 | Compute units | The cheapest route to testing the flash backend |

Develop and run the test suite on CPU locally — 32 GB RAM is ample and the float64 `gradcheck` tests run on CPU anyway. Run **all** benchmark arms in one session on one GPU type; mixing T4 and P100 numbers makes the table meaningless.

**Gate:** every row carries its dispatched backend, GPU name and PyTorch version.

## Phase 9 — Demo page, reports and submission

**Week 6.** The course brief lists five deliverables: presentations, report, GitHub codebase, a github.io demo page, and visualisations.

### The demo page

You already run `Yassharth/ml_model_visualizer` on GitHub Pages, which visualises weight updates epoch by epoch. Add an attention page to it rather than starting a new site — it extends the same learning-tool theme and the examiner sees one coherent body of work.

Two routes, in order of effort:

| Route | Payload | Effort | What the viewer can do |
| --- | --- | --- | --- |
| Precomputed JSON plus D3 or Plotly | \~100–150 KB per review | Low | Pick layer and head, slide through epochs, hover tokens |
| ONNX export plus onnxruntime-web | \~3–12 MB depending on quantisation | Medium | Type any review and see live attention |

**Build the first route first.** Export 20 curated reviews at 40 tokens, two layers, all heads, at epochs 0, 1, 5 and final. It satisfies the deliverable completely and you can attempt the live version only if Week 6 has slack.

If you do attempt ONNX, export your *custom* module — the native encoder never returns attention weights — with dynamic sequence axes, and port the regex tokeniser to JavaScript. Verify JS against Python outputs on five reviews before publishing.

Worth studying: **BertViz** (Apache-2.0, renders attention as weighted lines between token columns and accepts non-HuggingFace tensors) and **Transformer Explainer** (MIT, Georgia Tech — runs GPT-2 in-browser via ONNX Runtime Web, the reference architecture for route 2).

### Reports

Two documents: the Task 3 architectural breakdown and the Task 5 benchmark summary. Structure the main report as problem, notation, shape-trace table, internals, normalisation theory, position encoding, experiments, threats to validity, reproducibility statement.

Put methodology before results in the experiments section. A benchmark table whose method is explained afterwards invites the question of whether the method was chosen to fit the numbers.

### Actions

- [ ] Export attention JSON and build the viewer page
- [ ] Deploy to GitHub Pages and confirm it loads on mobile
- [ ] Finish the Task 3 report and the benchmark summary
- [ ] Build the Review 3 deck from the figures already generated
- [ ] Write the README with exact reproduction commands
- [ ] Tag a release commit matching the reported numbers

**Gate:** a fresh clone reproduces the headline accuracy using only the README.

## Parallel track — LeetCode and viva

Ten marks sit outside the five tasks: 5 for twenty LeetCode problems in Python, 5 for being tested on the reference model. Both are easy to leave until too late.

### LeetCode — roughly 1.5 problems a day over two weeks

**Easy (10):** 1 Two Sum · 20 Valid Parentheses · 121 Best Time to Buy and Sell Stock · 217 Contains Duplicate · 242 Valid Anagram · 704 Binary Search · 206 Reverse Linked List · 21 Merge Two Sorted Lists · 226 Invert Binary Tree · 104 Maximum Depth of Binary Tree

**Medium (10):** 3 Longest Substring Without Repeating Characters · 49 Group Anagrams · 347 Top K Frequent Elements · 238 Product of Array Except Self · 15 3Sum · 48 Rotate Image · 56 Merge Intervals · 200 Number of Islands · 207 Course Schedule · 146 LRU Cache

Several of these are not arbitrary. 347 is literally vocabulary truncation. 238's prefix and suffix scans are the pattern behind online softmax. 207's topological sort is how autograd orders the backward pass. 146 is the caching allocator.

Solve each twice, a week apart, without notes, writing down the complexity and the pattern name each time.

### Viva questions, with the answers you should have cold

1. **Why √d\_k and not d\_k?** The dot product of two independent unit-variance vectors has variance d\_k; dividing by √d\_k restores unit variance. Dividing by d\_k collapses attention toward uniform; no scaling saturates softmax, whose Jacobian `diag(p) − ppᵀ` tends to zero.
2. **What is in `in_proj_weight`?** Shape `(3E, E)`, rows `[0:E]` Q, `[E:2E]` K, `[2E:3E]` V, in `(out, in)` layout. Separate weights only when `kdim` or `vdim` differ from `embed_dim`.
3. **Why no loop over heads?** E equals H times `d_k` on the contiguous innermost axis, so `view` and `transpose` only rewrite strides. Heads become a batch dimension of a single batched GEMM.
4. **Why `.contiguous()` before the merge?** After the transpose, H and L are not adjacent in memory, so no single stride describes E and `view` raises.
5. **What breaks with `-1e9` in fp16?** It exceeds the maximum representable 65,504, so it overflows; fully masked rows then give NaN. Use `finfo(dtype).min` or `-inf` with a safe softmax in fp32.
6. **Why does `need_weights=True` slow it down?** It forces the `(N, H, L, S)` probability matrix to be materialised, blocking the fused kernels that never write it to memory.
7. **Why does Post-LN need warmup?** Xiong et al.: at initialisation Post-LN's output-side gradients are large with no depth discount, while Pre-LN's scale down with depth. Warmup keeps early updates small until the optimiser statistics settle.
8. **What is attention's memory complexity, and what does FlashAttention change?** Standard is O(L²) extra memory per head and O(L²d) FLOPs. FlashAttention tiles in SRAM with an online softmax and recomputes in backward: same FLOPs, O(L) extra memory, far fewer memory accesses, exact.
9. **Why might more heads hurt?** `d_k = E/h` shrinks and logit rank is bounded by `d_k`, so each head loses expressiveness — the low-rank bottleneck.
10. **Parameters per attention block?** `4E² + 4E`, independent of head count.

## Failure modes

Ten mistakes most likely to cost marks on this specific project, roughly in order of how often they appear.

1. **Following torchtext-era tutorials.** The library is archived. Every `torchtext.datasets.IMDB` example you find will fail to import.
2. **No equivalence test.** Without it you cannot claim the implementation is correct, only that it trains. This is the single biggest differentiator available to you.
3. **Benchmarking with the default `need_weights=True`** and concluding PyTorch is not much faster. It is the same algorithm in that configuration.
4. **Feeding `(N, L, E)` to a `batch_first=False` module.** It does not error. It attends across the batch dimension and quietly produces nonsense.
5. **Mismatched architectures in the benchmark.** PyTorch's `dim_feedforward` defaults to 2048 and dropout to 0.1 regardless of `d_model`. Assert parameter counts.
6. **`time.time()` with no synchronise or warmup**, and reporting a mean over a handful of runs rather than a median with spread.
7. **Reporting `nvidia-smi` as peak VRAM.** It includes the CUDA context and cached-but-free blocks, so it over-reports substantially.
8. **Masking attention but mean-pooling over padding.** A correct attention mask with a plain `h.mean(1)` still leaks padding into the representation.
9. **Single-seed ablations.** Differences under about 0.44 points on this test set are noise. Five seeds with error bars, or the arm says nothing.
10. **Head-averaged heatmaps over 256 tokens.** Unreadable, and averaging hides the per-head specialisation that makes the figure interesting. Plot 20–40 tokens, per head, before and after training.

Two more worth watching: `-1e9` masks under fp16 autocast, and leaving forward hooks attached during benchmarking, which disables the fast path and invalidates arm 3.

## Definition of done

Every deliverable named in the course brief, in one list.

### Task deliverables

- [ ] **T1** PyTorch code snippet for single-head attention
- [ ] **T1** Attention map heatmap on a real text input
- [ ] **T2** Architecture diagram and block summary
- [ ] **T2** Training loss curve on the classification task
- [ ] **T3** Technical breakdown report: tensor reshaping maths and normalisation variants
- [ ] **T4** Table of loss curves and accuracy across head counts
- [ ] **T4** Learned against sinusoidal position encoding comparison
- [ ] **T4** Manual padding mask in the softmax, with its ablation
- [ ] **T5** Benchmark table: peak VRAM, time per training iteration, final test performance
- [ ] **T5** Summary report explaining the performance differences

### Course-wide deliverables

- [ ] Project presentations for all three reviews
- [ ] Project report
- [ ] Codebase on GitHub
- [ ] github.io demo page
- [ ] Visualisations
- [ ] Printed project document for each review

### Assessment track

- [ ] 10 easy LeetCode problems in Python
- [ ] 10 medium LeetCode problems in Python
- [ ] Viva readiness on `nn.TransformerEncoder` and `nn.MultiheadAttention`, theory and implementation

### Quality bar beyond the brief

- [ ] Numerical equivalence to PyTorch at 1e-6
- [ ] Ten-test suite green, including `gradcheck` and padding invariance
- [ ] Synthetic reverse task above 99%
- [ ] Every ablation arm reported with error bars across five seeds
- [ ] Dispatched attention backend recorded on every benchmark row
- [ ] A fresh clone reproduces the headline number from the README alone
