# Task 3 — Architectural Breakdown of `nn.MultiheadAttention`

**Project 3, Principles of Machine Intelligence · Attention Mechanics**

---

## 0. How to read this report

Every claim here about PyTorch's behaviour was **measured**, not quoted. The
2.x line has changed fast-path conditions, backend gating and masked-row
behaviour between releases, so a report built on blog posts is a report that
may be wrong on the examiner's machine.

`scripts/verify_pytorch_claims.py` tests all twenty claims by construction or
by catching the failure they predict. Re-run it before submission:

```bash
python scripts/verify_pytorch_claims.py --markdown
```

**Measured on:** PyTorch 2.15.0+cu132, CUDA 13.2, Python 3.13 — 20/20 checks
passing on CPU, and **22/22 on an NVIDIA GeForce RTX 4070 (sm89)**, the GPU the
Task 5 benchmark ran on. On a GPU the backend section expands to one check per
SDPA backend; its results are in §6.

The three source files that matter:

| File | Contains |
| --- | --- |
| `torch/nn/modules/activation.py` | the `MultiheadAttention` module |
| `torch/nn/functional.py` | `multi_head_attention_forward`, the real forward |
| `torch/nn/modules/transformer.py` | `TransformerEncoder`, `TransformerEncoderLayer` |

Read them directly rather than trusting any secondary source:

```python
import inspect, torch.nn.functional as F
print(inspect.getsource(F.multi_head_attention_forward))
```

---

## 1. Tensor reshaping: `H × d_k` without Python loops

The brief asks specifically how multi-head attention splits linear projections
into `H × d_k` dimensions *without using Python loops*. This section answers
that.

### 1.1 The packed projection

`nn.MultiheadAttention` stores Q, K and V as a **single** parameter
`in_proj_weight` of shape `(3E, E)`:

| Rows | Projection |
| --- | --- |
| `[0 : E]` | `W_q` |
| `[E : 2E]` | `W_k` |
| `[2E : 3E]` | `W_v` |

**Measured** (`E=8`): `in_proj_weight.shape == torch.Size([24, 8])`, and
loading known weights through our own module confirms the row order — the three
diagonal blocks read back as exactly the scales we wrote into Q, K and V
respectively.

**Why fuse the three.** In self-attention Q, K and V are all projections of the
same `X`, so

```
X @ [W_q ; W_k ; W_v]^T
```

is one `(N·L, E) × (E, 3E)` GEMM instead of three `(N·L, E) × (E, E)` ones.
The FLOP count is identical. What improves is arithmetic intensity (more work
per byte fetched), kernel-launch count (one instead of three), and memory
traffic — `X` is read once rather than three times.

**When PyTorch cannot fuse.** If `kdim` or `vdim` differ from `embed_dim`, the
three matrices have different shapes and cannot be stacked. PyTorch then falls
back to separate `q_proj_weight` / `k_proj_weight` / `v_proj_weight`, flagged
by `_qkv_same_embed_dim`.

**Measured:** constructing `nn.MultiheadAttention(8, 2, kdim=12, vdim=14)` gives
`_qkv_same_embed_dim=False`, `in_proj_weight is None`, and `q_proj_weight`
present — exactly as described.

### 1.2 The reshape chain

Our implementation (`src/attn/modules.py`), batch-first throughout:

| Step | Operation | Shape | Cost |
| --- | --- | --- | --- |
| 1 | `x` | `(N, L, E)` | — |
| 2 | `.view(N, L, H, d_k)` | `(N, L, H, d_k)` | metadata only |
| 3 | `.transpose(1, 2)` | `(N, H, L, d_k)` | stride swap, no copy |
| 4 | `Q @ Kᵀ / √d_k` | `(N, H, L, L)` | batched GEMM |
| 5 | `softmax(-1) @ V` | `(N, H, L, d_k)` | batched GEMM |
| 6 | `.transpose(1,2).contiguous()` | `(N, L, H, d_k)` | **the one real copy** |
| 7 | `.view(N, L, E)` → `out_proj` | `(N, L, E)` | one GEMM |

In einsum notation, steps 4 and 5 are:

```
scores = einsum('nhld,nhsd->nhls', Q, K) / sqrt(d_k)
out    = einsum('nhls,nhsd->nhld', P, V)
```

### 1.3 Why no loop is needed — and why a loop would be slower

`E = H · d_k` on the **innermost contiguous axis**. Splitting the heads is
therefore a pure metadata rewrite: `view` and `transpose` change the
`(shape, stride)` pair and move no bytes at all.

**Measured:** after `x.view(N, L, H, d_k).transpose(1, 2)`, the result has the
**same `data_ptr()`** as `x`. Not a copy — the same memory, read differently.

Once split, heads act as an extra batch dimension, so all `H` attention
problems run as a *single* batched matrix multiply. Writing

```python
for h in range(H):          # don't
    ...
```

turns one large GEMM into `H` small ones. The FLOP count is unchanged; what
degrades is kernel-launch overhead (H launches instead of one) and arithmetic
intensity (each small GEMM re-reads its operands). On a GPU, launch overhead
alone can dominate at small `d_k`.

### 1.4 Why step 6 needs `.contiguous()`

This is the subtlest point in the section, and a standard viva question.

After attention, the output is `(N, H, L, d_k)` and contiguous. Transposing to
`(N, L, H, d_k)` leaves strides in which **L and H are no longer adjacent in
memory**. There is no single stride that describes the merged `E` axis, so
`view` *cannot* reinterpret the tensor and must refuse.

**Measured** (`N=2, L=6, E=8, H=2`):

- after `transpose(1, 2)`: `is_contiguous() == False`, `stride() == (48, 4, 8, 1)`
- `t.view(N, L, E)` raises `RuntimeError: view size is not compatible with
  input tensor's size and stride`
- `t.contiguous().view(N, L, E)` succeeds, returns a **different `data_ptr()`**
  (so it genuinely copied), and preserves values head-by-head

`.reshape()` would do the same copy silently. Being explicit documents that
this is the one place in the module where data actually moves.

### 1.5 Where the scaling is applied

PyTorch scales **q before the matmul** rather than dividing the scores
afterwards. **Measured:** `q_scaled` and `math.sqrt` both appear in
`F.multi_head_attention_forward`.

Three reasons this is the better choice:

1. It touches `L · d_k` elements instead of `L · S` — cheaper whenever `S > d_k`.
2. It keeps the GEMM's intermediate products in range, which matters in fp16
   where the largest finite value is 65504.
3. It lets `baddbmm` fuse the additive mask into the same call.

Our implementation divides the scores instead, which is mathematically
identical and more readable. The equivalence test confirms both agree to
**8.9 × 10⁻⁸** — which is itself a neat demonstration that the difference is
purely one of floating-point ordering, not of algorithm.

### 1.6 Parameter count

`4E² + 4E`: three `E × E` projections plus the output projection, all with
biases. Independent of head count.

**Measured:** at `E=8`, both our module and PyTorch's report exactly **288**
parameters. At the project's `E=128`, 66,048 per attention block.

This equality is what makes the Task 5 benchmark meaningful. If the counts
differed, the benchmark would be comparing two different-sized models.

---

## 2. Pre-LN vs Post-LN and gradient propagation

### 2.1 The two arrangements

From `TransformerEncoderLayer`:

```
Post-LN (norm_first=False):   x = LN(x + SA(x));   x = LN(x + FF(x))
Pre-LN  (norm_first=True):    x = x + SA(LN(x));   x = x + FF(LN(x))
```

The difference looks cosmetic. It is not: it decides where the LayerNorm
Jacobian sits relative to the residual path, and therefore how gradients reach
the bottom of a deep stack.

### 2.2 What Xiong et al. (ICML 2020) prove

*On Layer Normalization in the Transformer Architecture* analyses both
arrangements with mean-field theory and shows that **at initialisation**:

- **Post-LN** has large gradients near the output layer, with a magnitude that
  does not shrink with depth. Large learning rates are therefore unstable, and
  warmup is "practically helpful for avoiding this problem".
- **Pre-LN** gradients are "well-behaved at initialization". Pre-LN trained
  *without* warmup reached comparable results "while requiring significantly
  less training time and hyper-parameter tuning".

Their reported scaling for the last-layer FFN gradient norm:

| Arrangement | Gradient norm at init |
| --- | --- |
| Post-LN | `O(d √(ln d))` — **no depth discount** |
| Pre-LN | `O(d √(ln d / L))` — shrinks with depth |

> Check the notation of their Theorem 1 against the paper before quoting this
> bound in the viva.

### 2.3 The residual-variance argument

**Pre-LN.** `x_{l+1} = x_l + F_l(LN(x_l))`. Each branch adds `O(1)` variance,
so `Var(x_L) = Θ(L)`. The identity path runs from input to output unbroken, so
gradients reach the bottom unattenuated. Each later LayerNorm divides by
`√Θ(l)`, so per-layer contributions scale like `1/√l` — stable, though it does
mean later layers contribute progressively less.

**Post-LN.** `x_{l+1} = LN(x_l + F_l(x_l))`. A LayerNorm Jacobian now sits on
the gradient path at **every** layer. The product of `L` such Jacobians can
shrink bottom-layer gradients toward zero while top-layer gradients stay large
— precisely the imbalance that warmup compensates for.

### 2.4 Measured evidence — and an honest partial non-replication

At the 2 layers used for the main experiments, both variants train fine and the
difference does not appear. `scripts/gradient_norms.py` therefore builds a
12-layer stack and measures per-layer gradient norms at initialisation.

**Measured** (12 layers, `d_model=128`, 2 seeds, 2-class pooled classifier):

| Quantity | Pre-LN | Post-LN |
| --- | --- | --- |
| mean gradient norm | ~0.75 | ~1.9 |
| top/bottom ratio | 0.69 | 0.73 |

Two distinct claims, and they came apart:

**1. Magnitude — supported.** Post-LN gradients are roughly **2.4× larger at
every depth**. This directly supports the practical consequence: at the same
learning rate the Post-LN model takes a larger step, destabilises sooner, and
needs warmup to buy time for the optimiser's second-moment estimates to settle.

**2. Depth concentration — not reproduced at this scale.** Xiong et al. predict
Post-LN gradients concentrated near the *output*, i.e. a top/bottom ratio well
above Pre-LN's. Measured here the two ratios are nearly identical, 0.73 against
0.69.

**This is reported rather than omitted, and the omission would have been the
error.** Three plausible reasons the prediction does not show:

- their analysis is mean-field and assumes large `d_model`; ours is 128
- this is a 2-class pooled classifier, not a language-modelling head with a
  per-token loss
- 12 layers may still be too shallow for the asymptotic regime

A non-replication with a stated, testable explanation is better work than a
citation presented as though it had been confirmed. The configuration that
would settle it — `d_model=512`, 24 layers, per-token objective — is specified
but was not run.

### 2.5 Practical consequences in the API

`norm_first=True` **disables the nested-tensor sparsity path** in
`nn.TransformerEncoder`.

**Measured:** constructing `nn.TransformerEncoder(layer, 2,
enable_nested_tensor=True)` with a `norm_first=True` layer sets
`use_nested_tensor=False` and emits:

> `enable_nested_tensor is True, but self.use_nested_tensor is False because
> encoder_layer.norm_first was True`

So with Pre-LN, pass `enable_nested_tensor=False` explicitly or accept a
warning on every construction. Also, because the Pre-LN residual stream is
never normalised on the way out, a final `nn.LayerNorm` is needed — our
`TransformerEncoder` adds one automatically.

### 2.6 Related work

| Work | Contribution |
| --- | --- |
| Liu et al. (EMNLP 2020), **Admin** | Attributes Post-LN instability to heavy residual-branch dependency; fixes it at initialisation |
| Nguyen & Salazar (2019) | Pre-LN with ScaleNorm/FixNorm, especially for low-resource NMT |
| Wang et al. (2022), **DeepNorm** | Up-weights the residual before Post-LN; trained 1000-layer Transformers |
| Xie et al. (2023), **ResiDual** | Fuses Pre-LN and Post-LN streams to get both properties |

---

## 3. Positional encoding

### 3.1 Why position must be injected at all

The brief asks why Transformers need explicit position injection *unlike RNNs*.
The rigorous answer is a proposition.

**Proposition.** Let `f(X) = softmax(X W_q W_kᵀ Xᵀ / √d) X W_v`. For any
permutation matrix `P`:

```
f(P X) = P f(X)
```

**Proof.** `(PX) W_q W_kᵀ (PX)ᵀ = P S Pᵀ` where `S = X W_q W_kᵀ Xᵀ`. Row-wise
softmax commutes with a simultaneous row and column permutation, so
`softmax(P S Pᵀ) = P softmax(S) Pᵀ`. Then

```
f(PX) = P softmax(S) Pᵀ P X W_v = P softmax(S) X W_v = P f(X)
```

since `Pᵀ P = I`. ∎

The feed-forward block, LayerNorm and the residual connection are all
**position-wise**, so the whole encoder inherits the property. Mean pooling
then makes the classifier permutation-**invariant**.

**Consequence.** Without positional encoding this model is an expressive bag of
words — "dog bites man" and "man bites dog" are literally indistinguishable to
it. An RNN never has this problem because `h_t = φ(W h_{t-1} + U x_t)` is
order-dependent by construction; a CNN encodes relative position within its
kernel. Self-attention has neither inductive bias.

**Measured, both directions:**

- `tests/test_properties.py::test_attention_is_permutation_equivariant` asserts
  `f(PX) = P f(X)` holds to 1e-6 without positional encoding
- `test_positional_encoding_breaks_equivariance` asserts it *fails* once
  encoding is added
- The synthetic reverse task reaches **100%** with positional encoding and
  **22.6%** without — the proposition turned into a measurement

### 3.2 The sinusoidal formula

```
PE(pos, 2i)   = sin(pos · ω_i)
PE(pos, 2i+1) = cos(pos · ω_i)        where  ω_i = 10000^(−2i/d)
```

Wavelengths run geometrically from `2π` to `10000 · 2π`, giving the model
position signals at many scales simultaneously.

**The rotation property.** For each sine/cosine pair:

```
[sin ω(p+k)]   [ cos ωk   sin ωk ] [sin ωp]
[cos ω(p+k)] = [−sin ωk   cos ωk ] [cos ωp]
```

So `PE(p+k) = M_k · PE(p)` where `M_k` is block-diagonal and depends only on
the offset `k`, never on the absolute position `p`. Relative distance is thus
expressible as a fixed linear map — the model can learn to attend "three tokens
back" uniformly across the sequence.

Additionally `PE(p) · PE(p+k) = Σ_i cos(ω_i k)`, a built-in relative-distance
kernel.

**Measured:** `test_sinusoidal_pe_rotation_property` constructs `M_k` for the
first sine/cosine pair and verifies it maps `PE(p)` to `PE(p+k)` to 1e-5 at
several positions.

### 3.3 On extrapolation — be careful here

Vaswani et al. offered extrapolation only as a **hypothesis**: the encoding
"may allow the model to extrapolate to sequence lengths longer than the ones
encountered during training". Press et al. (ALiBi, ICLR 2022) later found that
sinusoidal models *degrade* beyond their training length.

The rotation property guarantees the encoding is **defined** at unseen
positions. It guarantees nothing about whether learned attention patterns
generalise there. These are different claims and the paper is routinely
misquoted as having established the second.

Our `PositionalEncoding` extends the table on the fly so train-at-256 /
evaluate-at-512 runs without error — which tests the claim rather than assuming
it.

### 3.4 Learned vs fixed

Vaswani et al. (Table 3, row E) found learned embeddings gave "nearly identical
results". BERT and GPT-2 use learned absolute embeddings (512 and 1024
positions), which hard-caps context: a learned table has no value defined past
its last row.

**Measured:** our learned variant raises a `ValueError` explaining exactly this
when asked for a position beyond its table, rather than failing silently.

Modern context worth citing in the viva:

| Scheme | Idea |
| --- | --- |
| **RoPE** (Su et al.) | Rotates q and k so `q·k` depends only on relative offset; the default in most open LLMs |
| **ALiBi** (Press et al.) | Adds a head-specific `−m·\|i−j\|` penalty to the logits; extrapolates better |

---

## 4. Masking: the parts that bite

### 4.1 Two arguments, three conventions

| Argument | Shape | `True` means |
| --- | --- | --- |
| `key_padding_mask` | `(N, S)` | **ignore** this key |
| `attn_mask` | `(L, S)` or `(N·H, L, S)` | **not allowed** to attend |
| `F.scaled_dot_product_attention`'s `attn_mask` | broadcastable | **take part** in attention |

That third row is the trap: the newer functional API **inverts** the boolean
convention relative to the module. Mixing them silently inverts the mask — the
model still trains, it just attends to exactly the wrong things.

**Measured, both:**

- `nn.MultiheadAttention` with `key_padding_mask[0, -1] = True` gives the last
  key **exactly 0.0** attention mass
- `F.scaled_dot_product_attention` with `attn_mask[..., -1] = False` produces
  output identical to physically deleting that key

### 4.2 The fully-masked row — a live, version-sensitive issue

A row in which every key is masked produces `0/0 = NaN` after the softmax.
PyTorch issues #40932 and #41508 track this, and behaviour has differed between
the math backend (which has an internal `_safe_softmax` returning zeros) and
the fast path.

**Measured on PyTorch 2.15.0: `nn.MultiheadAttention` returns NaN.**

This is not hypothetical — one NaN propagates through the loss and destroys the
entire training step. Our implementation detects fully-masked rows and returns
zeros:

```python
fully_masked = mask.all(dim=-1, keepdim=True)
attn = attn.masked_fill(fully_masked, 0.0)
```

**Measured:** our `scaled_dot_product_attention` produces no NaN and zeroes the
affected row. This is a case where the from-scratch implementation is *more
robust* than the library — worth stating plainly in the viva.

### 4.3 `-1e9` versus `finfo(dtype).min`

**Measured:** fp16's largest finite value is **65504**, and
`torch.tensor(-1e9, dtype=torch.float16)` evaluates to **`-inf`**.
`torch.finfo(torch.float16).min` is `-65504.0`.

So masking with `-1e9` under fp16 autocast overflows to `-inf`, and a
fully-masked row then yields NaN with certainty. Always use
`torch.finfo(dtype).min`.

(bf16 has fp32's exponent range, so `-1e9` *is* representable there — but its
8-bit mantissa is coarse. The portable choice is `finfo(dtype).min` regardless.)

---

## 5. `need_weights` and kernel dispatch — the Task 5 hinge

The documentation states: "Set `need_weights=False` to use the optimized
`scaled_dot_product_attention` and achieve the best performance for MHA."

The mechanism: returning attention weights requires **materialising**
`softmax(QKᵀ/√d)` as a real `(N, H, L, S)` tensor in high-bandwidth memory.
Fused kernels never write that tensor — it exists only in on-chip SRAM, tile by
tile. So asking for the weights makes the fused path impossible by definition.

Therefore the default `need_weights=True` keeps `nn.MultiheadAttention` on the
**same explicit path our implementation uses**. This is the whole basis of the
Task 5 experimental design, and the reason it has three arms rather than two.

**Measured:**

- `average_attn_weights` defaults to `True`, returning `(N, L, S)` averaged over
  heads. Pass `False` for `(N, H, L, S)` — otherwise per-head plots show a
  head-average and a correct implementation looks wrong.
- `TransformerEncoderLayer._sa_block` contains `need_weights=False`, so
  **`nn.TransformerEncoder` never returns attention weights at all**. Its
  forward returns a bare `Tensor`. Visualising them requires calling
  `layer.self_attn` directly or attaching hooks — and hooks disable the fast
  path, so remove them before benchmarking.
- `dim_feedforward` defaults to **2048 regardless of `d_model`** — a 16×
  expansion at `d_model=128`. Left uncorrected, the Task 5 benchmark compares
  models of different sizes.

---

## 6. SDPA backends and fast paths

Two distinct mechanisms, frequently conflated:

**(A) The native inference fast path** (BetterTransformer lineage). Requires
self-attention, batched 3-D input, `batch_first=True`, `.eval()`, autograd off,
no autocast, even `num_heads`, and no forward hooks. **It never runs during
training**, so it is irrelevant to "time per training iteration".

**(B) SDPA dispatch**, which works in training and is what `need_weights=False`
unlocks:

| Backend | Extra memory in L | Notes |
| --- | --- | --- |
| `FLASH_ATTENTION` | O(L) | gated to newer architectures |
| `EFFICIENT_ATTENTION` | O(L) | xFormers-derived; the realistic fused path on older cards |
| `MATH` | O(L²) | reference composite |

Control with `torch.nn.attention.sdpa_kernel([...])`. Forcing a single
ineligible backend **raises**, and that exception is the proof of which path a
run actually took.

### 6.1 Measured: which backends this GPU admits

`scripts/verify_pytorch_claims.py` §5, on the GPU the benchmark used. Each
backend is forced alone on a bare fp16 call (`L=256`, `d_k=32`, no mask); an
ineligible backend would raise.

| Backend | NVIDIA GeForce RTX 4070 (sm89), PyTorch 2.15.0+cu132, CUDA 13.2 |
| --- | --- |
| `FLASH_ATTENTION` | **available** |
| `EFFICIENT_ATTENTION` | **available** |
| `MATH` | **available** |

`attn/bench.py::detect_sdpa_backend` agrees, and adds that in **fp32 FlashAttention
is not available** — it has fp16/bf16 kernels only.

### 6.2 Measured: which kernel actually ran

Admitted is not the same as used. `scripts/probe_kernels.py` profiles one real
training step of each Task 5 arm (batch 32, `L=256`, the key-padding mask the
encoder always passes) and records the CUDA kernels it launched
(`results/kernels.json`):

| Arm | dtype | Attention kernel launched | GEMM launches / step |
| --- | --- | --- | --- |
| `custom` | fp32 | none — explicit `matmul` + `softmax` | 66 |
| `torch_weights` | fp32 | none — explicit `matmul` + `softmax` | 50 |
| `torch_fast` | fp32 | `fmha_cutlassF/B_f32` — **memory-efficient** | 38 |
| `custom` | fp16 | none — explicit `matmul` + `softmax` | 63 |
| `torch_weights` | fp16 | none — explicit `matmul` + `softmax` | 47 |
| `torch_fast` | fp16 | `fmha_cutlassF/B_f16` — **memory-efficient** | 35 |

Two things follow.

1. **FlashAttention never ran, even though this GPU admits it.** FlashAttention
   accepts no explicit mask, and `nn.MultiheadAttention` turns
   `key_padding_mask` into one before calling SDPA; in fp32 there is no Flash
   kernel at all. The fused path in every Task 5 row is therefore the
   memory-efficient kernel — the same one a T4 would use — and the gap measured
   is the memory-efficient gap. A batch with no padding, passed with
   `key_padding_mask=None`, would be eligible for Flash in fp16; that was not
   the configuration benchmarked.
2. **The fused QKV projection is visible in the trace.** `torch_weights` runs the
   same explicit algorithm as `custom` yet launches 16 fewer GEMMs per step.
   The packed `(3E, E)` projection accounts for 12 of them — three GEMMs become
   one for the forward product and for each of the two backward products, in
   each of two layers. The trace does not attribute the remaining four.

---

## 7. Summary table for the viva

| Question | Answer |
| --- | --- |
| **Why √d_k, not d_k?** | `q·k` is a sum of `d_k` products, so with unit-variance inputs it has variance `d_k`. `√d_k` restores unit variance for any head width. `d_k` would collapse attention toward uniform; no scaling saturates the softmax, whose Jacobian `diag(p) − ppᵀ` → 0. |
| **What is in `in_proj_weight`?** | `(3E, E)`: rows `[0:E]` Q, `[E:2E]` K, `[2E:3E]` V, in `(out, in)` layout. Separate weights only when `kdim`/`vdim` ≠ `embed_dim`. |
| **Why no loop over heads?** | `E = H·d_k` on the contiguous innermost axis, so `view`/`transpose` rewrite strides only — same `data_ptr`. Heads become a batch dimension of one GEMM. |
| **Why `.contiguous()` before the merge?** | After transpose, H and L are not adjacent; no single stride describes E, so `view` raises `RuntimeError`. |
| **What breaks with `-1e9` in fp16?** | It exceeds 65504 and becomes `-inf`; a fully-masked row then yields NaN. Use `finfo(dtype).min`. |
| **Why does `need_weights=True` slow it down?** | It forces materialising `(N,H,L,S)` in HBM, which fused kernels never do — blocking the fast path by definition. |
| **Why does Post-LN need warmup?** | Larger gradients at initialisation (measured: 2.4× at every depth), so the same LR takes a bigger step and destabilises sooner. |
| **Attention memory, and FlashAttention?** | Standard: O(L²) extra per head, O(L²d) FLOPs. FlashAttention tiles in SRAM with an online softmax and recomputes in backward: same FLOPs, O(L) extra memory, far fewer HBM accesses, numerically exact. |
| **Why might more heads hurt?** | `d_k = E/h` shrinks and the logit matrix has rank ≤ `d_k` — the low-rank bottleneck (Bhojanapalli et al. 2020). |
| **Parameters per attention block?** | `4E² + 4E`, independent of head count. |
| **What happens to a fully-masked row?** | On PyTorch 2.15.0, `nn.MultiheadAttention` returns **NaN**. Our implementation returns zeros. |

---

## 8. References

Vaswani et al. (2017), *Attention Is All You Need*, NeurIPS ·
Xiong et al. (2020), *On Layer Normalization in the Transformer Architecture*, ICML ·
Liu et al. (2020), *Understanding the Difficulty of Training Transformers*, EMNLP ·
Nguyen & Salazar (2019), *Transformers without Tears* ·
Wang et al. (2022), *DeepNet: Scaling Transformers to 1,000 Layers* ·
Xie et al. (2023), *ResiDual* ·
Su et al. (2021), *RoFormer: Enhanced Transformer with Rotary Position Embedding* ·
Press, Smith & Lewis (2022), *Train Short, Test Long: Attention with Linear Biases*, ICLR ·
Bhojanapalli et al. (2020), *Low-Rank Bottleneck in Multi-head Attention Models*, ICML ·
Dao et al. (2022), *FlashAttention*, NeurIPS ·
PyTorch source and documentation, `torch.nn`, version 2.15.0.
