# Task 3 — Architectural Breakdown of `nn.MultiheadAttention`

> **Status: skeleton.** Sections marked ⚠ require verification against *your*
> installed PyTorch before submission. Do not quote this document's claims about
> PyTorch internals without running `inspect.getsource` first — the 2.x line has
> changed fast-path conditions, backend gating and masked-row behaviour between
> releases, and an examiner may well be running a different version.

```python
import inspect, torch, torch.nn.functional as F
print(torch.__version__)
print(inspect.getsource(F.multi_head_attention_forward))
print(inspect.getsource(torch.nn.modules.transformer.TransformerEncoderLayer))
```

The three files that matter:

| File | Holds |
| --- | --- |
| `torch/nn/modules/activation.py` | the `MultiheadAttention` module |
| `torch/nn/functional.py` | `multi_head_attention_forward`, the actual forward |
| `torch/nn/modules/transformer.py` | `TransformerEncoder`, `TransformerEncoderLayer` |

---

## 1. Tensor reshaping: `H × d_k` without Python loops

### 1.1 The packed projection

`nn.MultiheadAttention` stores a single `in_proj_weight` of shape `(3E, E)`:

| Rows | Projection |
| --- | --- |
| `[0 : E]` | `W_q` |
| `[E : 2E]` | `W_k` |
| `[2E : 3E]` | `W_v` |

**Why fuse.** In self-attention Q, K and V all come from the same `X`, so
`X @ [W_q; W_k; W_v]^T` is one `(N·L, E) × (E, 3E)` GEMM instead of three
`(N·L, E) × (E, E)` ones. Same FLOPs, but better arithmetic intensity, one
kernel launch instead of three, and `X` read from memory once.

PyTorch falls back to separate `q_proj_weight` / `k_proj_weight` /
`v_proj_weight` when `kdim` or `vdim` differ from `embed_dim` — the
`_qkv_same_embed_dim` flag. The weights then have different shapes and cannot
be stacked.

⚠ Verify the split helper on your version. The line that performs it has been
stable in the 2.x line:

```python
proj = proj.unflatten(-1, (3, E)).unsqueeze(0).transpose(0, -2).squeeze(-2).contiguous()
```

`unflatten(-1, (3, E))` gives chunk 0 = Q, 1 = K, 2 = V; the transpose moves the
`3` axis to the front so `proj[0]`, `proj[1]`, `proj[2]` are q, k, v.

### 1.2 The reshape chain

Our implementation, batch-first throughout (see `src/attn/modules.py`):

| Step | Operation | Shape | Cost |
| --- | --- | --- | --- |
| 1 | `x` | `(N, L, E)` | — |
| 2 | `.view(N, L, H, d_k)` | `(N, L, H, d_k)` | metadata only |
| 3 | `.transpose(1, 2)` | `(N, H, L, d_k)` | stride swap, no copy |
| 4 | `Q @ K^T / sqrt(d_k)` | `(N, H, L, L)` | batched GEMM |
| 5 | `softmax(-1) @ V` | `(N, H, L, d_k)` | batched GEMM |
| 6 | `.transpose(1,2).contiguous()` | `(N, L, H, d_k)` | **the one real copy** |
| 7 | `.view(N, L, E)` → `out_proj` | `(N, L, E)` | one GEMM |

**Why no loop is needed.** `E == H · d_k` on the innermost contiguous axis, so
splitting heads is a pure metadata rewrite: `view` and `transpose` change the
(shape, stride) pair and move no bytes. Heads then act as an extra batch
dimension, and all `H` attention problems run as a single batched matrix
multiply. Writing `for h in range(H):` turns one large GEMM into `H` small ones
— slower through launch overhead and poorer arithmetic intensity, not through
FLOP count.

Einsum equivalents, if the examiner prefers that notation:

```
scores = einsum('nhld,nhsd->nhls', Q, K) / sqrt(d_k)
out    = einsum('nhls,nhsd->nhld', P, V)
```

**Why step 6 needs `.contiguous()`.** After `transpose(1, 2)` the tensor has
strides `(H·L·d_k, d_k, L·d_k, 1)`. L and H are no longer adjacent in memory, so
no single stride can describe the merged `E` axis, and `view` raises.
`.contiguous()` copies to row-major; `.reshape()` would do the same copy
silently. This is the only genuine data movement in the module.

### 1.3 Where the scaling is applied

⚠ Verify on your version. PyTorch scales **q before the matmul** rather than
dividing the scores:

```python
q_scaled = q * math.sqrt(1.0 / float(head_dim))
attn = torch.baddbmm(attn_mask, q_scaled, k.transpose(-2, -1))
```

Scaling `q` touches `L · d_k` elements instead of `L · S`, keeps the GEMM
products in range (which matters in fp16, where the maximum finite value is
65504), and lets `baddbmm` fuse the additive mask into the same call.

Our implementation divides the scores instead, which is mathematically
identical and more readable. The equivalence test confirms the two agree to
`1e-6`, which is itself a nice demonstration that the difference is purely one
of floating-point ordering.

### 1.4 Parameter count

`4E² + 4E`, independent of head count: three `E × E` projections plus the
output projection, all with biases. At `E = 128` that is 66,048 per attention
block. **Assert this against PyTorch's count** — if the two differ, the Task 5
benchmark is comparing different-sized models.

> *Fill in: your measured counts from `scripts/verify.py`.*

---

## 2. Pre-LN vs Post-LN and gradient propagation

### 2.1 The two arrangements

From `TransformerEncoderLayer`:

```
Post-LN (norm_first=False):  x = LN(x + SA(x));  x = LN(x + FF(x))
Pre-LN  (norm_first=True):   x = x + SA(LN(x));  x = x + FF(LN(x))
```

### 2.2 What Xiong et al. (ICML 2020) prove

Using mean-field theory, *On Layer Normalization in the Transformer
Architecture* shows that **at initialisation**:

- Post-LN has **large gradients near the output layer**, with magnitude that
  does not shrink with depth. Large learning rates are therefore unstable, and
  warmup is "practically helpful for avoiding this problem".
- Pre-LN gradients are "well-behaved at initialization", and Pre-LN trained
  **without warmup** reached comparable results "while requiring significantly
  less training time and hyper-parameter tuning".

⚠ Check the notation of their Theorem 1 against the paper before quoting the
bound. As reported, the last-layer FFN gradient norm scales as
`O(d·sqrt(ln d))` for Post-LN — independent of depth `L` — versus
`O(d·sqrt(ln d / L))` for Pre-LN.

### 2.3 The residual-variance argument

**Pre-LN.** `x_{l+1} = x_l + F_l(LN(x_l))`. Each branch adds `O(1)` variance, so
`Var(x_L) = Θ(L)`. The identity path carries gradients unattenuated, and each
later LayerNorm divides by `sqrt(Θ(l))`, so per-layer contributions scale like
`1/sqrt(l)`. Stable — though it does mean later layers contribute less.

**Post-LN.** `x_{l+1} = LN(x_l + F_l(x_l))`. A LayerNorm Jacobian sits on the
gradient path at **every** layer. Their product can shrink bottom-layer
gradients toward zero while top-layer ones stay large — exactly the imbalance
warmup compensates for.

### 2.4 Related work

| Work | Contribution |
| --- | --- |
| Liu et al. (EMNLP 2020), Admin | Attributes Post-LN instability to heavy residual-branch dependency; fixes it at initialisation |
| Nguyen & Salazar (2019) | Pre-LN with ScaleNorm/FixNorm, especially for low-resource NMT |
| Wang et al. (2022), DeepNorm | Up-weights the residual before Post-LN; trained 1000-layer models |
| Xie et al. (2023), ResiDual | Fuses Pre- and Post-LN streams |

### 2.5 Measured evidence — and a partial non-replication

At the 2 layers used for the main experiments, both variants train fine and the
difference does not show. `scripts/gradient_norms.py` builds a 12-layer stack
and measures per-layer gradient norms at initialisation.

**What this repository actually measured** (12 layers, `d_model=128`, 2 seeds,
2-class pooled classifier):

| Quantity | Pre-LN | Post-LN |
| --- | --- | --- |
| mean gradient norm | ~0.75 | ~1.9 |
| top/bottom ratio | 0.69 | 0.73 |

Two separate claims, and they came apart:

1. **Magnitude — supported.** Post-LN gradients are roughly **2.4× larger at
   every depth**. This directly supports the practical consequence: the same
   learning rate takes a larger step in the Post-LN model, so it destabilises
   sooner, and warmup buys time for the optimiser statistics to settle.

2. **Depth concentration — not reproduced at this scale.** Xiong et al. predict
   Post-LN gradients concentrated near the *output*, i.e. a top/bottom ratio
   well above Pre-LN's. Measured here, the two ratios are nearly identical
   (0.73 vs 0.69).

**Report this honestly rather than quietly omitting it.** Their analysis is
mean-field and assumes large `d_model`; this is a small 2-class pooled
classifier rather than a language-modelling head; and 12 layers may still be
too shallow for the asymptotic behaviour. A non-replication with a stated,
testable explanation is better work than a citation presented as if it had been
confirmed.

> *If you extend this: try `d_model=512`, 24 layers, and a per-token objective,
> and say in the report which of those you actually ran.*

### 2.6 Practical consequences in the API

- `nn.TransformerEncoder` **disables its nested-tensor sparsity path** when
  `norm_first=True`. Pass `enable_nested_tensor=False` with Pre-LN or you get a
  warning on every construction. ⚠
- With Pre-LN the residual stream is never normalised on the way out, so pass a
  final `norm=nn.LayerNorm(d_model)` to the encoder. Our `TransformerEncoder`
  adds this automatically.

---

## 3. Positional encoding

### 3.1 Why position must be injected at all

**Proposition.** For `f(X) = softmax(X W_q W_k^T X^T / sqrt(d)) X W_v` and any
permutation matrix `P`:

```
f(P X) = P f(X)
```

**Proof sketch.** `(PX) W_q W_k^T (PX)^T = P S P^T`. Row-wise softmax commutes
with a simultaneous row and column permutation, so
`softmax(P S P^T) = P softmax(S) P^T`. Then
`f(PX) = P softmax(S) P^T P X W_v = P f(X)`, since `P^T P = I`. ∎

The feed-forward block, LayerNorm and the residual are all position-wise, so
the whole encoder inherits the property — and mean pooling makes the classifier
permutation-**invariant**.

**Consequence.** Without positional encoding this model is an expressive bag of
words. An RNN's `h_t = φ(W h_{t-1} + U x_t)` is order-dependent by
construction; a CNN encodes relative position within its kernel. Self-attention
has neither.

This is tested directly: `tests/test_properties.py` asserts equivariance holds
without PE and breaks with it, and `scripts/verify.py` shows the synthetic
reverse task is unsolvable without it.

### 3.2 The sinusoidal formula

```
PE(pos, 2i)   = sin(pos · ω_i)
PE(pos, 2i+1) = cos(pos · ω_i)
ω_i = 10000^(-2i/d)
```

Wavelengths run from `2π` to `10000 · 2π`.

**The rotation property.** For each sine/cosine pair:

```
[sin ω(p+k)]   [ cos ωk   sin ωk ] [sin ωp]
[cos ω(p+k)] = [-sin ωk   cos ωk ] [cos ωp]
```

so `PE(p+k) = M_k PE(p)` with `M_k` block-diagonal and dependent only on the
offset `k`. Also `PE(p) · PE(p+k) = Σ_i cos(ω_i k)` — a built-in
relative-distance kernel. Tested in
`test_properties.py::test_sinusoidal_pe_rotation_property`.

**On extrapolation — be careful here.** Vaswani et al. offered it only as a
hypothesis ("may allow the model to extrapolate"). Press et al. (ALiBi, ICLR
2022) found sinusoidal models *degrade* beyond their training length. The
rotation property guarantees the encoding is **defined** at unseen positions,
not that learned attention patterns generalise there. Test it: train at 256,
evaluate at 512.

> *Fill in: your train-at-256, test-at-512 numbers.*

### 3.3 Learned vs fixed

Vaswani et al. (Table 3, row E) found learned embeddings gave "nearly identical
results". BERT and GPT-2 use learned absolute embeddings (512 and 1024
positions), which hard-caps context — a learned table has no value defined past
its last row.

Modern context worth citing: **RoPE** (Su et al.) rotates q and k so that
`q·k` depends only on the relative offset, and is the default in most open
LLMs; **ALiBi** adds a head-specific `-m·|i-j|` penalty to the logits and
extrapolates better.

> *Fill in: your measured Δ with its confidence interval. Expect a null on
> IMDb — sentiment is largely order-insensitive — and report it as a null.*

---

## 4. Masking: the parts that bite

### 4.1 Two arguments, opposite conventions

| Argument | Shape | `True` means |
| --- | --- | --- |
| `key_padding_mask` | `(N, S)` | **ignore** this key |
| `attn_mask` | `(L, S)` or `(N·H, L, S)` | **not allowed** to attend |
| `F.scaled_dot_product_attention`'s `attn_mask` | broadcastable | **take part** in attention |

That last row is the trap: the newer functional API inverts the boolean
convention relative to the module. Mixing them silently inverts the mask — the
model still trains, just worse.

### 4.2 The fully-masked row

A row where every key is masked produces `0/0 = NaN` after the softmax
(issues #40932, #41508). ⚠ Behaviour differs by path and by version: the math
backend's internal `_safe_softmax` returns zeros, while the fast path has been
reported to return NaN. Our implementation always returns zeros — see
`functional.scaled_dot_product_attention`.

### 4.3 `-1e9` vs `finfo(dtype).min`

fp16's maximum finite value is 65504, so `-1e9` overflows; `masked_fill` on a
half tensor raises or the arithmetic goes to `-inf`. Use
`torch.finfo(dtype).min`. (bf16 has fp32's exponent range, so `-1e9` is
representable there — but its 8-bit mantissa is coarse.) Tested in
`test_properties.py::test_mask_value_is_representable_in_fp16`.

---

## 5. `need_weights` and kernel dispatch — the Task 5 hinge

The docs state: "Set `need_weights=False` to use the optimized
`scaled_dot_product_attention` and achieve the best performance for MHA."

Returning attention weights requires materialising `softmax(QK^T/√d)`, which
fused kernels never write to HBM. So the default `need_weights=True` keeps
`nn.MultiheadAttention` on the same explicit path our implementation uses.

`average_attn_weights=True` is also the default, returning `(N, L, S)` averaged
over heads. Pass `False` for per-head maps — otherwise plotting them makes a
correct implementation look wrong.

Note also that `TransformerEncoderLayer._sa_block` calls self-attention with
`need_weights=False`, so **`nn.TransformerEncoder` never returns attention
weights at all**. Visualising them requires calling `layer.self_attn` directly
or attaching hooks — and hooks disable the fast path, so remove them before
benchmarking.

### SDPA backends

| Backend | Memory in L | Notes |
| --- | --- | --- |
| `FLASH_ATTENTION` | O(L) | ⚠ gated to newer architectures than T4 (sm75) / P100 (sm60) |
| `EFFICIENT_ATTENTION` | O(L) | xFormers-derived; the realistic fused path on free-tier GPUs |
| `MATH` | O(L²) | reference composite |

Control with `torch.nn.attention.sdpa_kernel([...])`. Forcing a single
ineligible backend raises, which is itself the proof of which path ran —
`attn/bench.py::detect_sdpa_backend` uses exactly this.

> *Fill in: which backends your GPU reports, from `scripts/benchmark.py` output.*

---

## 6. Fast paths

Two distinct mechanisms, often conflated:

**(A) The native inference fast path** (BetterTransformer lineage). ⚠ Verify
conditions on your version; broadly it requires self-attention, batched 3-D
input, `batch_first=True`, `.eval()`, autograd off, no autocast, even
`num_heads` for the encoder layer, and no forward hooks. **It never runs during
training**, so it is irrelevant to "time per training iteration".

**(B) SDPA dispatch**, which works in training and is what `need_weights=False`
unlocks. This is the mechanism behind the Task 5 result.

---

## 7. Summary table for the viva

| Question | Answer |
| --- | --- |
| Why `√d_k` not `d_k`? | `q·k` has variance `d_k`; `√d_k` restores unit variance. `d_k` collapses attention toward uniform; no scaling saturates softmax, whose Jacobian `diag(p) − pp^T` → 0 |
| What is in `in_proj_weight`? | `(3E, E)`: rows `[0:E]` Q, `[E:2E]` K, `[2E:3E]` V, `(out, in)` layout |
| Why no loop over heads? | `E = H·d_k` on the contiguous innermost axis; `view`/`transpose` rewrite strides only; heads become a batch dim of one GEMM |
| Why `.contiguous()` before the merge? | After transpose, H and L aren't adjacent; no single stride describes E, so `view` raises |
| What breaks with `-1e9` in fp16? | Exceeds 65504 → overflow; fully-masked rows then give NaN. Use `finfo(dtype).min` |
| Why does `need_weights=True` slow it? | Forces materialising `(N,H,L,S)`, blocking fused kernels |
| Why does Post-LN need warmup? | Large output-side gradients at init with no depth discount (Xiong et al.) |
| Attention memory, and FlashAttention? | O(L²) extra per head, O(L²d) FLOPs. FlashAttention tiles in SRAM with online softmax and recomputes in backward: same FLOPs, O(L) memory, exact |
| Why might more heads hurt? | `d_k = E/h` shrinks and logit rank ≤ `d_k` — the low-rank bottleneck (Bhojanapalli et al. 2020) |
| Parameters per attention block? | `4E² + 4E`, independent of head count |
