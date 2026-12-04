======================================================================
Verifying Task 3 claims against the installed PyTorch
======================================================================
torch 2.15.0+cu132 | CUDA 13.2 | python 3.13.2

1. PACKED PROJECTION
----------------------------------------------------------------------
  [OK  ] in_proj_weight exists and is (3E, E)
         expected: torch.Size([24, 8])
         measured: (24, 8)

  [OK  ] Row order of in_proj_weight is Q, K, V
         expected: rows [0:E]=Q, [E:2E]=K, [2E:3E]=V
         measured: diagonal means: rows[0:E]=1.0, [E:2E]=2.0, [2E:3E]=3.0

  [OK  ] Parameter count is 4E^2 + 4E
         expected: 288
         measured: 288

  [OK  ] Separate q/k/v weights appear when kdim != embed_dim
         expected: _qkv_same_embed_dim False, in_proj_weight None, q_proj_weight present
         measured: _qkv_same_embed_dim=False, in_proj_weight is None=True, q_proj_weight present=True

2. RESHAPING AND MEMORY LAYOUT
----------------------------------------------------------------------
  [OK  ] view + transpose share storage with the input (no copy)
         expected: same data_ptr before and after
         measured: x.data_ptr()=2792433779712, split.data_ptr()=2792433779712, identical=True

  [OK  ] After transpose the tensor is NOT contiguous
         expected: is_contiguous() == False
         measured: is_contiguous()=False, strides=(48, 4, 8, 1)

  [OK  ] Merging heads: view() raises on the transposed attention output
         expected: RuntimeError about stride / contiguous
         measured: RuntimeError: view size is not compatible with input tensor's size and stride (at least one dimension spans across two contiguous subspaces)

  [OK  ] contiguous() then view() succeeds, and genuinely copies
         expected: different data_ptr, shape (N, L, E)
         measured: shape=(2, 6, 8), copied=True, values preserved=True

3. MASK SEMANTICS
----------------------------------------------------------------------
  [OK  ] nn.MultiheadAttention: boolean True means IGNORE this key
         expected: masked column receives ~0 attention
         measured: max attention on the masked key = 0.00e+00

  [OK  ] F.scaled_dot_product_attention: boolean True means ATTEND (opposite convention)
         expected: position kept by True, dropped by False
         measured: False in SDPA's bool mask drops the key (matches explicit removal: True)

  [OK  ] average_attn_weights defaults to True (averages over heads)
         expected: default shape (N, L, S); False gives (N, H, L, S)
         measured: default (1, 5, 5), explicit False (1, 2, 5, 5)

  [OK  ] A fully-masked row: NaN or zeros? (VERSION-SENSITIVE)
         expected: report what this build does -- both have been seen
         measured: fully-masked row produces: NaN

  [OK  ] Our implementation returns zeros, never NaN, for a fully-masked row
         expected: no NaN
         measured: NaN present=False, masked row zeroed=True

  [OK  ] -1e9 is not representable in fp16 (so finfo.min must be used)
         expected: float16 max is 65504, so -1e9 overflows
         measured: fp16 max=65504.0, -1e9 -> -inf, finfo.min=-65504.0

4. DISPATCH AND FAST PATHS
----------------------------------------------------------------------
  [OK  ] TransformerEncoderLayer calls self-attention with need_weights=False
         expected: 'need_weights=False' appears in _sa_block source
         measured: found in _sa_block source: True

  [OK  ] nn.TransformerEncoder therefore never returns attention weights
         expected: forward returns a Tensor, not a (Tensor, weights) tuple
         measured: return type: Tensor

  [OK  ] dim_feedforward defaults to 2048 regardless of d_model
         expected: 2048 even when d_model=64
         measured: d_model=64 -> dim_feedforward=2048

  [OK  ] norm_first=True disables the nested-tensor path in TransformerEncoder
         expected: a warning is emitted at construction
         measured: use_nested_tensor=False; warning: enable_nested_tensor is True, but self.use_nested_tensor is False because encoder_layer.no

  [OK  ] Scaling: q is scaled before the matmul, not the scores after
         expected: 'q_scaled' or a sqrt applied to q in multi_head_attention_forward
         measured: 'q_scaled' present=True, 'math.sqrt' present=True

5. SDPA BACKENDS ON THIS DEVICE
----------------------------------------------------------------------
  device: NVIDIA GeForce RTX 4070 (sm89)

  [OK  ] SDPA backend FLASH_ATTENTION eligible (fp16, L=256, d_k=32)
         expected: forcing it either runs or raises -- the raise is the proof
         measured: FLASH_ATTENTION: AVAILABLE

  [OK  ] SDPA backend EFFICIENT_ATTENTION eligible (fp16, L=256, d_k=32)
         expected: forcing it either runs or raises -- the raise is the proof
         measured: EFFICIENT_ATTENTION: AVAILABLE

  [OK  ] SDPA backend MATH eligible (fp16, L=256, d_k=32)
         expected: forcing it either runs or raises -- the raise is the proof
         measured: MATH: AVAILABLE

======================================================================
22/22 checks passed
======================================================================


<!-- generated by scripts/verify_pytorch_claims.py -->

### Verification run

- PyTorch **2.15.0+cu132**, CUDA 13.2
- Device: **NVIDIA GeForce RTX 4070** (sm89)
- Python 3.13.2

| Claim | Measured on this build | |
| --- | --- | --- |
| in_proj_weight exists and is (3E, E) | (24, 8) | pass |
| Row order of in_proj_weight is Q, K, V | diagonal means: rows[0:E]=1.0, [E:2E]=2.0, [2E:3E]=3.0 | pass |
| Parameter count is 4E^2 + 4E | 288 | pass |
| Separate q/k/v weights appear when kdim != embed_dim | _qkv_same_embed_dim=False, in_proj_weight is None=True, q_proj_weight present=True | pass |
| view + transpose share storage with the input (no copy) | x.data_ptr()=2792433779712, split.data_ptr()=2792433779712, identical=True | pass |
| After transpose the tensor is NOT contiguous | is_contiguous()=False, strides=(48, 4, 8, 1) | pass |
| Merging heads: view() raises on the transposed attention output | RuntimeError: view size is not compatible with input tensor's size and stride (at least one dimension spans across two contiguous subspaces) | pass |
| contiguous() then view() succeeds, and genuinely copies | shape=(2, 6, 8), copied=True, values preserved=True | pass |
| nn.MultiheadAttention: boolean True means IGNORE this key | max attention on the masked key = 0.00e+00 | pass |
| F.scaled_dot_product_attention: boolean True means ATTEND (opposite convention) | False in SDPA's bool mask drops the key (matches explicit removal: True) | pass |
| average_attn_weights defaults to True (averages over heads) | default (1, 5, 5), explicit False (1, 2, 5, 5) | pass |
| A fully-masked row: NaN or zeros? (VERSION-SENSITIVE) | fully-masked row produces: NaN | pass |
| Our implementation returns zeros, never NaN, for a fully-masked row | NaN present=False, masked row zeroed=True | pass |
| -1e9 is not representable in fp16 (so finfo.min must be used) | fp16 max=65504.0, -1e9 -> -inf, finfo.min=-65504.0 | pass |
| TransformerEncoderLayer calls self-attention with need_weights=False | found in _sa_block source: True | pass |
| nn.TransformerEncoder therefore never returns attention weights | return type: Tensor | pass |
| dim_feedforward defaults to 2048 regardless of d_model | d_model=64 -> dim_feedforward=2048 | pass |
| norm_first=True disables the nested-tensor path in TransformerEncoder | use_nested_tensor=False; warning: enable_nested_tensor is True, but self.use_nested_tensor is False because encoder_layer.no | pass |
| Scaling: q is scaled before the matmul, not the scores after | 'q_scaled' present=True, 'math.sqrt' present=True | pass |
| SDPA backend FLASH_ATTENTION eligible (fp16, L=256, d_k=32) | FLASH_ATTENTION: AVAILABLE | pass |
| SDPA backend EFFICIENT_ATTENTION eligible (fp16, L=256, d_k=32) | EFFICIENT_ATTENTION: AVAILABLE | pass |
| SDPA backend MATH eligible (fp16, L=256, d_k=32) | MATH: AVAILABLE | pass |
