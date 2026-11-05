"""Tests 2-9: shapes, masking, mathematical properties, gradients.

Each test here corresponds to a property stated in the report, so a claim in
the write-up can be traced to an assertion that is actually checked.
"""

import pytest
import torch
import torch.nn as nn

from attn.functional import (
    causal_mask,
    masked_mean_pool,
    scaled_dot_product_attention,
    sinusoidal_positional_encoding,
)
from attn.modules import AttentionClassifier, MultiHeadAttention, SingleHeadAttention
from attn.utils import seed_everything


# ---------------------------------------------------------------------------
# Test 2: shapes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "N,L,E,H", [(1, 1, 8, 1), (1, 5, 16, 2), (4, 32, 64, 8), (2, 7, 12, 3)]
)
def test_shapes(N, L, E, H):
    """Shapes hold at the edges too: L=1, N=1, H=1."""
    mha = MultiHeadAttention(E, H)
    x = torch.randn(N, L, E)
    out, attn = mha(x, need_weights=True)
    assert out.shape == (N, L, E)
    assert attn.shape == (N, H, L, L)


def test_single_head_shapes():
    """Task 1's explicit requirement: verify shapes against a dummy input."""
    N, L, E = 2, 10, 32
    sha = SingleHeadAttention(E)
    out, attn = sha(torch.randn(N, L, E))
    assert out.shape == (N, L, E)
    assert attn.shape == (N, L, L)


def test_embed_dim_not_divisible_raises():
    with pytest.raises(ValueError, match="divisible"):
        MultiHeadAttention(embed_dim=10, num_heads=3)


# ---------------------------------------------------------------------------
# Test 3: attention rows are a probability distribution
# ---------------------------------------------------------------------------


def test_attention_rows_sum_to_one():
    mha = MultiHeadAttention(32, 4)
    _, attn = mha(torch.randn(3, 9, 32), need_weights=True)
    sums = attn.sum(dim=-1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-6)
    assert (attn >= 0).all(), "attention probabilities must be non-negative"


# ---------------------------------------------------------------------------
# Test 4: masked keys receive exactly zero probability
# ---------------------------------------------------------------------------


def test_masked_positions_get_exactly_zero():
    """Not 'close to zero' -- exactly 0.0.

    ``finfo(dtype).min`` underflows to exactly zero through the softmax, which
    is what we want: a masked key contributes nothing at all to the output.
    """
    N, L, E, H = 2, 12, 32, 4
    mha = MultiHeadAttention(E, H)
    mask = torch.zeros(N, L, dtype=torch.bool)
    mask[:, 8:] = True

    _, attn = mha(torch.randn(N, L, E), key_padding_mask=mask, need_weights=True)
    assert (attn[:, :, :, 8:] == 0.0).all()
    # The surviving probabilities still form a distribution.
    sums = attn.sum(dim=-1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-6)


# ---------------------------------------------------------------------------
# Test 5: a fully masked row must not produce NaN
# ---------------------------------------------------------------------------


def test_fully_masked_row_is_zero_not_nan():
    """An all-masked row gives 0/0 after the softmax unless handled.

    PyTorch's own math backend returns zeros here via its internal
    ``_safe_softmax``, while the fast path has been reported to return NaN.
    We always return zeros, because one NaN poisons an entire training step.
    """
    q = torch.randn(1, 1, 4, 8)
    k = torch.randn(1, 1, 4, 8)
    v = torch.randn(1, 1, 4, 8)
    mask = torch.zeros(1, 1, 4, 4, dtype=torch.bool)
    mask[0, 0, 2, :] = True  # row 2 attends to nothing

    out, attn = scaled_dot_product_attention(q, k, v, mask=mask)
    assert not torch.isnan(out).any(), "fully-masked row produced NaN"
    assert not torch.isnan(attn).any()
    assert (attn[0, 0, 2] == 0.0).all()


def test_mask_value_is_representable_in_fp16():
    """``-1e9`` overflows fp16 (max 65504); ``finfo(dtype).min`` does not.

    This is the kind of bug that only appears once you enable mixed precision
    in week 5, by which point it is expensive to find.
    """
    q = torch.randn(1, 1, 4, 8, dtype=torch.float16)
    k = torch.randn(1, 1, 4, 8, dtype=torch.float16)
    v = torch.randn(1, 1, 4, 8, dtype=torch.float16)
    mask = torch.zeros(1, 1, 4, 4, dtype=torch.bool)
    mask[0, 0, :, 3] = True

    out, attn = scaled_dot_product_attention(q, k, v, mask=mask)
    assert torch.isfinite(out).all()
    assert (attn[0, 0, :, 3] == 0.0).all()


# ---------------------------------------------------------------------------
# Test 6: causal mask orientation
# ---------------------------------------------------------------------------


def test_causal_mask_blocks_the_future():
    """Perturbing token j must leave outputs at positions i < j untouched.

    This catches a transposed mask, which is otherwise invisible: the model
    still trains, it just cheats.
    """
    N, L, E, H = 1, 8, 32, 4
    seed_everything(0)
    mha = MultiHeadAttention(E, H).eval()
    cm = causal_mask(L)

    x = torch.randn(N, L, E)
    x2 = x.clone()
    x2[0, 5] += 10.0  # perturb position 5

    with torch.no_grad():
        out1, _ = mha(x, attn_mask=cm)
        out2, _ = mha(x2, attn_mask=cm)

    assert torch.allclose(out1[0, :5], out2[0, :5], atol=1e-6), (
        "positions before the perturbation changed -- the causal mask is "
        "transposed or applied to the wrong axis"
    )
    assert not torch.allclose(out1[0, 5], out2[0, 5], atol=1e-4)


# ---------------------------------------------------------------------------
# Test 7: permutation equivariance
# ---------------------------------------------------------------------------


def test_attention_is_permutation_equivariant():
    """f(P X) = P f(X) -- the proposition that motivates positional encoding.

    If this fails, something in the module has become position-dependent that
    should not be.
    """
    N, L, E, H = 1, 10, 32, 4
    seed_everything(0)
    mha = MultiHeadAttention(E, H).eval()

    x = torch.randn(N, L, E)
    perm = torch.randperm(L)

    with torch.no_grad():
        out_then_perm = mha(x)[0][:, perm]
        perm_then_out = mha(x[:, perm])[0]

    assert torch.allclose(out_then_perm, perm_then_out, atol=1e-6)


def test_positional_encoding_breaks_equivariance():
    """The other half of the argument: PE is what makes order matter.

    Without this check, the previous test could pass on a model that is simply
    broken in a way that happens to be permutation-equivariant.
    """
    from attn.modules import PositionalEncoding

    seed_everything(0)
    pe = PositionalEncoding(32, max_len=16, kind="sinusoidal")
    mha = MultiHeadAttention(32, 4).eval()

    x = torch.randn(1, 10, 32)
    perm = torch.randperm(10)

    with torch.no_grad():
        a = mha(pe(x))[0][:, perm]
        b = mha(pe(x[:, perm]))[0]

    assert not torch.allclose(a, b, atol=1e-4), (
        "positional encoding failed to break permutation equivariance"
    )


# ---------------------------------------------------------------------------
# Test 8: padding invariance -- the most convincing single number
# ---------------------------------------------------------------------------


def test_padding_invariance():
    """One sequence alone vs the same sequence padded in a batch.

    With a correct attention mask and masked pooling, the logits must agree to
    ~1e-6. Without them, a review's prediction depends on how long its
    batch-mates happen to be, which is absurd but very easy to ship.
    """
    seed_everything(0)
    model = AttentionClassifier(
        vocab_size=50, d_model=32, num_heads=4, num_layers=2, max_len=64, dropout=0.0
    ).eval()

    seq = torch.randint(2, 50, (1, 10))

    short_ids = seq
    short_mask = torch.zeros(1, 10, dtype=torch.bool)

    padded_ids = torch.zeros(1, 40, dtype=torch.long)
    padded_ids[0, :10] = seq[0]
    padded_mask = torch.ones(1, 40, dtype=torch.bool)
    padded_mask[0, :10] = False

    with torch.no_grad():
        logits_short, _ = model(short_ids, short_mask)
        logits_padded, _ = model(padded_ids, padded_mask)

    assert torch.allclose(logits_short, logits_padded, atol=1e-5), (
        f"padding changed the prediction by "
        f"{(logits_short - logits_padded).abs().max().item():.2e}"
    )


def test_unmasked_pooling_breaks_padding_invariance():
    """Arm C of the Task 4 ablation: the silent bug, demonstrated.

    Attention is masked correctly, but the pooling averages the padding
    vectors in. The model still trains; it is just quietly wrong.
    """
    seed_everything(0)
    model = AttentionClassifier(
        vocab_size=50, d_model=32, num_heads=4, num_layers=2, max_len=64,
        dropout=0.0, use_masked_pooling=False,
    ).eval()

    seq = torch.randint(2, 50, (1, 10))
    padded_ids = torch.zeros(1, 40, dtype=torch.long)
    padded_ids[0, :10] = seq[0]
    padded_mask = torch.ones(1, 40, dtype=torch.bool)
    padded_mask[0, :10] = False

    with torch.no_grad():
        a, _ = model(seq, torch.zeros(1, 10, dtype=torch.bool))
        b, _ = model(padded_ids, padded_mask)

    assert not torch.allclose(a, b, atol=1e-4), (
        "expected unmasked pooling to break invariance, but it did not"
    )


def test_masked_mean_pool_matches_manual_mean():
    x = torch.randn(2, 6, 4)
    mask = torch.zeros(2, 6, dtype=torch.bool)
    mask[0, 4:] = True
    mask[1, 2:] = True

    pooled = masked_mean_pool(x, mask)
    assert torch.allclose(pooled[0], x[0, :4].mean(dim=0), atol=1e-6)
    assert torch.allclose(pooled[1], x[1, :2].mean(dim=0), atol=1e-6)


# ---------------------------------------------------------------------------
# Test 9: gradcheck
# ---------------------------------------------------------------------------


def test_gradcheck_float64():
    """Finite-difference check of the backward pass, in float64.

    Small shapes deliberately: gradcheck is O(n) backward passes in the number
    of inputs.
    """
    torch.manual_seed(0)
    q = torch.randn(1, 1, 3, 4, dtype=torch.float64, requires_grad=True)
    k = torch.randn(1, 1, 3, 4, dtype=torch.float64, requires_grad=True)
    v = torch.randn(1, 1, 3, 4, dtype=torch.float64, requires_grad=True)

    def fn(q_, k_, v_):
        return scaled_dot_product_attention(q_, k_, v_)[0]

    assert torch.autograd.gradcheck(fn, (q, k, v), eps=1e-6, atol=1e-7)


# ---------------------------------------------------------------------------
# Positional encoding properties
# ---------------------------------------------------------------------------


def test_sinusoidal_pe_shape_and_range():
    pe = sinusoidal_positional_encoding(50, 32)
    assert pe.shape == (50, 32)
    assert pe.min() >= -1.0 and pe.max() <= 1.0


def test_sinusoidal_pe_rotation_property():
    """PE(p+k) is a fixed linear function of PE(p), depending only on k.

    Checked on the first sine/cosine pair: the 2x2 rotation by angle
    ``omega_0 * k`` must map PE(p) to PE(p+k) for every p.
    """
    import math

    d_model, k = 64, 5
    pe = sinusoidal_positional_encoding(40, d_model)

    omega_0 = math.exp(0 * (-math.log(10000.0) / d_model))  # == 1.0
    angle = omega_0 * k
    R = torch.tensor(
        [[math.cos(angle), math.sin(angle)], [-math.sin(angle), math.cos(angle)]],
        dtype=torch.float32,
    )

    for p in (0, 3, 11, 20):
        got = R @ pe[p, :2]
        assert torch.allclose(got, pe[p + k, :2], atol=1e-5), f"failed at p={p}"


def test_sinusoidal_pe_extends_beyond_max_len():
    """Train at 256, evaluate at 512 must not crash.

    Note this only shows the encoding is *defined* beyond the training length,
    not that attention patterns generalise there -- which is precisely the
    claim Press et al. found does not hold.
    """
    from attn.modules import PositionalEncoding

    pe = PositionalEncoding(32, max_len=16, kind="sinusoidal")
    out = pe(torch.randn(1, 40, 32))
    assert out.shape == (1, 40, 32)
    assert torch.isfinite(out).all()


def test_learned_pe_refuses_beyond_table():
    """The learned variant genuinely cannot extrapolate -- it should say so."""
    from attn.modules import PositionalEncoding

    pe = PositionalEncoding(32, max_len=16, kind="learned")
    with pytest.raises(ValueError, match="exceeds max_len"):
        pe(torch.randn(1, 40, 32))


# ---------------------------------------------------------------------------
# Overfitting check: the model can actually learn
# ---------------------------------------------------------------------------


def test_can_overfit_one_batch():
    """Drive one batch to near-zero loss.

    A model that cannot overfit 32 examples has a bug, regardless of what its
    validation curve looks like.
    """
    seed_everything(0)
    model = AttentionClassifier(
        vocab_size=50, d_model=32, num_heads=4, num_layers=2, max_len=32, dropout=0.0
    )
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    ids = torch.randint(2, 50, (32, 16))
    mask = torch.zeros(32, 16, dtype=torch.bool)
    labels = torch.randint(0, 2, (32,))

    for _ in range(200):
        opt.zero_grad(set_to_none=True)
        logits, _ = model(ids, mask)
        loss = nn.functional.cross_entropy(logits, labels)
        loss.backward()
        opt.step()

    assert loss.item() < 0.05, f"failed to overfit one batch: loss {loss.item():.4f}"
