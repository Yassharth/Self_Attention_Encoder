"""Test 1 and 10: numerical equivalence with ``nn.MultiheadAttention``.

This is the gate the whole project hangs on. Without it you can only claim the
implementation trains; with it you can claim it computes the identical
mathematical function, which is a far stronger statement and the thing that
distinguishes this submission from one that merely converges.

Tolerance: 1e-6 absolute in fp32. The two implementations order their floating
point operations differently (PyTorch fuses Q/K/V into one GEMM and scales q
before the matmul rather than dividing the scores), so bitwise equality is not
expected -- but agreement to 1e-6 leaves no room for an algorithmic difference.
"""

import pytest
import torch
import torch.nn as nn

from attn.modules import MultiHeadAttention, copy_weights_to_torch_mha
from attn.utils import count_parameters, seed_everything

ATOL, RTOL = 1e-6, 1e-5


def make_pair(embed_dim=64, num_heads=4, seed=0):
    """Our module and PyTorch's, carrying identical weights, both in eval mode."""
    seed_everything(seed)
    mine = MultiHeadAttention(embed_dim, num_heads, dropout=0.0)
    theirs = nn.MultiheadAttention(
        embed_dim, num_heads, dropout=0.0, batch_first=True
    )
    copy_weights_to_torch_mha(mine, theirs)
    # Dropout must be off and both in eval, or the comparison is meaningless.
    mine.eval()
    theirs.eval()
    return mine, theirs


@pytest.mark.parametrize("num_heads", [1, 2, 4, 8])
def test_output_matches_torch(num_heads):
    """Unmasked self-attention agrees to 1e-6, across head counts."""
    N, L, E = 3, 16, 64
    mine, theirs = make_pair(E, num_heads)
    x = torch.randn(N, L, E)

    with torch.no_grad():
        out_mine, _ = mine(x)
        out_theirs, _ = theirs(x, x, x, need_weights=False)

    assert torch.allclose(out_mine, out_theirs, atol=ATOL, rtol=RTOL), (
        f"max abs diff = {(out_mine - out_theirs).abs().max().item():.2e}"
    )


def test_attention_weights_match_per_head():
    """Per-head attention probabilities agree.

    Note ``average_attn_weights=False``. PyTorch defaults that to ``True``,
    which averages over heads -- a trap that makes a correct implementation
    look wrong the moment you try to plot per-head maps.
    """
    N, L, E, H = 2, 12, 64, 4
    mine, theirs = make_pair(E, H)
    x = torch.randn(N, L, E)

    with torch.no_grad():
        _, attn_mine = mine(x, need_weights=True, average_attn_weights=False)
        _, attn_theirs = theirs(
            x, x, x, need_weights=True, average_attn_weights=False
        )

    assert attn_mine.shape == (N, H, L, L)
    assert attn_mine.shape == attn_theirs.shape
    assert torch.allclose(attn_mine, attn_theirs, atol=ATOL, rtol=RTOL)


def test_matches_with_key_padding_mask():
    """Agreement holds with a padding mask -- the realistic case."""
    N, L, E, H = 4, 20, 64, 4
    mine, theirs = make_pair(E, H)
    x = torch.randn(N, L, E)

    # Right-padded, varying lengths, no fully-padded row.
    mask = torch.zeros(N, L, dtype=torch.bool)
    for i, keep in enumerate([20, 15, 8, 3]):
        mask[i, keep:] = True

    with torch.no_grad():
        out_mine, attn_mine = mine(x, key_padding_mask=mask, need_weights=True)
        out_theirs, attn_theirs = theirs(
            x, x, x, key_padding_mask=mask, need_weights=True,
            average_attn_weights=False,
        )

    assert torch.allclose(out_mine, out_theirs, atol=ATOL, rtol=RTOL)
    assert torch.allclose(attn_mine, attn_theirs, atol=ATOL, rtol=RTOL)


def test_matches_with_causal_mask():
    """Agreement holds with an additive attention mask."""
    from attn.functional import causal_mask

    N, L, E, H = 2, 10, 64, 2
    mine, theirs = make_pair(E, H)
    x = torch.randn(N, L, E)
    cm = causal_mask(L)

    with torch.no_grad():
        out_mine, _ = mine(x, attn_mask=cm)
        out_theirs, _ = theirs(x, x, x, attn_mask=cm, need_weights=False)

    assert torch.allclose(out_mine, out_theirs, atol=ATOL, rtol=RTOL)


def test_gradients_match():
    """Backward agreement, not just forward.

    A forward-only check would pass even if the backward pass were wrong, and
    the backward pass is what actually trains the model.
    """
    N, L, E, H = 2, 8, 32, 4
    mine, theirs = make_pair(E, H)

    x1 = torch.randn(N, L, E, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)

    mine(x1)[0].sum().backward()
    theirs(x2, x2, x2, need_weights=False)[0].sum().backward()

    assert torch.allclose(x1.grad, x2.grad, atol=1e-5, rtol=1e-4)
    assert torch.allclose(
        mine.out_proj.weight.grad, theirs.out_proj.weight.grad, atol=1e-5, rtol=1e-4
    )


@pytest.mark.parametrize("num_heads", [2, 4, 8])
def test_parameter_count_matches(num_heads):
    """Test 10: equal parameter counts, or the Task 5 benchmark is invalid.

    Expected: 4E^2 + 4E, independent of head count. If these differ, the
    benchmark is comparing two different-sized models and means nothing.
    """
    E = 128
    mine, theirs = make_pair(E, num_heads)
    expected = 4 * E * E + 4 * E

    assert count_parameters(mine) == expected
    assert count_parameters(theirs) == expected


def test_head_count_does_not_change_parameter_count():
    """Constant d_model across the head ablation means constant capacity.

    This is what lets Task 4 claim any accuracy difference between h=2, 4 and 8
    is inductive bias rather than capacity.
    """
    E = 128
    counts = {h: count_parameters(MultiHeadAttention(E, h)) for h in (2, 4, 8)}
    assert len(set(counts.values())) == 1, counts
