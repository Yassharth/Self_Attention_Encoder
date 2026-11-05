"""Attention Mechanics: a custom self-attention encoder, built from scratch.

Project 3, Principles of Machine Intelligence (M.Tech AI/ML).

Layout
------
    functional.py  pure tensor maths -- no nn.Module, ports to NumPy
    modules.py     SingleHeadAttention, MultiHeadAttention, the encoder
    data.py        IMDb pipeline and the synthetic correctness oracle
    train.py       training loops
    bench.py       Task 5 benchmark against nn.MultiheadAttention
    viz.py         heatmaps, rollout, curves
    utils.py       seeding, config, run metadata
"""

__version__ = "0.1.0"

from .functional import (
    build_attention_mask,
    causal_mask,
    masked_mean_pool,
    scaled_dot_product_attention,
    sinusoidal_positional_encoding,
)
from .modules import (
    AttentionClassifier,
    EncoderLayer,
    MultiHeadAttention,
    PositionalEncoding,
    SequenceTagger,
    SingleHeadAttention,
    TransformerEncoder,
    copy_weights_to_torch_mha,
)
from .utils import Config, count_parameters, seed_everything

__all__ = [
    "scaled_dot_product_attention",
    "build_attention_mask",
    "sinusoidal_positional_encoding",
    "causal_mask",
    "masked_mean_pool",
    "SingleHeadAttention",
    "MultiHeadAttention",
    "PositionalEncoding",
    "EncoderLayer",
    "TransformerEncoder",
    "AttentionClassifier",
    "SequenceTagger",
    "copy_weights_to_torch_mha",
    "Config",
    "seed_everything",
    "count_parameters",
]
