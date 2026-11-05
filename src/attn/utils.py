"""Seeding, device selection, config loading and run metadata.

Reproducibility is built in from the start, because reproducibility added
afterwards is reproducibility you cannot trust.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch

__all__ = [
    "seed_everything",
    "get_device",
    "Config",
    "load_config",
    "run_metadata",
    "save_results",
    "count_parameters",
]


# ---------------------------------------------------------------------------
# Seeding
# ---------------------------------------------------------------------------


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed every source of randomness in the process.

    Note that DataLoader workers need their own seeding on top of this -- pass
    ``generator=`` and ``worker_init_fn=seed_worker`` when you build one.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    """DataLoader ``worker_init_fn``: makes data order reproducible."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_device(prefer: Optional[str] = None) -> torch.device:
    if prefer is not None:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass
class Config:
    """Every knob the project turns, in one place.

    Defaults are the starting configuration from the plan: d_model 128, 4 heads,
    2 layers, 256 tokens. Deliberately modest -- the whole experiment grid has
    to fit in a free GPU quota, and the questions are about mechanism, not scale.
    """

    # --- model ---
    d_model: int = 128
    num_heads: int = 4
    num_layers: int = 2
    dim_feedforward: Optional[int] = None  # None -> 4 * d_model
    dropout: float = 0.1
    norm_first: bool = True  # Pre-LN by default
    activation: str = "gelu"
    pos_encoding: str = "sinusoidal"  # sinusoidal | learned | none
    max_len: int = 256
    num_classes: int = 2

    # --- attention backend: which implementation the encoder uses ---
    # custom       -> our from-scratch MultiHeadAttention
    # torch_weights-> nn.MultiheadAttention with need_weights=True
    # torch_fast   -> nn.MultiheadAttention with need_weights=False
    attn_impl: str = "custom"

    # --- masking ablation (Task 4, arm 3) ---
    use_attention_mask: bool = True
    use_masked_pooling: bool = True

    # --- data ---
    dataset: str = "imdb"  # imdb | copy | reverse | sort
    vocab_size: int = 25000
    min_freq: int = 2
    truncation: str = "head_tail"  # head_tail | head
    batch_size: int = 32
    num_workers: int = 2

    # --- optimisation ---
    lr: float = 3e-4
    weight_decay: float = 0.01
    epochs: int = 4
    warmup_steps: int = 0
    grad_clip: float = 1.0
    label_smoothing: float = 0.0

    # --- run ---
    seed: int = 0
    device: Optional[str] = None
    out_dir: str = "results"
    tag: str = "base"

    def __post_init__(self) -> None:
        if self.dim_feedforward is None:
            # The original Transformer ratio. Worth noting that PyTorch's own
            # TransformerEncoderLayer defaults to 2048 regardless of d_model,
            # a 16x expansion at d_model=128 -- a mismatch that silently makes
            # the Task 5 benchmark compare two different-sized models.
            self.dim_feedforward = 4 * self.d_model
        if self.d_model % self.num_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by "
                f"num_heads ({self.num_heads})"
            )

    @property
    def head_dim(self) -> int:
        return self.d_model // self.num_heads

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_config(path: Optional[str] = None, **overrides: Any) -> Config:
    """Load a YAML config, then apply keyword overrides on top."""
    base: Dict[str, Any] = {}
    if path is not None:
        import yaml

        with open(path) as fh:
            base = yaml.safe_load(fh) or {}
    base.update({k: v for k, v in overrides.items() if v is not None})
    return Config(**base)


# ---------------------------------------------------------------------------
# Run metadata -- recorded on every result so a number can be traced back
# ---------------------------------------------------------------------------


def _git_sha() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def run_metadata() -> Dict[str, Any]:
    """Everything needed to interpret a result six weeks later.

    The GPU name and compute capability matter for Task 5: FlashAttention is
    gated to newer architectures than the T4 (sm75) or P100 (sm60), so the
    dispatched backend differs by card. A benchmark row without this is
    uninterpretable.
    """
    meta: Dict[str, Any] = {
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "git_sha": _git_sha(),
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        meta.update(
            {
                "gpu_name": torch.cuda.get_device_name(0),
                "compute_capability": f"sm{major}{minor}",
                "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
                "cudnn_benchmark": torch.backends.cudnn.benchmark,
            }
        )
    return meta


def save_results(payload: Dict[str, Any], out_dir: str, name: str) -> Path:
    """Write one JSON per run. Tables are regenerated from these, never by hand."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.json"
    payload = {**payload, "metadata": run_metadata()}
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2, default=str)
    return path


def count_parameters(module: torch.nn.Module, trainable_only: bool = True) -> int:
    params = module.parameters()
    if trainable_only:
        params = (p for p in params if p.requires_grad)
    return sum(p.numel() for p in params)
