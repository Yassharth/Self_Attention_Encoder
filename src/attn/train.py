"""Training loop for IMDb classification and the synthetic sequence tasks."""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .modules import AttentionClassifier, SequenceTagger
from .utils import Config, count_parameters, save_results, seed_everything

__all__ = ["train_classifier", "evaluate", "train_synthetic", "build_model"]


def build_model(cfg: Config, vocab_size: int) -> nn.Module:
    return AttentionClassifier(
        vocab_size=vocab_size,
        d_model=cfg.d_model,
        num_heads=cfg.num_heads,
        num_layers=cfg.num_layers,
        dim_feedforward=cfg.dim_feedforward,
        dropout=cfg.dropout,
        max_len=cfg.max_len,
        num_classes=cfg.num_classes,
        pos_encoding=cfg.pos_encoding,
        norm_first=cfg.norm_first,
        activation=cfg.activation,
        attn_impl=cfg.attn_impl,
        use_attention_mask=cfg.use_attention_mask,
        use_masked_pooling=cfg.use_masked_pooling,
    )


def _lr_lambda(step: int, warmup: int, total: int) -> float:
    """Linear warmup then cosine decay.

    Warmup defaults to 0 because the model is Pre-LN, which does not need it.
    Set ``warmup_steps`` when running the Post-LN arm -- that contrast is the
    experiment, not an inconvenience.
    """
    if warmup > 0 and step < warmup:
        return step / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


@torch.no_grad()
def evaluate(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> Tuple[float, float]:
    """Returns ``(loss, accuracy)``."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for input_ids, pad_mask, labels in loader:
        input_ids = input_ids.to(device, non_blocking=True)
        pad_mask = pad_mask.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits, _ = model(input_ids, pad_mask)
        loss = nn.functional.cross_entropy(logits, labels, reduction="sum")

        total_loss += loss.item()
        correct += (logits.argmax(dim=-1) == labels).sum().item()
        total += labels.numel()

    return total_loss / max(1, total), correct / max(1, total)


def train_classifier(
    cfg: Config,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader],
    test_loader: Optional[DataLoader],
    vocab_size: int,
    device: Optional[torch.device] = None,
    verbose: bool = True,
    save_name: Optional[str] = None,
) -> Dict:
    """Train the classifier and return a record of the run.

    Everything that could make the result irreproducible is pinned here: the
    seed, the device, the config and the library versions all go into the
    saved JSON alongside the numbers.
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(cfg.seed)

    # The shuffle order comes from the loader's own generator, which
    # seed_everything does not touch. Loaders are built once and shared across
    # every run of an ablation, so without this the data order of a run would
    # depend on how many runs came before it: seed k would not be paired across
    # arms, and a resumed grid would not reproduce an uninterrupted one.
    # Re-seeding it in place (the sampler holds the same object) ties the data
    # order to cfg.seed alone.
    generator = getattr(train_loader, "generator", None)
    if generator is not None:
        generator.manual_seed(cfg.seed)

    model = build_model(cfg, vocab_size).to(device)
    n_params = count_parameters(model)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    total_steps = max(1, len(train_loader) * cfg.epochs)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: _lr_lambda(s, cfg.warmup_steps, total_steps)
    )

    history: List[Dict] = []
    best_val_acc, best_state = 0.0, None
    start = time.time()

    for epoch in range(cfg.epochs):
        model.train()
        running_loss, seen, step_losses = 0.0, 0, []

        for input_ids, pad_mask, labels in train_loader:
            input_ids = input_ids.to(device, non_blocking=True)
            pad_mask = pad_mask.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(input_ids, pad_mask)
            loss = nn.functional.cross_entropy(
                logits, labels, label_smoothing=cfg.label_smoothing
            )
            loss.backward()

            if cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            scheduler.step()

            running_loss += loss.item() * labels.size(0)
            seen += labels.size(0)
            step_losses.append(loss.item())

        train_loss = running_loss / max(1, seen)
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "lr": scheduler.get_last_lr()[0],
            "step_losses": step_losses,
        }

        if val_loader is not None:
            val_loss, val_acc = evaluate(model, val_loader, device)
            record.update({"val_loss": val_loss, "val_acc": val_acc})
            # Model selection on validation only. The test set is touched once.
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        history.append(record)
        if verbose:
            msg = f"epoch {epoch + 1}/{cfg.epochs}  train_loss {train_loss:.4f}"
            if val_loader is not None:
                msg += f"  val_loss {record['val_loss']:.4f}  val_acc {record['val_acc']:.4f}"
            print(msg, flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)

    result = {
        "config": cfg.to_dict(),
        "num_parameters": n_params,
        "vocab_size": vocab_size,
        "history": history,
        "best_val_acc": best_val_acc,
        "train_seconds": time.time() - start,
        "device": str(device),
    }

    if test_loader is not None:
        test_loss, test_acc = evaluate(model, test_loader, device)
        result.update({"test_loss": test_loss, "test_acc": test_acc})
        if verbose:
            print(f"test_loss {test_loss:.4f}  test_acc {test_acc:.4f}", flush=True)

    if save_name:
        save_results(result, cfg.out_dir, save_name)

    result["model"] = model
    return result


# ---------------------------------------------------------------------------
# Synthetic tasks
# ---------------------------------------------------------------------------


def train_synthetic(
    task: str = "reverse",
    pos_encoding: str = "sinusoidal",
    epochs: int = 30,
    d_model: int = 64,
    num_heads: int = 2,
    num_layers: int = 2,
    seq_len: int = 12,
    num_symbols: int = 10,
    num_train: int = 4096,
    batch_size: int = 64,
    lr: float = 3e-3,
    seed: int = 0,
    device: Optional[torch.device] = None,
    verbose: bool = True,
) -> Dict:
    """Train a per-position tagger on copy / reverse / sort.

    This is the correctness harness, not a result. It should reach essentially
    100% token accuracy within a minute on CPU when the implementation is
    right, and fail obviously when it is not.

    Run it with ``pos_encoding="none"`` on the reverse task to see the
    permutation-equivariance argument bite: without position information the
    model cannot know which token to emit where, and accuracy collapses to
    roughly chance.
    """
    from .data import make_synthetic_loaders

    device = device or torch.device("cpu")
    seed_everything(seed)

    train_loader, test_loader, vocab_size = make_synthetic_loaders(
        task=task, num_train=num_train, seq_len=seq_len,
        num_symbols=num_symbols, batch_size=batch_size, seed=seed,
    )

    model = SequenceTagger(
        vocab_size=vocab_size, d_model=d_model, num_heads=num_heads,
        num_layers=num_layers, max_len=seq_len + 8, pos_encoding=pos_encoding,
        dropout=0.0,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    history = []

    for epoch in range(epochs):
        model.train()
        for input_ids, pad_mask, labels in train_loader:
            input_ids, pad_mask = input_ids.to(device), pad_mask.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(input_ids, pad_mask)
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), labels.reshape(-1),
                ignore_index=-100,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        acc = _synthetic_accuracy(model, test_loader, device)
        history.append({"epoch": epoch, "loss": loss.item(), "token_acc": acc})
        if verbose and (epoch % 5 == 0 or epoch == epochs - 1):
            print(f"  epoch {epoch + 1:3d}  loss {loss.item():.4f}  token_acc {acc:.4f}",
                  flush=True)

    return {
        "task": task,
        "pos_encoding": pos_encoding,
        "final_token_acc": history[-1]["token_acc"],
        "history": history,
        "model": model,
        "vocab_size": vocab_size,
    }


@torch.no_grad()
def _synthetic_accuracy(model: nn.Module, loader: DataLoader, device) -> float:
    model.eval()
    correct, total = 0, 0
    for input_ids, pad_mask, labels in loader:
        input_ids, pad_mask = input_ids.to(device), pad_mask.to(device)
        labels = labels.to(device)
        logits, _ = model(input_ids, pad_mask)
        valid = labels != -100
        correct += ((logits.argmax(dim=-1) == labels) & valid).sum().item()
        total += valid.sum().item()
    return correct / max(1, total)
