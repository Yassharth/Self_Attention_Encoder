"""IMDb from a local CSV — the fallback when Hugging Face is unreachable.

Some environments cannot reach ``huggingface.co`` (corporate proxies, air-gapped
machines, CI sandboxes). This module loads the same corpus from a two-column
CSV with headers ``review,sentiment`` so the project still runs.

Two differences from ``datasets.load_dataset("stanfordnlp/imdb")`` that MUST be
stated wherever a number from this path is reported:

1. **Not the official split.** The widely-circulated CSV is the 50,000 labelled
   reviews with Maas et al.'s train/test boundary discarded. This module makes
   its own reproducible stratified split. Accuracies are therefore *not*
   directly comparable to published IMDb figures, which use the official
   25k/25k split.

2. **Duplicates.** That CSV contains a few hundred exactly-duplicated reviews.
   Left in, a duplicate can straddle the train/test boundary and leak. This
   module removes them before splitting and reports how many it dropped.
"""

from __future__ import annotations

import csv
import hashlib
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import IMDbDataset, Vocabulary, build_collate_fn
from .utils import seed_worker

__all__ = ["load_imdb_csv", "make_imdb_csv_loaders"]

LABEL_MAP = {"positive": 1, "negative": 0, "pos": 1, "neg": 0, "1": 1, "0": 0}


def load_imdb_csv(path: str | Path, dedupe: bool = True) -> Tuple[List[str], List[int], Dict]:
    """Read the CSV and return ``(texts, labels, stats)``.

    Deduplication is on by default. Turning it off reproduces the raw file, but
    then any accuracy you report is optimistic by an unknown amount.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Provide a CSV with columns 'review,sentiment'."
        )

    # Reviews run to a few thousand words; the default field limit is too small.
    csv.field_size_limit(min(sys.maxsize, 10**7))

    texts: List[str] = []
    labels: List[int] = []
    seen: set = set()
    duplicates = 0
    skipped = 0

    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        missing = {"review", "sentiment"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"CSV is missing column(s) {sorted(missing)}; "
                f"found {reader.fieldnames}"
            )
        for row in reader:
            text = (row["review"] or "").strip()
            label = LABEL_MAP.get((row["sentiment"] or "").strip().lower())
            if not text or label is None:
                skipped += 1
                continue
            if dedupe:
                digest = hashlib.sha1(text.encode("utf-8")).hexdigest()
                if digest in seen:
                    duplicates += 1
                    continue
                seen.add(digest)
            texts.append(text)
            labels.append(label)

    stats = {
        "source": str(path),
        "rows_kept": len(texts),
        "duplicates_removed": duplicates,
        "rows_skipped": skipped,
        "positive_fraction": float(np.mean(labels)) if labels else 0.0,
        "official_split": False,
    }
    return texts, labels, stats


def make_imdb_csv_loaders(
    csv_path: str | Path,
    vocab_size: int = 25_000,
    min_freq: int = 2,
    max_len: int = 256,
    batch_size: int = 32,
    truncation: str = "head_tail",
    test_fraction: float = 0.5,
    val_fraction: float = 0.05,
    seed: int = 0,
    num_workers: int = 0,
    vocab_path: Optional[str] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader, Vocabulary, Dict]:
    """Build train / val / test loaders from the CSV.

    The split is **stratified** (the positive fraction is preserved in every
    part) and seeded, so it reproduces exactly. Defaults mirror the official
    proportions as closely as the combined file allows: half held out for test,
    5% for validation, the rest for training.

    The vocabulary is built from the training split only. Building it over the
    whole file would leak test-set vocabulary into the model — a mistake that
    is easy to make and invisible afterwards.
    """
    texts, labels, stats = load_imdb_csv(csv_path)
    labels_arr = np.array(labels)
    rng = np.random.default_rng(seed)

    # Stratify: shuffle each class separately, then slice each by the same
    # proportions. An unstratified shuffle can leave the splits mildly
    # unbalanced, which shifts the accuracy baseline for no good reason.
    train_idx, val_idx, test_idx = [], [], []
    for class_value in (0, 1):
        idx = np.where(labels_arr == class_value)[0]
        rng.shuffle(idx)
        n_test = int(len(idx) * test_fraction)
        n_val = int(len(idx) * val_fraction)
        test_idx.extend(idx[:n_test])
        val_idx.extend(idx[n_test : n_test + n_val])
        train_idx.extend(idx[n_test + n_val :])

    for part in (train_idx, val_idx, test_idx):
        rng.shuffle(part)

    def take(indices):
        return [texts[i] for i in indices], [labels[i] for i in indices]

    tr_texts, tr_labels = take(train_idx)
    va_texts, va_labels = take(val_idx)
    te_texts, te_labels = take(test_idx)

    vocab = Vocabulary.build(tr_texts, max_size=vocab_size, min_freq=min_freq)
    if vocab_path:
        vocab.save(vocab_path)

    train_ds = IMDbDataset(tr_texts, tr_labels, vocab, max_len, truncation)
    val_ds = IMDbDataset(va_texts, va_labels, vocab, max_len, truncation)
    test_ds = IMDbDataset(te_texts, te_labels, vocab, max_len, truncation)

    collate = build_collate_fn(sequence_targets=False)
    generator = torch.Generator().manual_seed(seed)
    common = dict(
        batch_size=batch_size,
        collate_fn=collate,
        num_workers=num_workers,
        worker_init_fn=seed_worker if num_workers else None,
    )

    loaders = (
        DataLoader(train_ds, shuffle=True, generator=generator, **common),
        DataLoader(val_ds, shuffle=False, **common),
        DataLoader(test_ds, shuffle=False, **common),
    )

    stats.update(
        {
            "vocab_size": len(vocab),
            "train_size": len(train_ds),
            "val_size": len(val_ds),
            "test_size": len(test_ds),
            "length_stats": train_ds.length_stats(),
            "split_seed": seed,
            "note": (
                "Split made locally from the combined 50k CSV, NOT the official "
                "Maas et al. 25k/25k boundary. Accuracies are not directly "
                "comparable to published IMDb numbers."
            ),
        }
    )
    return (*loaders, vocab, stats)
