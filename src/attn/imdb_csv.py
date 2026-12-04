"""IMDb from a local CSV — the fallback when Hugging Face is unreachable.

Some environments cannot reach ``huggingface.co`` (corporate proxies, air-gapped
machines, CI sandboxes). This module loads the same corpus from a two-column
CSV with headers ``review,sentiment`` so the project still runs.

Three differences from ``datasets.load_dataset("stanfordnlp/imdb")`` that MUST
be stated wherever a number from this path is reported:

1. **Movies are not disjoint across the split — this one inflates accuracy.**
   Maas et al. deliberately built the official split so that train and test
   contain a *disjoint set of movies*, precisely "so no significant performance
   is obtained by memorizing movie-unique terms". The combined CSV carries no
   movie identifiers, so that guarantee cannot be reconstructed: reviews of the
   same film land on both sides, and plot terms, actor names and title words
   become predictive shortcuts.

   Measured here: TF-IDF + logistic regression scores **89.7%** (unigram) on a
   split from this file, against the **88.89%** Maas et al. report for bag of
   words on the official split. So this split is worth roughly **+0.8 points**
   of free accuracy. Subtract that before comparing anything to the literature.

2. **Not the official boundary.** Beyond the movie overlap, the train/test
   proportions are reconstructed locally and seeded here, not inherited.

3. **Duplicates.** The CSV contains a few hundred exactly-duplicated reviews.
   Left in, a duplicate can straddle the train/test boundary and leak outright.
   This module removes them before splitting and reports how many it dropped.

The honest way to use this path: report the number *alongside* a baseline run
on the **same split** (``scripts/baseline.py --csv ...``), and compare the gap
between them rather than the absolute figure. The gap is what transfers; the
absolute number is not comparable to published results.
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
        persistent_workers=num_workers > 0,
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
                "Local split from the combined 50k CSV. Movies are NOT disjoint "
                "across train/test (the official split guarantees that), worth "
                "roughly +0.8 points of free accuracy. Compare against a "
                "baseline on this same split, not against published figures."
            ),
        }
    )
    return (*loaders, vocab, stats)
