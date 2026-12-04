"""Data pipeline: IMDb sentiment and the synthetic debugging tasks.

A note on tooling
-----------------
``torchtext`` is discontinued -- 0.18 (April 2024) was the last stable release
and the repository was archived in September 2025. Every tutorial that uses
``torchtext.datasets.IMDB`` or ``build_vocab_from_iterator`` is a dead end.
This module uses Hugging Face ``datasets`` plus ``collections.Counter``, which
keeps the vocabulary genuinely built from scratch.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import DataLoader, Dataset

__all__ = [
    "Vocabulary",
    "IMDbDataset",
    "SyntheticSequenceDataset",
    "PadCollate",
    "build_collate_fn",
    "load_imdb",
    "make_imdb_loaders",
    "make_synthetic_loaders",
    "PAD",
    "UNK",
]

PAD, UNK = "<pad>", "<unk>"
PAD_IDX, UNK_IDX = 0, 1

# Strip the HTML line breaks that litter IMDb, then split on word characters.
_BR = re.compile(r"<br\s*/?>", re.IGNORECASE)
_TOKEN = re.compile(r"[a-z0-9']+")


def tokenize(text: str) -> List[str]:
    """Lowercase, strip ``<br />``, split on word characters.

    Deliberately simple. A subword tokeniser would also work, but word-level
    tokens make the attention heatmaps readable, which matters because the
    heatmap is a graded deliverable.
    """
    return _TOKEN.findall(_BR.sub(" ", text.lower()))


# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------


class Vocabulary:
    """Word-level vocabulary built from the training split only.

    Building it from train+test would leak test information into the model, in
    a way that is easy to do by accident and hard to spot afterwards.
    """

    def __init__(self, itos: List[str]):
        self.itos = itos
        self.stoi = {tok: i for i, tok in enumerate(itos)}

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, tokens: Sequence[str]) -> List[int]:
        return [self.stoi.get(tok, UNK_IDX) for tok in tokens]

    def decode(self, ids: Sequence[int]) -> List[str]:
        return [self.itos[i] if 0 <= i < len(self.itos) else UNK for i in ids]

    @classmethod
    def build(
        cls, texts: Sequence[str], max_size: int = 25_000, min_freq: int = 2
    ) -> "Vocabulary":
        counter: Counter = Counter()
        for text in texts:
            counter.update(tokenize(text))

        # PAD must be index 0: nn.Embedding(padding_idx=0) relies on it and the
        # collate function pads with 0.
        itos = [PAD, UNK]
        for tok, freq in counter.most_common():
            if freq < min_freq or len(itos) >= max_size:
                break
            itos.append(tok)
        return cls(itos)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as fh:
            json.dump(self.itos, fh)

    @classmethod
    def load(cls, path: str | Path) -> "Vocabulary":
        with open(path) as fh:
            return cls(json.load(fh))


# ---------------------------------------------------------------------------
# IMDb
# ---------------------------------------------------------------------------


def load_imdb(cache_dir: Optional[str] = None, revision: Optional[str] = None):
    """Load IMDb through Hugging Face ``datasets``.

    25,000 train / 25,000 test / 50,000 unsupervised, balanced, labels
    0 = negative and 1 = positive. Pin ``revision`` for reproducibility.
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "pip install datasets -- torchtext is archived and is not an option"
        ) from exc

    kwargs = {"cache_dir": cache_dir} if cache_dir else {}
    if revision:
        kwargs["revision"] = revision
    return load_dataset("stanfordnlp/imdb", **kwargs)


def truncate(ids: List[int], max_len: int, mode: str = "head_tail") -> List[int]:
    """Truncate a token sequence to ``max_len``.

    ``head_tail`` keeps the first and last halves. Sun et al. (2019) found this
    beats head-only truncation on IMDb, which makes sense: reviews often state
    a verdict at the end.
    """
    if len(ids) <= max_len:
        return ids
    if mode == "head":
        return ids[:max_len]
    if mode == "head_tail":
        head = max_len // 2
        tail = max_len - head
        return ids[:head] + ids[-tail:]
    raise ValueError(f"unknown truncation mode: {mode}")


class IMDbDataset(Dataset):
    """Pre-tokenised IMDb reviews. Tokenisation happens once, at construction."""

    def __init__(
        self,
        texts: Sequence[str],
        labels: Sequence[int],
        vocab: Vocabulary,
        max_len: int = 256,
        truncation: str = "head_tail",
    ):
        self.vocab = vocab
        self.max_len = max_len
        self.truncation = truncation
        self.labels = list(labels)
        self.sequences: List[List[int]] = []
        self.raw_lengths: List[int] = []

        for text in texts:
            ids = vocab.encode(tokenize(text))
            self.raw_lengths.append(len(ids))
            self.sequences.append(truncate(ids, max_len, truncation))

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Tuple[List[int], int]:
        return self.sequences[idx], self.labels[idx]

    def length_stats(self) -> Dict[str, float]:
        """Statistics for the length histogram, and the truncated fraction.

        Report this: it tells the reader how much of the dataset the model
        never sees, which bounds what the accuracy can mean.
        """
        import numpy as np

        lengths = np.array(self.raw_lengths)
        return {
            "count": int(lengths.size),
            "mean": float(lengths.mean()),
            "median": float(np.median(lengths)),
            "p95": float(np.percentile(lengths, 95)),
            "p99": float(np.percentile(lengths, 99)),
            "max": int(lengths.max()),
            "frac_truncated_at_max_len": float((lengths > self.max_len).mean()),
            "max_len": self.max_len,
        }


# ---------------------------------------------------------------------------
# Synthetic tasks -- the correctness oracle
# ---------------------------------------------------------------------------


class SyntheticSequenceDataset(Dataset):
    """Copy, reverse or sort over a tiny vocabulary.

    Why these exist
    ---------------
    On IMDb there is no ground truth for attention: a subtly broken model still
    trains to a plausible-looking number. These tasks are small enough that the
    required *computation* is known in advance, so the attention map can be
    checked against it.

    What each task actually demands -- verified empirically, not assumed:

        reverse  THE ORACLE. Position i must emit the token from position
                 L-1-i, so information has to cross the sequence and attention
                 is the only path. A trained model shows a clean anti-diagonal.
                 It is also unsolvable without positional encoding, which makes
                 it the decisive test for that component too.

        copy     Attention is NOT required: the residual stream already carries
                 token i to position i, so the task is solved by the identity
                 path and attention is left unconstrained. Trained maps stay
                 diffuse even at 100% accuracy. Useful precisely as the
                 negative control -- it shows that a high score proves nothing
                 about the attention map, which is the whole reason IMDb needs
                 an oracle in the first place.

        sort     Attention is required (the model must locate order
                 statistics), but the solution is not unique: heads tend to
                 lock onto particular value-bearing columns rather than
                 forming a clean permutation. Structured, but not a crisp
                 oracle.

    All three train in about a minute on CPU and reach essentially 100% when
    the implementation is right, which makes them the fastest smoke test
    available. Use ``reverse`` for the gate.

    Token ids 0 and 1 are reserved for PAD and UNK so the same collate function
    works for both this and IMDb.
    """

    TASKS = ("copy", "reverse", "sort")

    def __init__(
        self,
        task: str = "reverse",
        num_samples: int = 4096,
        seq_len: int = 12,
        num_symbols: int = 10,
        seed: int = 0,
        fixed_length: bool = True,
        min_seq_len: int = 6,
    ):
        if task not in self.TASKS:
            raise ValueError(f"task must be one of {self.TASKS}, got {task}")
        self.task = task
        self.num_symbols = num_symbols
        self.offset = 2  # ids 0, 1 reserved for PAD, UNK
        self.vocab_size = num_symbols + self.offset

        gen = torch.Generator().manual_seed(seed)
        self.sequences: List[List[int]] = []
        self.targets: List[List[int]] = []

        for _ in range(num_samples):
            L = (
                seq_len
                if fixed_length
                else int(torch.randint(min_seq_len, seq_len + 1, (1,), generator=gen))
            )
            seq = (
                torch.randint(0, num_symbols, (L,), generator=gen) + self.offset
            ).tolist()
            self.sequences.append(seq)
            self.targets.append(self._target(seq))

    def _target(self, seq: List[int]) -> List[int]:
        if self.task == "copy":
            return list(seq)
        if self.task == "reverse":
            return list(reversed(seq))
        return sorted(seq)  # sort

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Tuple[List[int], List[int]]:
        return self.sequences[idx], self.targets[idx]


# ---------------------------------------------------------------------------
# Collation
# ---------------------------------------------------------------------------


class PadCollate:
    """Dynamic right-padding to the longest sequence in the batch.

    Returns ``(input_ids, key_padding_mask, labels)`` where
    ``key_padding_mask[i, j]`` is ``True`` when position j of example i is
    padding -- matching the convention of ``nn.MultiheadAttention``.

    Right-padding specifically: PyTorch's nested-tensor fast path checks for a
    left-aligned mask, so left-padding would silently disable it.

    A module-level class rather than a closure, so DataLoader workers can
    pickle it. Where workers are *spawned* rather than forked -- Windows,
    macOS, and Linux from Python 3.14 -- the collate function is pickled into
    each worker, and a nested function cannot be. With a closure here, every
    ``num_workers > 0`` loader crashed on Windows at the first batch.
    """

    def __init__(self, sequence_targets: bool = False, pad_idx: int = PAD_IDX):
        self.sequence_targets = sequence_targets
        self.pad_idx = pad_idx

    def __call__(self, batch):
        sequences = [item[0] for item in batch]
        targets = [item[1] for item in batch]
        max_len = max(len(s) for s in sequences)

        input_ids = torch.full((len(batch), max_len), self.pad_idx, dtype=torch.long)
        key_padding_mask = torch.ones(len(batch), max_len, dtype=torch.bool)

        for i, seq in enumerate(sequences):
            input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            key_padding_mask[i, : len(seq)] = False

        if self.sequence_targets:
            # -100 is ignored by cross_entropy, so padded positions contribute
            # no loss.
            labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
            for i, tgt in enumerate(targets):
                labels[i, : len(tgt)] = torch.tensor(tgt, dtype=torch.long)
        else:
            labels = torch.tensor(targets, dtype=torch.long)

        return input_ids, key_padding_mask, labels


def build_collate_fn(sequence_targets: bool = False, pad_idx: int = PAD_IDX) -> PadCollate:
    """The collate function for both IMDb and the synthetic tasks."""
    return PadCollate(sequence_targets=sequence_targets, pad_idx=pad_idx)


# ---------------------------------------------------------------------------
# Loader factories
# ---------------------------------------------------------------------------


def make_imdb_loaders(
    vocab_size: int = 25_000,
    min_freq: int = 2,
    max_len: int = 256,
    batch_size: int = 32,
    truncation: str = "head_tail",
    val_fraction: float = 0.1,
    seed: int = 0,
    num_workers: int = 2,
    cache_dir: Optional[str] = None,
    vocab_path: Optional[str] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader, Vocabulary, Dict]:
    """Build train / validation / test loaders and the vocabulary.

    The validation split is carved out of train (default 22,500 / 2,500). The
    test set is never used for tuning.
    """
    import numpy as np

    ds = load_imdb(cache_dir=cache_dir)
    train_texts = ds["train"]["text"]
    train_labels = ds["train"]["label"]
    test_texts = ds["test"]["text"]
    test_labels = ds["test"]["label"]

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(train_texts))
    n_val = int(len(train_texts) * val_fraction)
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    tr_texts = [train_texts[i] for i in train_idx]
    tr_labels = [train_labels[i] for i in train_idx]
    va_texts = [train_texts[i] for i in val_idx]
    va_labels = [train_labels[i] for i in val_idx]

    vocab = Vocabulary.build(tr_texts, max_size=vocab_size, min_freq=min_freq)
    if vocab_path:
        vocab.save(vocab_path)

    train_ds = IMDbDataset(tr_texts, tr_labels, vocab, max_len, truncation)
    val_ds = IMDbDataset(va_texts, va_labels, vocab, max_len, truncation)
    test_ds = IMDbDataset(test_texts, test_labels, vocab, max_len, truncation)

    collate = build_collate_fn(sequence_targets=False)
    generator = torch.Generator().manual_seed(seed)

    from .utils import seed_worker

    common = dict(
        batch_size=batch_size,
        collate_fn=collate,
        num_workers=num_workers,
        worker_init_fn=seed_worker,
        # Spawned workers re-import torch and re-receive the dataset every time
        # a loader is iterated -- several seconds per epoch on Windows. Keep
        # them alive instead. Data order is unaffected: shuffling happens in
        # the main process, workers only collate.
        persistent_workers=num_workers > 0,
    )
    train_loader = DataLoader(train_ds, shuffle=True, generator=generator, **common)
    val_loader = DataLoader(val_ds, shuffle=False, **common)
    test_loader = DataLoader(test_ds, shuffle=False, **common)

    stats = {
        "vocab_size": len(vocab),
        "train_size": len(train_ds),
        "val_size": len(val_ds),
        "test_size": len(test_ds),
        "length_stats": train_ds.length_stats(),
    }
    return train_loader, val_loader, test_loader, vocab, stats


def make_synthetic_loaders(
    task: str = "reverse",
    num_train: int = 4096,
    num_test: int = 512,
    seq_len: int = 12,
    num_symbols: int = 10,
    batch_size: int = 64,
    seed: int = 0,
    fixed_length: bool = True,
) -> Tuple[DataLoader, DataLoader, int]:
    """Loaders for a synthetic task. Returns ``(train, test, vocab_size)``."""
    train_ds = SyntheticSequenceDataset(
        task, num_train, seq_len, num_symbols, seed=seed, fixed_length=fixed_length
    )
    test_ds = SyntheticSequenceDataset(
        task, num_test, seq_len, num_symbols, seed=seed + 1, fixed_length=fixed_length
    )
    collate = build_collate_fn(sequence_targets=True)
    generator = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate, generator=generator
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate
    )
    return train_loader, test_loader, train_ds.vocab_size
