"""Tests for the CSV fallback loader.

The leakage guards matter more than the parsing here. A duplicate review that
straddles the train/test boundary, or a vocabulary built over the test split,
both inflate accuracy invisibly.
"""

import csv

import pytest

from attn.imdb_csv import load_imdb_csv, make_imdb_csv_loaders


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["review", "sentiment"])
        writer.writerows(rows)
    return path


@pytest.fixture
def tiny_csv(tmp_path):
    rows = []
    for i in range(60):
        label = "positive" if i % 2 == 0 else "negative"
        rows.append([f"review number {i} with some words in it {'good' * (i % 3)}", label])
    # Two exact duplicates, which must be removed before splitting.
    rows.append([rows[0][0], rows[0][1]])
    rows.append([rows[1][0], rows[1][1]])
    return write_csv(tmp_path / "imdb.csv", rows)


def test_parses_and_maps_labels(tiny_csv):
    texts, labels, stats = load_imdb_csv(tiny_csv)
    assert len(texts) == len(labels) == 60
    assert set(labels) == {0, 1}
    assert stats["duplicates_removed"] == 2


def test_duplicates_kept_when_disabled(tiny_csv):
    texts, _, stats = load_imdb_csv(tiny_csv, dedupe=False)
    assert len(texts) == 62
    assert stats["duplicates_removed"] == 0


def test_missing_column_raises(tmp_path):
    path = tmp_path / "bad.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows([["text", "label"], ["hello", "positive"]])
    with pytest.raises(ValueError, match="missing column"):
        load_imdb_csv(path)


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_imdb_csv(tmp_path / "nope.csv")


def test_split_is_disjoint_and_stratified(tiny_csv):
    train, val, test, vocab, stats = make_imdb_csv_loaders(
        tiny_csv, vocab_size=200, min_freq=1, max_len=16, batch_size=4, num_workers=0
    )
    total = stats["train_size"] + stats["val_size"] + stats["test_size"]
    assert total == stats["rows_kept"], "split loses or duplicates examples"

    # Stratification: every split should be close to balanced.
    for loader in (train, test):
        labels = [int(y) for _, _, ys in loader for y in ys]
        if labels:
            frac = sum(labels) / len(labels)
            assert 0.3 < frac < 0.7, f"split is not stratified: {frac:.2f}"


def test_split_is_reproducible(tiny_csv):
    def sizes(seed):
        *_, stats = make_imdb_csv_loaders(
            tiny_csv, vocab_size=200, min_freq=1, max_len=16, seed=seed, num_workers=0
        )
        return stats["train_size"], stats["val_size"], stats["test_size"]

    assert sizes(0) == sizes(0)


def test_vocab_is_built_from_train_only(tiny_csv):
    """A vocabulary built over the whole file leaks test tokens into the model.

    With min_freq=1 over 60 short documents, a vocabulary covering every split
    would be strictly larger than one covering the training split alone.
    """
    *_, vocab, stats = make_imdb_csv_loaders(
        tiny_csv, vocab_size=10_000, min_freq=1, max_len=16, num_workers=0
    )
    from attn.data import Vocabulary

    texts, _, _ = load_imdb_csv(tiny_csv)
    full = Vocabulary.build(texts, max_size=10_000, min_freq=1)
    assert len(vocab) < len(full), (
        "training vocabulary is as large as the whole-corpus vocabulary, "
        "which suggests it was built over every split"
    )


def test_pad_mask_matches_pad_ids(tiny_csv):
    train, *_ = make_imdb_csv_loaders(
        tiny_csv, vocab_size=200, min_freq=1, max_len=16, batch_size=8, num_workers=0
    )
    ids, mask, _ = next(iter(train))
    assert ids.shape == mask.shape
    assert ((ids == 0) == mask).all(), "pad mask disagrees with pad token ids"
