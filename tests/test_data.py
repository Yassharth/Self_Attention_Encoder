"""Data-loading guards: worker compatibility and seed-controlled data order.

Both bugs these tests pin down were silent in the rest of the suite, which only
ever builds loaders with ``num_workers=0`` and only ever runs one training job
per loader.
"""

import pickle

import torch
from torch.utils.data import DataLoader

from attn.data import IMDbDataset, SyntheticSequenceDataset, Vocabulary, build_collate_fn
from attn.train import train_classifier
from attn.utils import Config


def test_collate_fn_survives_pickling():
    """Spawned DataLoader workers (Windows, macOS, Python 3.14+ Linux) pickle
    the collate function. A closure cannot be pickled; the class can."""
    collate = build_collate_fn(sequence_targets=True)
    clone = pickle.loads(pickle.dumps(collate))

    batch = [([2, 3, 4], [4, 3, 2]), ([5, 6], [6, 5])]
    for a, b in zip(collate(batch), clone(batch)):
        assert torch.equal(a, b)


def test_loader_runs_with_spawned_workers():
    """The real failure, end to end: two workers, first batch."""
    ds = SyntheticSequenceDataset("reverse", num_samples=32, seq_len=6)
    loader = DataLoader(
        ds, batch_size=8, num_workers=2, collate_fn=build_collate_fn(sequence_targets=True)
    )
    batches = list(loader)
    assert len(batches) == 4
    assert batches[0][0].shape == (8, 6)


def _tiny_loader():
    texts = [f"word{i % 7} word{i % 5} token{i % 3} filler" for i in range(48)]
    labels = [i % 2 for i in range(48)]
    vocab = Vocabulary.build(texts, max_size=100, min_freq=1)
    ds = IMDbDataset(texts, labels, vocab, max_len=8)
    loader = DataLoader(
        ds, batch_size=8, shuffle=True, collate_fn=build_collate_fn(),
        generator=torch.Generator().manual_seed(123),
    )
    return loader, len(vocab)


def test_data_order_is_set_by_the_run_seed(tmp_path):
    """A run's result must not depend on how many runs used the loader before.

    The ablation runner builds its loaders once and shares them across all 50+
    runs. The shuffle generator lives on the loader, so unless training
    re-seeds it, seed k in one arm sees a different data order from seed k in
    the next -- the seeds are not paired, and a resumed grid does not reproduce
    an uninterrupted one.
    """
    loader, vocab_size = _tiny_loader()
    cfg = Config(
        d_model=16, num_heads=2, num_layers=1, max_len=8, epochs=1,
        dropout=0.0, seed=3, out_dir=str(tmp_path), num_workers=0,
    )

    def step_losses():
        result = train_classifier(
            cfg, loader, None, None, vocab_size=vocab_size,
            device=torch.device("cpu"), verbose=False,
        )
        return result["history"][0]["step_losses"]

    first = step_losses()
    for _ in range(3):  # advance the loader's generator, as earlier runs would
        list(loader)
    second = step_losses()

    assert first == second
