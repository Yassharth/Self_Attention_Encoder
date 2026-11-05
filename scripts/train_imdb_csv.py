#!/usr/bin/env python3
"""Train on IMDb from a local CSV, for environments that cannot reach Hugging Face.

    python scripts/train_imdb_csv.py --csv path/to/IMDB-Dataset.csv

Identical to ``train_imdb.py`` except for where the data comes from. See
``attn/imdb_csv`` for the two caveats that must accompany any number produced
this way: the split is local rather than Maas et al.'s official one, and
duplicate reviews are removed before splitting to prevent leakage.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from attn.imdb_csv import make_imdb_csv_loaders  # noqa: E402
from attn.train import train_classifier  # noqa: E402
from attn.utils import get_device, load_config  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", required=True)
    p.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--tag", default=None)
    p.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    p.add_argument("--save-figures", action="store_true")
    p.add_argument("--save-checkpoint", action="store_true")
    args = p.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)

    cfg = load_config(args.config, seed=args.seed, epochs=args.epochs, tag=args.tag)
    device = get_device(args.device)
    print(f"device {device} | threads {torch.get_num_threads()} | "
          f"config {cfg.tag} | seed {cfg.seed}", flush=True)

    train_loader, val_loader, test_loader, vocab, stats = make_imdb_csv_loaders(
        args.csv,
        vocab_size=cfg.vocab_size,
        min_freq=cfg.min_freq,
        max_len=cfg.max_len,
        batch_size=cfg.batch_size,
        truncation=cfg.truncation,
        seed=cfg.seed,
        vocab_path=str(ROOT / "results" / f"vocab_{cfg.tag}.json"),
    )

    ls = stats["length_stats"]
    print(f"\n  kept {stats['rows_kept']:,} reviews "
          f"({stats['duplicates_removed']} duplicates removed)")
    print(f"  train {stats['train_size']:,}  val {stats['val_size']:,}  "
          f"test {stats['test_size']:,}   vocab {stats['vocab_size']:,}")
    print(f"  length: mean {ls['mean']:.0f}  median {ls['median']:.0f}  "
          f"p95 {ls['p95']:.0f}  max {ls['max']}")
    print(f"  truncated at {cfg.max_len}: {ls['frac_truncated_at_max_len']:.1%}")
    print(f"  NOTE: {stats['note']}\n", flush=True)

    result = train_classifier(
        cfg, train_loader, val_loader, test_loader,
        vocab_size=len(vocab), device=device,
        save_name=f"imdb_csv_{cfg.tag}_seed{cfg.seed}",
    )

    acc = result.get("test_acc", 0.0)
    print(f"\n  parameters     {result['num_parameters']:,}")
    print(f"  test accuracy  {acc:.4f}")
    print(f"  wall clock     {result['train_seconds'] / 60:.1f} min")

    if acc < 0.80:
        print("\n  BELOW the expected 83-88% band. Check the padding mask, the "
              "pooling mask, batch_first consistency, and truncation length.")
    elif acc > 0.89:
        print("\n  ABOVE the expected band for a from-scratch 2-layer model. "
              "Verify there is no leakage (duplicates, or vocab built on test).")
    else:
        print("\n  Inside the expected 83-88% band for a from-scratch "
              "2-layer encoder.")

    if args.save_checkpoint:
        ckpt = ROOT / "results" / f"model_{cfg.tag}_seed{cfg.seed}.pt"
        torch.save(
            {"state_dict": result["model"].state_dict(), "config": cfg.to_dict()},
            ckpt,
        )
        print(f"  checkpoint -> {ckpt}")

    if args.save_figures:
        from attn.viz import plot_head_grid, plot_loss_curves

        figures = ROOT / "figures"
        plot_loss_curves(
            {cfg.tag: result["history"]},
            figures / f"loss_imdb_{cfg.tag}.png",
            title=f"IMDb training loss ({cfg.tag})",
        )
        input_ids, pad_mask, _ = next(iter(test_loader))
        model = result["model"].eval()
        with torch.no_grad():
            _, attentions = model(
                input_ids[:1].to(device), pad_mask[:1].to(device), need_weights=True
            )
        if attentions:
            tokens = vocab.decode(input_ids[0].tolist())
            for li, attn in enumerate(attentions):
                plot_head_grid(
                    attn[0], tokens,
                    figures / f"imdb_attention_layer{li}.png",
                    title=f"IMDb layer {li} attention after training",
                )
        print(f"  figures -> {figures}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
