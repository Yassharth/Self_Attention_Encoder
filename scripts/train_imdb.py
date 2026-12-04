#!/usr/bin/env python3
"""Train the encoder on IMDb sentiment classification.

    python scripts/train_imdb.py --config configs/base.yaml

What counts as a correct result
-------------------------------
    83-88%      expected band for a 2-layer model from random embeddings
    below 80%   likely a bug: missing pad mask, unmasked pooling,
                batch_first confusion, or truncation too short
    exactly 50% constant predictions -- check the loss and label balance
    above 89%   check for test leakage before celebrating

For context: bag-of-words reached 88.89% in the original IMDb paper, NBSVM with
bigrams 91.22%, and fine-tuned BERT exceeds 94%. The TF-IDF baseline in
``scripts/baseline.py`` will probably beat this model. That is the correct
result for this setting, and reporting it honestly reads as maturity.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from attn.data import make_imdb_loaders  # noqa: E402
from attn.train import train_classifier  # noqa: E402
from attn.utils import get_device, load_config  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--tag", default=None)
    p.add_argument("--cache-dir", default=None, help="Hugging Face datasets cache")
    p.add_argument("--save-figures", action="store_true",
                   help="write loss curve and attention heatmaps to figures/")
    p.add_argument("--save-checkpoint", action="store_true",
                   help="write results/model_<tag>_seed<n>.pt, which "
                        "scripts/export_attention.py needs to rebuild the demo page")
    args = p.parse_args()

    cfg = load_config(args.config, seed=args.seed, epochs=args.epochs, tag=args.tag)
    device = get_device(args.device)
    print(f"device: {device}   config: {cfg.tag}   seed: {cfg.seed}")

    print("\nbuilding data pipeline...")
    train_loader, val_loader, test_loader, vocab, stats = make_imdb_loaders(
        vocab_size=cfg.vocab_size,
        min_freq=cfg.min_freq,
        max_len=cfg.max_len,
        batch_size=cfg.batch_size,
        truncation=cfg.truncation,
        seed=cfg.seed,
        num_workers=cfg.num_workers,
        cache_dir=args.cache_dir,
        vocab_path=str(ROOT / "results" / f"vocab_{cfg.tag}.json"),
    )

    ls = stats["length_stats"]
    print(f"  vocab {stats['vocab_size']:,}   "
          f"train {stats['train_size']:,}  val {stats['val_size']:,}  "
          f"test {stats['test_size']:,}")
    print(f"  review length: mean {ls['mean']:.0f}  median {ls['median']:.0f}  "
          f"p95 {ls['p95']:.0f}  max {ls['max']}")
    print(f"  truncated at max_len={ls['max_len']}: "
          f"{ls['frac_truncated_at_max_len']:.1%} of reviews")

    print("\ntraining...")
    result = train_classifier(
        cfg, train_loader, val_loader, test_loader,
        vocab_size=len(vocab), device=device,
        save_name=f"imdb_{cfg.tag}_seed{cfg.seed}",
    )

    acc = result.get("test_acc", 0.0)
    print(f"\n  parameters: {result['num_parameters']:,}")
    print(f"  test accuracy: {acc:.4f}")
    if acc < 0.80:
        print("  WARNING: below the expected band. Check the padding mask, the "
              "pooling mask, and that batch_first is consistent.")
    elif acc > 0.89:
        print("  NOTE: above the expected band for a from-scratch 2-layer model. "
              "Verify there is no test leakage.")
    else:
        print("  Inside the expected 83-88% band.")

    if args.save_checkpoint:
        ckpt = ROOT / "results" / f"model_{cfg.tag}_seed{cfg.seed}.pt"
        torch.save(
            {"state_dict": result["model"].state_dict(), "config": cfg.to_dict()},
            ckpt,
        )
        vocab_path = ROOT / "results" / f"vocab_{cfg.tag}.json"
        print(f"  checkpoint -> {ckpt}")
        print("\n  rebuild the demo page with:")
        print(f"    python scripts/export_attention.py \\\n           --checkpoint {ckpt} \\\n           --vocab {vocab_path}")

    if args.save_figures:
        _save_figures(result["model"], test_loader, vocab, cfg, device, result)
    return 0


def _save_figures(model, loader, vocab, cfg, device, result) -> None:
    """Loss curve plus per-head attention on one real review."""
    from attn.viz import plot_head_grid, plot_loss_curves

    figures = ROOT / "figures"
    plot_loss_curves(
        {cfg.tag: result["history"]},
        figures / f"loss_{cfg.tag}_seed{cfg.seed}.png",
        title=f"IMDb training loss ({cfg.tag})",
    )

    input_ids, pad_mask, _ = next(iter(loader))
    input_ids, pad_mask = input_ids[:1].to(device), pad_mask[:1].to(device)
    model.eval()
    with torch.no_grad():
        _, attentions = model(input_ids, pad_mask, need_weights=True)

    if attentions:
        tokens = vocab.decode(input_ids[0].tolist())
        for layer_idx, attn in enumerate(attentions):
            plot_head_grid(
                attn[0], tokens,
                figures / f"attention_{cfg.tag}_layer{layer_idx}.png",
                title=f"Layer {layer_idx} attention after training ({cfg.tag})",
            )
        print(f"  figures -> {figures}")


if __name__ == "__main__":
    raise SystemExit(main())
