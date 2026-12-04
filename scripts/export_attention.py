#!/usr/bin/env python3
"""Export attention matrices as JSON for the GitHub Pages demo.

    python scripts/export_attention.py --checkpoint results/model.pt --num-reviews 20

Produces ``docs/data/attention.json``, which the viewer page reads. This is the
low-effort route from the plan: precomputed JSON plus a D3/Plotly viewer
satisfies the github.io deliverable completely, and leaves live in-browser
inference (ONNX Runtime Web) as a stretch goal.

Payload size: 20 reviews x 40 tokens x 2 layers x 4 heads x 40 x 40 floats is
roughly 100-150 KB per review at 3 significant figures, which loads instantly.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from attn.data import Vocabulary, build_collate_fn  # noqa: E402
from attn.utils import get_device  # noqa: E402


def round_matrix(mat: torch.Tensor, places: int = 4) -> List[List[float]]:
    """Round to keep the JSON small. 4 places is far below plotting resolution."""
    return [[round(float(v), places) for v in row] for row in mat]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, help="torch.save'd state dict")
    p.add_argument("--vocab", required=True, help="vocabulary JSON from training")
    p.add_argument("--num-reviews", type=int, default=20)
    p.add_argument("--max-tokens", type=int, default=40)
    p.add_argument("--out", default=str(ROOT / "docs" / "data" / "attention.json"))
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--csv", default=None,
                   help="local IMDb CSV, for environments without Hugging Face")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    device = get_device(args.device)
    vocab = Vocabulary.load(args.vocab)

    from attn.data import IMDbDataset, load_imdb
    from attn.modules import AttentionClassifier

    ckpt = torch.load(args.checkpoint, map_location=device)
    cfg = ckpt.get("config", {})
    model = AttentionClassifier(
        vocab_size=len(vocab),
        d_model=cfg.get("d_model", 128),
        num_heads=cfg.get("num_heads", 4),
        num_layers=cfg.get("num_layers", 2),
        max_len=cfg.get("max_len", 256),
        dropout=0.0,
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    if args.csv:
        from attn.imdb_csv import load_imdb_csv

        all_texts, all_labels, _ = load_imdb_csv(args.csv)
        # Take from the tail: the split in make_imdb_csv_loaders draws the test
        # set by a seeded shuffle, so no slice is exactly "held out" here. These
        # are for display, not for measuring anything.
        texts = all_texts[-args.num_reviews * 3:]
        labels = all_labels[-args.num_reviews * 3:]
    else:
        ds = load_imdb(cache_dir=args.cache_dir)
        texts = ds["test"]["text"][: args.num_reviews * 3]
        labels = ds["test"]["label"][: args.num_reviews * 3]

    # Prefer short reviews: a 40-token excerpt of a 600-token review is a
    # misleading picture of what the model saw.
    dataset = IMDbDataset(texts, labels, vocab, max_len=args.max_tokens)
    order = sorted(range(len(dataset)), key=lambda i: abs(len(dataset.sequences[i]) - args.max_tokens))
    chosen = order[: args.num_reviews]

    collate = build_collate_fn(sequence_targets=False)
    payload: Dict = {
        "meta": {
            "num_layers": len(model.encoder.layers),
            "num_heads": model.encoder.layers[0].self_attn.num_heads,
            "max_tokens": args.max_tokens,
            "note": (
                "Attention weights describe the computation, not a causal "
                "explanation of the prediction. See Jain & Wallace (2019) and "
                "Wiegreffe & Pinter (2019)."
            ),
        },
        "reviews": [],
    }

    for idx in chosen:
        batch = collate([dataset[idx]])
        input_ids, pad_mask, label = (t.to(device) for t in batch)

        with torch.no_grad():
            logits, attentions = model(input_ids, pad_mask, need_weights=True)

        n = int((~pad_mask[0]).sum())
        tokens = vocab.decode(input_ids[0, :n].tolist())
        probs = torch.softmax(logits[0], dim=-1)

        payload["reviews"].append({
            "tokens": tokens,
            "label": int(label.item()),
            "predicted": int(logits[0].argmax().item()),
            "confidence": round(float(probs.max()), 4),
            "layers": [
                {"layer": li, "heads": [round_matrix(attn[0, h, :n, :n])
                                        for h in range(attn.shape[1])]}
                for li, attn in enumerate(attentions)
            ],
        })

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        json.dump(payload, fh, separators=(",", ":"))

    size_kb = out.stat().st_size / 1024
    print(f"wrote {len(payload['reviews'])} reviews -> {out} ({size_kb:.0f} KB)")
    print("Serve docs/ with GitHub Pages; the viewer reads data/attention.json.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
