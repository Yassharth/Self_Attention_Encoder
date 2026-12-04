#!/usr/bin/env python3
"""Generate the architecture diagram and block summary (Task 2 deliverables).

    python scripts/architecture_diagram.py

Writes:
    figures/architecture.svg       the block diagram
    figures/architecture.png       raster copy, for slides
    docs/block_summary.txt         torchinfo per-layer table

The SVG is emitted by code rather than drawn by hand so that it stays in sync
with the model: change ``d_model`` in the config and the shapes printed on the
diagram change with it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from attn.modules import AttentionClassifier  # noqa: E402
from attn.utils import count_parameters, load_config  # noqa: E402

# Palette shared with the decks, so figures and slides look like one project.
INK = "#14181F"
QUIET = "#4F5661"
LINE = "#DEDCD4"
BLUE = "#2B5F86"
ORANGE = "#C0531F"
PAPER = "#FBFBF8"
PANEL = "#FFFFFF"
TINT = "#ECEAE3"


def esc(text: str) -> str:
    return (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def box(x, y, w, h, fill=PANEL, stroke=LINE, width=1.25, rx=8) -> str:
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{width}"/>')


def text(x, y, content, size=13, fill=INK, weight="400", anchor="middle",
         family="'IBM Plex Sans', Arial, sans-serif") -> str:
    return (f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" '
            f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">'
            f'{esc(content)}</text>')


def mono(x, y, content, size=11, fill=QUIET, anchor="middle") -> str:
    return text(x, y, content, size=size, fill=fill, anchor=anchor,
                family="'JetBrains Mono', 'Courier New', monospace")


def arrow(x1, y1, x2, y2) -> str:
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{QUIET}" '
            f'stroke-width="1.25" marker-end="url(#arrow)"/>')


def build_svg(cfg, vocab_size: int, n_params: int) -> str:
    d = cfg.d_model
    ff = cfg.dim_feedforward
    H = cfg.num_heads
    L = cfg.max_len
    d_k = d // H

    W, Hgt = 1000, 944
    cx = 290               # centre of the main column
    bw, bh = 300, 52       # main block size
    parts: list[str] = []

    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {Hgt}" '
        f'width="{W}" height="{Hgt}" role="img" '
        f'aria-label="Mini-Transformer encoder architecture">'
    )
    parts.append(
        '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" '
        'markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        f'<path d="M0 0L10 5L0 10z" fill="{QUIET}"/></marker></defs>'
    )
    parts.append(f'<rect width="{W}" height="{Hgt}" fill="{PAPER}"/>')

    # --- title ---
    parts.append(text(40, 46, "Mini-Transformer Encoder", size=24,
                      weight="600", anchor="start"))
    parts.append(text(40, 70,
                      f"d_model {d} · {H} heads (d_k {d_k}) · {cfg.num_layers} layers · "
                      f"FFN {ff} · {n_params:,} parameters",
                      size=13, fill=QUIET, anchor="start"))

    y = 104

    def block(label, shape, fill=PANEL, stroke=LINE, width=1.25, note=None):
        nonlocal y
        parts.append(box(cx - bw / 2, y, bw, bh, fill, stroke, width))
        parts.append(text(cx, y + 23, label, size=14, weight="600"))
        parts.append(mono(cx, y + 40, shape))
        if note:
            parts.append(text(cx + bw / 2 + 16, y + 30, note, size=11.5,
                              fill=QUIET, anchor="start"))
        y += bh
        parts.append(arrow(cx, y, cx, y + 26))
        y += 26

    block("Token ids", f"(N, {L})", note="right-padded, pad id 0")
    block("Embedding", f"(N, {L}, {d})",
          note=f"vocab {vocab_size:,} × {d}")
    block("+ Positional encoding", f"(N, {L}, {d})",
          note="sinusoidal (buffer) | learned | none")

    # --- the encoder block, drawn expanded ---
    stack_top = y
    stack_h = 334
    parts.append(box(cx - bw / 2 - 42, stack_top, bw + 84, stack_h,
                     TINT, BLUE, 1.5, rx=12))
    parts.append(text(cx - bw / 2 - 26, stack_top + 26,
                      f"Encoder block  × {cfg.num_layers}", size=15,
                      weight="600", fill=BLUE, anchor="start"))
    parts.append(text(cx + bw / 2 + 26, stack_top + 26, "pre-norm",
                      size=11.5, fill=BLUE, anchor="end"))

    inner_y = stack_top + 44
    ibw, ibh = 258, 44

    def inner(label, shape, accent=False):
        nonlocal inner_y
        parts.append(box(cx - ibw / 2, inner_y, ibw, ibh, PANEL,
                         ORANGE if accent else LINE, 1.5 if accent else 1.25))
        parts.append(text(cx, inner_y + 19, label, size=12.5, weight="600"))
        parts.append(mono(cx, inner_y + 34, shape, size=10.5))
        inner_y += ibh + 18

    inner("LayerNorm", f"(N, {L}, {d})")
    inner("Multi-Head Self-Attention", f"(N, {H}, {L}, {L}) scores", accent=True)
    inner("LayerNorm", f"(N, {L}, {d})")
    inner("Feed-forward + GELU", f"{d} → {ff} → {d}")

    # residual arcs around attention and FFN
    left = cx - ibw / 2 - 22
    for top, bottom, label in [
        (stack_top + 44, stack_top + 44 + 2 * (ibh + 18) - 18, "residual"),
        (stack_top + 44 + 2 * (ibh + 18),
         stack_top + 44 + 4 * (ibh + 18) - 18, "residual"),
    ]:
        parts.append(
            f'<path d="M{cx - ibw / 2} {top + 6} H{left} V{bottom} '
            f'H{cx - ibw / 2}" fill="none" stroke="{ORANGE}" '
            f'stroke-width="1.25" stroke-dasharray="4 4" '
            f'marker-end="url(#arrow)"/>'
        )
        parts.append(text(left - 6, (top + bottom) / 2, label, size=10.5,
                          fill=ORANGE, anchor="end"))

    y = stack_top + stack_h
    parts.append(arrow(cx, y, cx, y + 26))
    y += 26

    block("Final LayerNorm", f"(N, {L}, {d})", note="pre-norm only")
    block("Masked mean pool", f"(N, {d})",
          note="sum(h·m) / sum(m) — not a plain mean")

    # final block, no trailing arrow
    parts.append(box(cx - bw / 2, y, bw, bh, PANEL, BLUE, 1.5))
    parts.append(text(cx, y + 23, "Linear classifier", size=14, weight="600"))
    parts.append(mono(cx, y + 40, f"{d} → {cfg.num_classes}"))

    # --- side panel: the reshape chain ---
    px, pw = 660, 300
    py = 104
    parts.append(box(px, py, pw, 420, PANEL, LINE))
    parts.append(text(px + 20, py + 30, "Inside attention: the reshape chain",
                      size=13.5, weight="600", anchor="start"))
    parts.append(text(px + 20, py + 50,
                      "no Python loop over heads", size=11, fill=QUIET,
                      anchor="start"))

    steps = [
        ("x", f"(N, {L}, {d})", ""),
        (".view(N, L, H, d_k)", f"(N, {L}, {H}, {d_k})", "metadata"),
        (".transpose(1, 2)", f"(N, {H}, {L}, {d_k})", "stride swap"),
        ("Q @ K.T / sqrt(d_k)", f"(N, {H}, {L}, {L})", "batched GEMM"),
        ("softmax(-1) @ V", f"(N, {H}, {L}, {d_k})", "batched GEMM"),
        (".transpose(1,2)", f"(N, {L}, {H}, {d_k})", "non-contiguous"),
        (".contiguous()", f"(N, {L}, {H}, {d_k})", "THE ONE COPY"),
        (".view(N, L, E)", f"(N, {L}, {d})", "metadata"),
        ("out_proj", f"(N, {L}, {d})", "one GEMM"),
    ]
    sy = py + 76
    for op, shape, cost in steps:
        hot = cost == "THE ONE COPY"
        parts.append(mono(px + 20, sy, op, size=10.5,
                          fill=ORANGE if hot else INK, anchor="start"))
        parts.append(mono(px + pw - 20, sy, shape, size=10,
                          fill=QUIET, anchor="end"))
        sy += 14
        if cost:
            parts.append(text(px + 20, sy, cost, size=9.5,
                              fill=ORANGE if hot else QUIET, anchor="start"))
            sy += 18
        else:
            sy += 4

    # --- side panel: parameter budget ---
    qy = py + 444
    parts.append(box(px, qy, pw, 160, PANEL, LINE))
    parts.append(text(px + 20, qy + 28, "Parameter budget", size=13.5,
                      weight="600", anchor="start"))
    emb = vocab_size * d
    attn_block = 4 * d * d + 4 * d
    ffn_block = 2 * d * ff + d + ff
    rows = [
        ("Embedding", emb),
        (f"Attention × {cfg.num_layers}", attn_block * cfg.num_layers),
        (f"Feed-forward × {cfg.num_layers}", ffn_block * cfg.num_layers),
        ("Classifier + norms", n_params - emb
         - attn_block * cfg.num_layers - ffn_block * cfg.num_layers),
    ]
    ry = qy + 54
    for label, count in rows:
        share = count / n_params
        parts.append(text(px + 20, ry, label, size=11, anchor="start"))
        parts.append(mono(px + pw - 20, ry, f"{count:>10,}  {share:5.1%}",
                          size=10, anchor="end"))
        ry += 15
        parts.append(f'<rect x="{px + 20}" y="{ry - 9}" '
                     f'width="{(pw - 40) * share:.1f}" height="4" rx="2" '
                     f'fill="{BLUE if share > 0.1 else ORANGE}"/>')
        ry += 12

    parts.append(text(px + 20, qy + 148,
                      f"Attention is {attn_block * cfg.num_layers / n_params:.1%} "
                      f"of the model; the embedding dominates.",
                      size=10, fill=QUIET, anchor="start"))

    parts.append("</svg>")
    return "\n".join(parts)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    p.add_argument("--vocab-size", type=int, default=25_000)
    args = p.parse_args()

    cfg = load_config(args.config)
    model = AttentionClassifier(
        vocab_size=args.vocab_size,
        d_model=cfg.d_model, num_heads=cfg.num_heads,
        num_layers=cfg.num_layers, dim_feedforward=cfg.dim_feedforward,
        dropout=cfg.dropout, max_len=cfg.max_len,
        num_classes=cfg.num_classes, pos_encoding=cfg.pos_encoding,
        norm_first=cfg.norm_first,
    )
    n_params = count_parameters(model)

    figures = ROOT / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    svg_path = figures / "architecture.svg"
    svg_path.write_text(build_svg(cfg, args.vocab_size, n_params))
    print(f"  {svg_path}")

    # --- raster copy for slides ---
    try:
        import cairosvg  # noqa: F401

        cairosvg.svg2png(url=str(svg_path), write_to=str(figures / "architecture.png"),
                         scale=2.0)
        print(f"  {figures / 'architecture.png'}")
    except Exception:
        print("  (PNG skipped: install cairosvg, or export the SVG from a browser)")

    # --- block summary ---
    out = ROOT / "docs" / "block_summary.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        from torchinfo import summary

        ids = torch.randint(2, args.vocab_size, (2, cfg.max_len))
        mask = torch.zeros(2, cfg.max_len, dtype=torch.bool)
        info = summary(
            model, input_data=(ids, mask), depth=4, verbose=0,
            col_names=("input_size", "output_size", "num_params"),
            row_settings=("var_names",),
        )
        out.write_text(str(info))
        print(f"  {out}")
    except ImportError:
        out.write_text(
            "torchinfo not installed.\n\n"
            "  pip install torchinfo\n"
            "  python scripts/architecture_diagram.py\n\n"
            f"Total parameters: {n_params:,}\n"
        )
        print("  (block summary skipped: pip install torchinfo)")

    print(f"\n  model: {n_params:,} parameters")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
