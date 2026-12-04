#!/usr/bin/env python3
"""Build the Task 4 and Task 5 tables and figures from ``results/*.json``.

    python scripts/summarize_results.py

Writes ``results/summary.md`` (every table the reports quote) and three
figures: ``figures/scaling.png``, ``figures/loss_heads.png`` and
``figures/loss_padding.png``. Nothing here is typed by hand, so a number in the
report can always be traced to the JSON it came from.

Statistics
----------
Every ablation arm runs the same five seeds, and since the data order is tied
to the seed, seed k sees identical initialisation *and* identical batches in
every arm. That makes the comparison paired: for each seed, take the
difference from the reference arm, then report the mean difference with a 95%
t-interval over seeds (df = n - 1). Pairing removes the seed-to-seed variance
the arms share, which is why it is more sensitive than comparing two means.

The binomial noise floor (95% half-width of a single accuracy measured on the
test set) is printed alongside, as the repository's runner does.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

# Reference arm for each group: the paired differences are taken against it.
GROUPS: Dict[str, Dict] = {
    "padding": {
        "ref": "pad_both",
        "arms": ["pad_both", "pad_nomask", "pad_nopool", "pad_neither"],
        "labels": {
            "pad_both": "A: mask + masked mean",
            "pad_nomask": "B: no mask + masked mean",
            "pad_nopool": "C: mask + plain mean",
            "pad_neither": "D: no mask + plain mean",
        },
    },
    "heads": {
        "ref": "heads_4",
        "arms": ["heads_2", "heads_4", "heads_8"],
        "labels": {"heads_2": "h=2, d_k=64", "heads_4": "h=4, d_k=32", "heads_8": "h=8, d_k=16"},
    },
    "pe": {
        "ref": "pe_sinusoidal",
        "arms": ["pe_sinusoidal", "pe_learned", "pe_none"],
        "labels": {"pe_sinusoidal": "sinusoidal", "pe_learned": "learned", "pe_none": "none"},
    },
    "impl": {
        "ref": "impl_custom",
        "arms": ["impl_custom", "impl_torch_weights", "impl_torch_fast"],
        "labels": {
            "impl_custom": "custom",
            "impl_torch_weights": "torch_weights",
            "impl_torch_fast": "torch_fast",
        },
    },
}

IMPL_COLOURS = {"custom": "#C0531F", "torch_weights": "#2B5F86", "torch_fast": "#2F7D4F"}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_json(path: Path) -> Optional[Dict]:
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def load_runs(label: str) -> List[Dict]:
    """All seeds of one ablation arm, ordered by seed."""
    runs = []
    for path in sorted(RESULTS.glob(f"ablation_{label}_seed*.json")):
        run = load_json(path)
        if run is not None and "test_acc" in run:
            runs.append(run)
    runs.sort(key=lambda r: r["config"]["seed"])
    return runs


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def t_crit(df: int) -> float:
    try:
        from scipy import stats

        return float(stats.t.ppf(0.975, df))
    except ImportError:  # pragma: no cover - scipy ships with scikit-learn
        return {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}.get(df, 1.96)


def binomial_half_width(acc: float, n: int) -> float:
    return 1.96 * math.sqrt(acc * (1 - acc) / n)


def pct(x: float) -> str:
    return f"{100 * x:.2f}"


def mean_std(values: List[float]) -> str:
    if len(values) > 1:
        return f"{pct(np.mean(values))} ± {pct(np.std(values, ddof=1))}"
    return f"{pct(values[0])} (n=1)"


# ---------------------------------------------------------------------------
# Task 4 tables
# ---------------------------------------------------------------------------


def ablation_table(group: str, spec: Dict, lines: List[str]) -> Dict[str, List[float]]:
    ref = spec["ref"]
    runs = {arm: load_runs(arm) for arm in spec["arms"]}
    accs = {arm: [r["test_acc"] for r in rs] for arm, rs in runs.items() if rs}
    if ref not in accs:
        lines.append(f"_No results for `{ref}` yet._\n")
        return accs

    ref_seeds = {r["config"]["seed"]: r["test_acc"] for r in runs[ref]}
    n_test = None
    for rs in runs.values():
        for r in rs:
            n_test = n_test or _test_size(r)
    floor = binomial_half_width(float(np.mean(accs[ref])), n_test) if n_test else None

    lines.append(
        f"| Arm | Params | Test accuracy % (mean ± std) | Δ vs {spec['labels'][ref]} "
        "(paired, pts) | 95% CI (pts) | Verdict |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for arm in spec["arms"]:
        if arm not in accs:
            lines.append(f"| {spec['labels'][arm]} | | _not run_ | | | |")
            continue
        params = runs[arm][0]["num_parameters"]
        row = f"| {spec['labels'][arm]} | {params:,} | {mean_std(accs[arm])} (n={len(accs[arm])}) |"
        if arm == ref:
            lines.append(row + " — | — | reference |")
            continue
        diffs = [
            r["test_acc"] - ref_seeds[r["config"]["seed"]]
            for r in runs[arm]
            if r["config"]["seed"] in ref_seeds
        ]
        if len(diffs) < 2:
            lines.append(row + " | | too few paired seeds |")
            continue
        d_mean = float(np.mean(diffs))
        half = t_crit(len(diffs) - 1) * float(np.std(diffs, ddof=1)) / math.sqrt(len(diffs))
        lo, hi = d_mean - half, d_mean + half
        verdict = "interval includes 0 — no detectable effect" if lo <= 0 <= hi else (
            "worse than reference" if hi < 0 else "better than reference"
        )
        lines.append(
            row + f" {100 * d_mean:+.2f} | [{100 * lo:+.2f}, {100 * hi:+.2f}] | {verdict} |"
        )

    lines.append("")
    if floor is not None:
        lines.append(
            f"Test set: n = {n_test:,}. Binomial 95% half-width at the reference accuracy: "
            f"±{100 * floor:.2f} points (one run's measurement noise). Paired intervals use "
            f"t({len(accs[ref]) - 1}) over seeds."
        )
    lines.append("")
    return accs


def _test_size(run: Dict) -> Optional[int]:
    # Official Hugging Face split: 25,000 test reviews. Recorded by the runners.
    for name in ("ablations.json", "padding_invariance.json"):
        summary = load_json(RESULTS / name)
        if summary and "test_size" in summary:
            return int(summary["test_size"])
    return None


def reproducibility_section(lines: List[str]) -> None:
    """The base configuration appears under four names. Same seed, same data
    order, same initialisation -- so the four should agree, up to GPU
    non-determinism (atomic adds in the embedding backward)."""
    same = ["pad_both", "heads_4", "pe_sinusoidal", "impl_custom"]
    by_seed: Dict[int, Dict[str, float]] = {}
    for arm in same:
        for r in load_runs(arm):
            by_seed.setdefault(r["config"]["seed"], {})[arm] = r["test_acc"]
    if not by_seed:
        return
    lines.append("| Seed | " + " | ".join(f"`{a}`" for a in same) + " | Spread (pts) |")
    lines.append("| --- | " + " | ".join("---" for _ in same) + " | --- |")
    for seed in sorted(by_seed):
        vals = by_seed[seed]
        cells = [pct(vals[a]) if a in vals else "" for a in same]
        spread = 100 * (max(vals.values()) - min(vals.values())) if len(vals) > 1 else 0.0
        lines.append(f"| {seed} | " + " | ".join(cells) + f" | {spread:.2f} |")
    lines.append("")


def padding_invariance_section(lines: List[str]) -> None:
    data = load_json(RESULTS / "padding_invariance.json")
    if data is None:
        return
    lines.append(
        f"One seed (seed {data['seed']}, {data['epochs']} epochs) per arm. Every test review "
        f"scored twice: unpadded (batched with reviews of identical length) and right-padded "
        f"to {data['max_len']}. {100 * data['fraction_shorter_than_max_len']:.1f}% of the "
        f"{data['test_size']:,} test reviews are shorter than {data['max_len']} tokens, so "
        "receive padding.\n"
    )
    lines.append("| Arm | Accuracy, unpadded % | Accuracy, padded % | Predictions that flip | "
                 "Flips among padded reviews | Max abs logit change | "
                 "Attention mass on pad keys |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for row in data["rows"].values():
        mass = row["attention_mass_on_pad_keys"]
        lines.append(
            f"| {row['arm']} | {pct(row['test_acc_unpadded'])} | "
            f"{pct(row['test_acc_padded_to_max_len'])} | "
            f"{100 * row['prediction_flip_rate']:.2f}% "
            f"({round(row['prediction_flip_rate'] * data['test_size']):,}) | "
            f"{100 * row['prediction_flip_rate_among_padded_reviews']:.2f}% | "
            f"{row['max_abs_logit_diff']:.2e} | "
            f"{'—' if mass is None else f'{100 * mass:.1f}%'} |"
        )
    lines.append("")


def history_table(arms: List[str], labels: Dict[str, str], lines: List[str]) -> None:
    """Per-epoch train loss, val loss and val accuracy, mean ± std over seeds."""
    lines.append("| Arm | Epoch | Train loss | Val loss | Val accuracy % |")
    lines.append("| --- | --- | --- | --- | --- |")
    for arm in arms:
        runs = load_runs(arm)
        if not runs:
            continue
        n_epochs = min(len(r["history"]) for r in runs)
        for e in range(n_epochs):
            tl = [r["history"][e]["train_loss"] for r in runs]
            vl = [r["history"][e]["val_loss"] for r in runs]
            va = [r["history"][e]["val_acc"] for r in runs]
            lines.append(
                f"| {labels[arm] if e == 0 else ''} | {e + 1} | "
                f"{np.mean(tl):.4f} ± {np.std(tl, ddof=1):.4f} | "
                f"{np.mean(vl):.4f} ± {np.std(vl, ddof=1):.4f} | "
                f"{pct(np.mean(va))} ± {pct(np.std(va, ddof=1))} |"
            )
    lines.append("")


def plot_ablations(all_accs: Dict[str, Dict[str, List[float]]]) -> None:
    """Per-arm accuracy plots, and one figure of paired differences with 95% CIs."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from attn.viz import plot_ablation_bars

    n_test = _test_size({}) or 25_000
    for group, accs in all_accs.items():
        if not accs:
            continue
        labels = GROUPS[group]["labels"]
        best = max(float(np.mean(v)) for v in accs.values())
        plot_ablation_bars(
            {labels[k]: [100 * a for a in v] for k, v in accs.items()},
            FIGURES / f"ablation_{group}.png",
            title=f"Ablation: {group} (IMDb test accuracy, 5 seeds)",
            ylabel="test accuracy (%)",
            noise_floor=100 * binomial_half_width(best, n_test),
        )

    groups = [g for g in GROUPS if all_accs.get(g)]
    fig, axes = plt.subplots(1, len(groups), figsize=(4.2 * len(groups), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, group in zip(axes, groups):
        spec = GROUPS[group]
        ref_runs = {r["config"]["seed"]: r["test_acc"] for r in load_runs(spec["ref"])}
        arms = [a for a in spec["arms"] if a != spec["ref"]]
        for i, arm in enumerate(arms):
            diffs = [100 * (r["test_acc"] - ref_runs[r["config"]["seed"]])
                     for r in load_runs(arm) if r["config"]["seed"] in ref_runs]
            if len(diffs) < 2:
                continue
            m = float(np.mean(diffs))
            half = t_crit(len(diffs) - 1) * float(np.std(diffs, ddof=1)) / math.sqrt(len(diffs))
            ax.errorbar([i], [m], yerr=[[half], [half]], fmt="o", color="#2B5F86",
                        capsize=6, markersize=7, zorder=3)
            ax.scatter(i + np.linspace(-0.15, 0.15, len(diffs)), diffs, s=14,
                       color="#C0531F", alpha=0.8, zorder=2)
        floor = 100 * binomial_half_width(float(np.mean(list(ref_runs.values()))), n_test)
        ax.axhspan(-floor, floor, color="grey", alpha=0.12)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels([spec["labels"][a] for a in arms], rotation=20, ha="right", fontsize=8)
        ax.set_title(f"{group}: vs {spec['labels'][spec['ref']]}", fontsize=9)
        ax.set_xlim(-0.6, len(arms) - 0.4)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("paired Δ test accuracy (points)")
    fig.suptitle("Paired differences over 5 seeds: mean and 95% t-interval (blue), per-seed "
                 "differences (orange); grey band = single-run binomial noise (±95%)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "ablation_deltas.png", dpi=150)
    plt.close(fig)


def plot_step_losses(arms: List[str], labels: Dict[str, str], out: Path, title: str) -> None:
    """Training loss per step, mean over seeds with a ±1 std band, smoothed."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.6))
    window = 50
    kernel = np.ones(window) / window
    epoch_len = None
    for arm in arms:
        runs = load_runs(arm)
        if not runs:
            continue
        curves = []
        for r in runs:
            steps = [x for h in r["history"] for x in h["step_losses"]]
            epoch_len = len(r["history"][0]["step_losses"])
            curves.append(np.convolve(steps, kernel, mode="valid"))
        n = min(len(c) for c in curves)
        arr = np.stack([c[:n] for c in curves])
        mean, std = arr.mean(0), arr.std(0, ddof=1) if len(curves) > 1 else np.zeros(n)
        x = np.arange(n) + window
        line, = ax.plot(x, mean, lw=1.4, label=f"{labels[arm]} (n={len(curves)})")
        ax.fill_between(x, mean - std, mean + std, color=line.get_color(), alpha=0.15)
    if epoch_len:
        for e in range(1, 4):
            ax.axvline(e * epoch_len, color="grey", lw=0.6, ls=":")
    ax.set_xlabel(f"training step ({window}-step moving average; dotted lines = epoch boundaries)")
    ax.set_ylabel("training loss")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Task 5 tables
# ---------------------------------------------------------------------------


def benchmark_tables(payload: Dict, lines: List[str]) -> None:
    rows = payload["rows"]
    impls = ["custom", "torch_weights", "torch_fast"]
    for dtype in ("fp32", "fp16"):
        for mode in ("train", "eval"):
            sel = [r for r in rows if r["dtype"] == dtype and r["mode"] == mode]
            if not sel:
                continue
            what = "training step" if mode == "train" else "inference (eval + inference_mode)"
            lines.append(f"#### {dtype}, {what}\n")
            lines.append(
                "| Seq len | Implementation | Median ms | IQR ms | Speed-up vs custom | "
                "Peak allocated MiB | Memory vs custom |"
            )
            lines.append("| --- | --- | --- | --- | --- | --- | --- |")
            for L in sorted({r["seq_len"] for r in sel}):
                base = next((r for r in sel if r["seq_len"] == L and r["attn_impl"] == "custom"), None)
                for impl in impls:
                    r = next((x for x in sel if x["seq_len"] == L and x["attn_impl"] == impl), None)
                    if r is None:
                        continue
                    if r["oom"]:
                        lines.append(f"| {L} | {impl} | OOM | | | OOM | |")
                        continue
                    iqr = r["p75_ms"] - r["p25_ms"]
                    speed = mem = ""
                    if base is not None and not base["oom"]:
                        speed = f"{base['median_ms'] / r['median_ms']:.2f}×"
                        mem = f"{r['peak_allocated_mib'] / base['peak_allocated_mib']:.2f}×"
                    lines.append(
                        f"| {L} | {impl} | {r['median_ms']:.2f} | {iqr:.2f} | {speed} | "
                        f"{r['peak_allocated_mib']:.0f} | {mem} |"
                    )
            lines.append("")


def fit_exponent(xs: List[float], ys: List[float]) -> float:
    return float(np.polyfit(np.log(xs), np.log(ys), 1)[0])


def scaling_section(payload: Dict, lines: List[str]) -> None:
    """Log-log slopes of peak memory and time against sequence length.

    The model's peak memory includes parameters, optimiser state and
    activations that are linear in L, so the slope over the whole range
    understates the attention term. The *increment* between the two longest
    lengths isolates the growth rate, so both are reported.
    """
    lines.append("| dtype | mode | Implementation | Memory exponent (all L) | "
                 "Memory exponent (last two L) | Time exponent (all L) |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for dtype in ("fp32", "fp16"):
        for mode in ("train", "eval"):
            for impl in ("custom", "torch_weights", "torch_fast"):
                sel = sorted(
                    [r for r in payload["rows"] if r["dtype"] == dtype and r["mode"] == mode
                     and r["attn_impl"] == impl and not r["oom"]],
                    key=lambda r: r["seq_len"],
                )
                if len(sel) < 2:
                    continue
                L = [r["seq_len"] for r in sel]
                mem = [r["peak_allocated_mib"] for r in sel]
                tm = [r["median_ms"] for r in sel]
                last2 = fit_exponent(L[-2:], mem[-2:])
                lines.append(
                    f"| {dtype} | {mode} | {impl} | {fit_exponent(L, mem):.2f} | "
                    f"{last2:.2f} (L={L[-2]}→{L[-1]}) | {fit_exponent(L, tm):.2f} |"
                )
    lines.append("")


def plot_scaling(payload: Dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for dtype, ls in (("fp32", "-"), ("fp16", "--")):
        rows = [r for r in payload["rows"]
                if r["dtype"] == dtype and r["mode"] == "train" and not r["oom"]]
        for impl, colour in IMPL_COLOURS.items():
            sel = sorted([r for r in rows if r["attn_impl"] == impl], key=lambda r: r["seq_len"])
            if not sel:
                continue
            L = [r["seq_len"] for r in sel]
            axes[0].plot(L, [r["peak_allocated_mib"] for r in sel], ls, marker="o",
                         color=colour, label=f"{impl} {dtype}")
            axes[1].plot(L, [r["median_ms"] for r in sel], ls, marker="o",
                         color=colour, label=f"{impl} {dtype}")
    for ax, ylabel in zip(axes, ("peak allocated memory (MiB)", "median time per training step (ms)")):
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("sequence length L")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
    env = payload.get("environment", {})
    fig.suptitle(
        f"Training step, batch 32, d_model 128, 4 heads, 2 layers — "
        f"{env.get('gpu_name', '?')}, torch {env.get('torch_version', '?')}",
        fontsize=10,
    )
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    lines: List[str] = ["# Results summary", "",
                        "Generated by `scripts/summarize_results.py` from `results/*.json`. "
                        "Do not edit by hand.", ""]

    # --- baselines ---
    lines.append("## Calibration baselines (TF-IDF + logistic regression)\n")
    lines.append("| Model | Split | Test accuracy % |")
    lines.append("| --- | --- | --- |")
    for name in ("unigram", "bigram"):
        b = load_json(RESULTS / f"baseline_tfidf_{name}.json")
        if b:
            split = "official (Hugging Face)" if b.get("official_split") else "local CSV"
            lines.append(f"| TF-IDF {name} + logreg | {split} | {pct(b['test_acc'])} |")
    lines.append("")

    # --- Task 4 ---
    lines.append("## Task 4 — ablations\n")
    all_accs: Dict[str, Dict[str, List[float]]] = {}
    for group, spec in GROUPS.items():
        title = {"padding": "Padding mask (attention mask × pooling)",
                 "heads": "Head count at constant d_model = 128",
                 "pe": "Positional encoding",
                 "impl": "Attention implementation (Task 5 accuracy)"}[group]
        lines.append(f"### {title}\n")
        all_accs[group] = ablation_table(group, spec, lines)

    plot_ablations(all_accs)

    lines.append("### Padding invariance on trained models\n")
    padding_invariance_section(lines)

    lines.append("### Reproducibility: the base configuration under four names\n")
    reproducibility_section(lines)

    lines.append("### Training curves across head counts (mean ± std over seeds)\n")
    history_table(GROUPS["heads"]["arms"], GROUPS["heads"]["labels"], lines)
    lines.append("### Training curves, padding arms (mean ± std over seeds)\n")
    history_table(GROUPS["padding"]["arms"], GROUPS["padding"]["labels"], lines)

    plot_step_losses(GROUPS["heads"]["arms"], GROUPS["heads"]["labels"],
                     FIGURES / "loss_heads.png", "Training loss across head counts (IMDb)")
    plot_step_losses(GROUPS["padding"]["arms"], GROUPS["padding"]["labels"],
                     FIGURES / "loss_padding.png", "Training loss across padding arms (IMDb)")

    # --- Task 5 ---
    payload = load_json(RESULTS / "benchmark.json")
    lines.append("## Task 5 — benchmark\n")
    if payload is None:
        lines.append("_`results/benchmark.json` not found._\n")
    else:
        env = payload.get("environment", {})
        lines.append(
            f"Device **{env.get('gpu_name')}** ({env.get('compute_capability')}), "
            f"PyTorch {env.get('torch_version')}, CUDA {env.get('cuda_version')}, "
            f"TF32 matmul {env.get('tf32_matmul')}, cudnn.benchmark "
            f"{env.get('cudnn_benchmark')}, git {env.get('git_sha')}.\n"
        )
        lines.append(f"SDPA backends admitted (fp16 probe): `{payload.get('sdpa_backends')}`\n")
        lines.append(
            f"Parameter counts per arm: `{payload.get('parameter_counts')}` — "
            f"match: **{payload.get('parameter_counts_match')}**\n"
        )
        first = payload["rows"][0]
        lines.append(
            f"Batch {first['batch_size']}, {first.get('iters', '?')} measured iterations "
            "after warmup, median and IQR.\n"
        )
        benchmark_tables(payload, lines)
        lines.append("### Scaling exponents (log–log slope against L)\n")
        scaling_section(payload, lines)
        plot_scaling(payload, FIGURES / "scaling.png")

    out = RESULTS / "summary.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
