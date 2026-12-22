"""Merge memories: brains that learned different things are added together. What survives?

    .venv/Scripts/python experiments/merge.py [--quick]
    .venv/Scripts/python experiments/merge.py --plot      # redraw the chart from merge.csv

Each brain learns its own pairs with its own static scale. Merging adds the states and rounds
the sum once, onto a new scale where the largest entry just fits. The comparison is one brain
that learned every pair in a row. Writes results/merge/{merge,conflict}.csv and merge.png.
"""

import argparse
import csv
import sys
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fastweight import MemoryConfig, RecallTask, stream_through  # noqa: E402
from fastweight.quant import qmax, quantize  # noqa: E402
from fastweight.recall import CALIBRATION_SEED_OFFSET, make_stream  # noqa: E402

PAIRS = 32  # learned by each brain
FORMATS = {"fp32": {}, "bf16": dict(float_format="bf16"), "int8": dict(bits=8), "int4": dict(bits=4)}


def learn(cfg: MemoryConfig, keys, values, seed: int):
    """State after writing (B, T, d) pairs. Quantized memories get a scale from a held-out float run."""
    static = None
    if cfg.bits:
        B, T, d = keys.shape
        k, ids, codebook = make_stream(RecallTask(d=d, T=T, batch=min(B, 32)), seed + CALIBRATION_SEED_OFFSET)
        static = stream_through(replace(cfg, bits=None), k, codebook[ids], 0).amax_row
    return stream_through(cfg, keys, values, seed + 1, static).S


def merge(cfg: MemoryConfig, states, rescale: bool = True):
    """states: (B, M, d, d). Adds over M and stores the sum in the same format."""
    total = states.sum(1)
    if cfg.float_format == "bf16":
        return total.to(torch.bfloat16).float()
    if cfg.bits is None:
        return total
    if rescale:
        scale = total.abs().amax((1, 2), keepdim=True) / qmax(cfg.bits)
    else:  # keep the brains' own scale and clip whatever doesn't fit
        flat = states.abs()
        scale = flat[flat > 0].min()  # the smallest nonzero entry is one code
    return quantize(total, scale, cfg.bits) * scale


def decode(S, keys, codebook):
    return (torch.einsum("bij,btj->bti", S, keys) @ codebook.T).argmax(-1)


@torch.no_grad()
def merging(rules, lams, counts, seeds):
    for seed in seeds:
        most = max(counts)
        keys, ids, codebook = make_stream(RecallTask(T=PAIRS * most), seed)
        values, (B, _, d) = codebook[ids], keys.shape
        for rule in rules:
            for lam in lams:
                for name, fmt in FORMATS.items():
                    cfg = MemoryConfig(rule=rule, lam=lam, **fmt)
                    brains = learn(cfg, keys.reshape(B * most, PAIRS, d), values.reshape(B * most, PAIRS, d), seed)
                    brains = brains.reshape(B, most, d, d)
                    for M in counts:
                        n = M * PAIRS
                        acc = lambda S: 100 * (decode(S, keys[:, :n], codebook) == ids[:, :n]).float().mean().item()
                        row = dict(rule=rule, lam=lam, format=name, brains=M, pairs=n, seed=seed)
                        yield dict(**row, system="merged", recalled_pct=acc(merge(cfg, brains[:, :M])))
                        yield dict(**row, system="one_brain", recalled_pct=acc(learn(cfg, keys[:, :n], values[:, :n], seed)))
                        if cfg.bits:
                            yield dict(**row, system="merged_no_rescale",
                                       recalled_pct=acc(merge(cfg, brains[:, :M], rescale=False)))


@torch.no_grad()
def conflict(rules, lams, seeds, pool=64):
    """Two brains learn different values for the same keys."""
    for seed in seeds:
        keys, first, codebook = make_stream(RecallTask(T=pool), seed)
        g = torch.Generator().manual_seed(seed + 77)
        second = (first + torch.randint(1, codebook.shape[0], first.shape, generator=g)) % codebook.shape[0]
        for rule in rules:
            for lam in lams:
                for name, fmt in FORMATS.items():
                    cfg = MemoryConfig(rule=rule, lam=lam, **fmt)
                    a, b = (learn(cfg, keys, codebook[i], seed) for i in (first, second))
                    pred = decode(merge(cfg, torch.stack([a, b], 1)), keys, codebook)
                    pct = lambda x: 100 * x.float().mean().item()
                    yield dict(rule=rule, lam=lam, format=name, seed=seed, first_brain_pct=pct(pred == first),
                               second_brain_pct=pct(pred == second), neither_pct=pct((pred != first) & (pred != second)))


def plot(folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = list(csv.DictReader(open(folder / "merge.csv")))
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    ink, soft, surface = "#0b0b0b", "#52514e", "#fcfcfb"
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), facecolor=surface, sharey=True)
    panels = [("8-bit Hebbian, λ = 0.99", "hebbian", "0.99", "int8"), ("8-bit delta rule, λ = 0.999", "delta", "0.999", "int8"),
              ("4-bit Hebbian, λ = 0.999", "hebbian", "0.999", "int4")]
    for ax, (title, rule, lam, fmt) in zip(axes, panels):
        for system, name, color in (("one_brain", "one brain", "#8a8983"), ("merged", "merged brains", "#6a4ce2")):
            curve = {}
            for x in rows:
                if (x["rule"], x["lam"], x["format"], x["system"]) == (rule, lam, fmt, system):
                    curve.setdefault(int(x["pairs"]), []).append(float(x["recalled_pct"]))
            n, y = list(curve), [sum(v) / len(v) for v in curve.values()]
            ax.plot(n, y, color=color, lw=2, marker="o", ms=6, label=name)
            ax.annotate(f"{y[4]:.0f}%", (n[4], y[4]), textcoords="offset points", xytext=(7, 5), color=ink, fontsize=11)
        ax.set_xscale("log", base=2)
        ax.set_xticks(n, [str(i) for i in n])
        ax.minorticks_off()
        ax.set(ylim=(0, 108), facecolor=surface)
        ax.set_yticks([0, 50, 100], ["0", "50", "100%"])
        ax.grid(axis="y", color="#e6e5df", lw=1)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelsize=10.5, labelcolor=soft)
        ax.spines[:].set_visible(False)
        ax.set_title(title, loc="left", color=ink, fontsize=12, fontweight="bold", pad=10)
        ax.set_xlabel("facts learned in total (32 per brain)", color=soft, fontsize=10.5)
    axes[0].set_ylabel("facts recalled", color=soft, fontsize=10.5)
    axes[0].legend(frameon=False, loc="lower left", fontsize=11, labelcolor=ink)
    fig.tight_layout(w_pad=2)
    fig.savefig(folder / "merge.png", dpi=150, facecolor=surface)
    print(f"wrote {folder / 'merge.png'}")


def save(rows, path):
    rows = list(rows)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows({k: round(v, 3) if isinstance(v, float) and k != "lam" else v for k, v in r.items()} for r in rows)
    print(f"wrote {path} ({len(rows)} rows)", flush=True)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "merge")
    ap.add_argument("--plot", action="store_true", help="only redraw the chart")
    a = ap.parse_args()
    if a.plot:
        plot(a.out)
        sys.exit()
    a.out.mkdir(parents=True, exist_ok=True)
    rules, lams = ("hebbian", "delta"), (0.99, 0.999, 1.0)
    counts, seeds = ((1, 2, 4), (0,)) if a.quick else ((1, 2, 4, 8, 16, 32), (0, 1, 2))
    save(conflict(rules, lams, seeds), a.out / "conflict.csv")
    save(merging(rules, lams, counts, seeds), a.out / "merge.csv")
    if not a.quick:
        plot(a.out)
