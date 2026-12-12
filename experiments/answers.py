"""README chart: which answers does each storage format give after values change?

    .venv/Scripts/python experiments/answers.py

Reads a rebinding summary.csv (from rebind_sweep.py, run with bf16) and draws one
stacked bar per storage format: latest value, an older value, or neither.
Integer formats use nearest rounding and a static scale.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RULES = [("hebbian", "Hebbian"), ("delta", "Delta rule")]
FORMATS = [("32", "fp32"), ("bf16", "bf16"), ("8", "INT8"), ("4", "INT4")]
PARTS = [("latest value (correct)", "#2a78d6"), ("an older value (stale)", "#eb6834"), ("neither", "#d5d4cd")]
INK, INK_2, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"


def load(path: Path, lam: float):
    """{(rule, bits): (current %, stale %)} for float formats and nearest/static integers."""
    with open(path, newline="") as f:
        return {
            (r["rule"], r["bits"]): (100 * float(r["current_mean"]), 100 * float(r["stale_mean"]))
            for r in csv.DictReader(f)
            if float(r["lam"]) == lam and (r["rounding"], r["scale"]) in (("", ""), ("nearest", "static"))
        }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--summary", type=Path, default=ROOT / "results" / "bf16" / "rebind" / "summary.csv")
    p.add_argument("--lam", type=float, default=0.99)
    p.add_argument("--out", type=Path, default=ROOT / "results" / "rebind" / "answers.png")
    args = p.parse_args()
    data = load(args.summary, args.lam)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.1), sharey=True, facecolor=SURFACE)
    for ax, (rule, title) in zip(axes, RULES):
        for y, (bits, _) in enumerate(FORMATS):
            current, stale = data[(rule, bits)]
            left = 0.0
            for i, (width, (_, color)) in enumerate(zip((current, stale, 100 - current - stale), PARTS)):
                ax.barh(y, width, left=left, height=0.56, color=color, edgecolor=SURFACE, linewidth=1.5)
                if width >= 8:
                    ax.text(left + width / 2, y, f"{width:.0f}%", ha="center", va="center", fontsize=10,
                            color="white" if i == 0 else INK)
                left += width
        ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold")
        ax.set_xlim(0, 100)
        ax.set_xticks([])
        ax.set_yticks(range(len(FORMATS)), [name for _, name in FORMATS])
        ax.tick_params(length=0, colors=INK_2, labelsize=10)
        ax.set_facecolor(SURFACE)
        for side in ax.spines.values():
            side.set_visible(False)
    axes[0].invert_yaxis()

    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, label=name) for name, c in PARTS], loc="upper center",
               ncol=3, frameon=False, fontsize=10, labelcolor=INK_2, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=3)
    fig.savefig(args.out, dpi=150, facecolor=SURFACE)
    plt.close(fig)

    for (rule, bits), (current, stale) in data.items():
        print(f"{rule:8s} {bits:>4s}  latest {current:5.1f}  stale {stale:5.1f}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
