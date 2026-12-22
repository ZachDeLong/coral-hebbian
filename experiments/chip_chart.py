"""README charts: the NPU against the simulator, in bf16 and in INT8, for each way of writing the step.

    .venv/Scripts/python experiments/chip_chart.py

Reads the NPU scores (npu.csv) and the simulator's (predicted.csv) for both rules.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NPU = ROOT / "results" / "npu"
INK, INK_2, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
GRAY = "#bdbcb4"
BF16 = [("sim_fp32", "Simulator, full precision", GRAY),
        ("npu_residual", "Chip, S + (write − (1−λ)·S)", "#6a4ce2"),
        ("npu_direct", "Chip, λ·S + write", "#b9adf0")]
INT8 = [("sim_fp32", "Simulator, full precision", GRAY),
        ("npu_split", "Chip, round the change, then add", "#6a4ce2"),
        ("npu_residual", "Chip, add the change, then round", "#b9adf0"),
        ("npu_direct", "Chip, round λ·S + write", "#b9adf0")]
RECALL = [("Delta rule", "items recalled of 512, λ = 0.99", "delta", "recalled", "0.99", "{:.1f}"),
          ("Hebbian", "items recalled of 512, λ = 0.99", "hebbian", "recalled", "0.99", "{:.1f}")]
STALE = ("Hebbian", "% old answers, λ = 0.999", "hebbian", "stale", "0.999", "{:.0f}%")
LATEST = ("Hebbian", "% latest answers, λ = 0.999", "hebbian", "current", "0.999", "{:.0f}%")


def score(state: str, rule: str, metric: str, lam: str, system: str) -> float:
    folder = NPU / "int8" if state == "int8" else NPU if rule == "delta" else NPU / "hebbian"
    with open(folder / ("npu.csv" if system.startswith("npu") else "predicted.csv"), newline="") as f:
        values = [float(r[metric]) for r in csv.DictReader(f)
                  if r["system"] == system and r["lam"] == lam and r[metric] and r.get("rule", rule) == rule]
    assert len(values) == 3, (state, rule, metric, lam, system, len(values))
    return sum(values) / 3


def draw(state: str, systems: list, charts: list, name: str, height: float):
    fig, axes = plt.subplots(1, 3, figsize=(11, height), facecolor=SURFACE)
    top = 0.17 * 2.7 / height
    for ax, (title, unit, rule, metric, lam, fmt) in zip(axes, charts):
        values = [score(state, rule, metric, lam, s) for s, _, _ in systems]
        for y, (value, (_, _, color)) in enumerate(zip(values, systems)):
            ax.barh(y, value, height=0.52, color=color)
            ax.text(value + max(values) * 0.02, y, fmt.format(value), va="center", color=INK, fontsize=11)
        ax.set_xlim(0, max(values) * 1.2)
        ax.set_ylim(len(systems) - 0.5, -0.5)
        ax.set_xticks([])
        ax.set_yticks(range(len(systems)), [n for _, n, _ in systems] if ax is axes[0] else [""] * len(systems))
        ax.tick_params(length=0, labelsize=11, labelcolor=INK_2)
        ax.set_facecolor(SURFACE)
        for spine, side in ax.spines.items():
            side.set_visible(spine == "left")
            side.set_color("#c2c1b9")
        ax.text(0, 1 + top, title, transform=ax.transAxes, color=INK, fontsize=12, fontweight="bold")
        ax.text(0, 1 + top * 0.24, unit, transform=ax.transAxes, color=INK_2, fontsize=10.5)
        print(state, title, metric, lam, [round(v, 2) for v in values])
    fig.tight_layout(w_pad=2)
    fig.savefig(ROOT / "docs" / "media" / name, dpi=150, facecolor=SURFACE)


def main():
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    draw("bf16", BF16, [*RECALL, STALE], "chip.png", 2.7)
    draw("int8", INT8, [*RECALL, LATEST], "chip-int8.png", 3.1)


if __name__ == "__main__":
    main()
