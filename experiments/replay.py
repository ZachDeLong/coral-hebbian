"""README animation: 64 keys keep getting new values. What does each memory answer?

    .venv/Scripts/python experiments/replay.py                                      # docs/media/replay.gif
    .venv/Scripts/python experiments/replay.py --theme dark --cols 2 --out replay.mp4   # needs ffmpeg
    .venv/Scripts/python experiments/replay.py --panels fp32 chip-int8 int4 int4-delta \\
        --out replay.json                                                           # the data, for a web page

Reruns the rebinding experiment (Hebbian unless noted, decay 0.99) and asks every key
for its value as the writes go by. The squares are the first stream of seed 0. The
percentages are over all 3 seeds x 32 streams, and end on the published numbers.
The chip panels use the chip model in fastweight/npu.py, which matches the NPU bit for bit.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.animation import FFMpegWriter, PillowWriter  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fastweight.memory import FastWeightMemory, MemoryConfig  # noqa: E402
from fastweight.npu import step, step_int8  # noqa: E402
from fastweight.rebind import RebindTask, calibrate_rebind, make_rebind_stream  # noqa: E402

LAM = 0.99
SEEDS = (0, 1, 2)
EMPTY, LATEST, STALE, NEITHER = range(4)
INT4 = dict(lam=LAM, bits=4, rounding="nearest", scale="static")
PANELS = {
    "fp32": ("Full precision", MemoryConfig(lam=LAM)),
    "chip": ("bf16, as on the chip", "chip"),
    "chip-int8": ("8-bit, on the chip", "chip-int8"),
    "int4": ("4-bit", MemoryConfig(**INT4)),
    "int4-delta": ("4-bit, delta rule", MemoryConfig(rule="delta", **INT4)),
}
DEFAULT = ["fp32", "chip", "int4", "int4-delta"]
THEMES = {
    "light": dict(font="Segoe UI", surface="#fcfcfb", ink="#0b0b0b", soft="#52514e", cells=("#efeee9", "#2a78d6", "#eb6834", "#c9c8c0")),
    "dark": dict(font="Georgia", surface="#1d1510", ink="#ecdcc0", soft="#ad9a80", cells=("#271d16", "#e4bc7e", "#b16f53", "#4d4136")),
}


@torch.no_grad()
def replay(system, seed: int, every: int) -> np.ndarray:
    """(frames, streams, keys) array saying what each key's readout decodes to."""
    task = RebindTask(seed=seed)
    pool, key_idx, keys, ids, codebook = make_rebind_stream(task, seed)
    values = codebook[ids]
    on_chip = system in ("chip", "chip-int8")
    if on_chip:
        K, V = (x.to(torch.bfloat16).double() for x in (keys, values))
        S = torch.zeros(task.batch, task.d, task.d, dtype=torch.float64)
        if system == "chip-int8":  # one fixed scale for every seed, as in experiments/npu_int8.py
            top = calibrate_rebind(MemoryConfig(lam=LAM, bits=8), RebindTask(seed=0)).max()
            scale = (top / 127).to(torch.bfloat16).item()
    else:
        mem = FastWeightMemory(system, task.batch, task.d, calibrate_rebind(system, task) if system.bits else None)
    latest = torch.full((task.batch, task.pool), -1)
    seen = torch.zeros(task.batch, task.pool, task.vocab, dtype=torch.bool)
    rows, frames = torch.arange(task.batch), []
    for t in range(task.T):
        if system == "chip":
            _, S = step(S, K[:, t], V[:, t], "residual", LAM, "hebbian")
        elif system == "chip-int8":
            _, S = step_int8(S, K[:, t], V[:, t], "split", LAM, scale, "hebbian")
        else:
            mem.write(keys[:, t], values[:, t])
        latest[rows, key_idx[:, t]] = ids[:, t]
        seen[rows, key_idx[:, t], ids[:, t]] = True
        if (t + 1) % every == 0:
            state = S.float() if on_chip else mem.S
            pred = (torch.einsum("bij,bpj->bpi", state, pool) @ codebook.T).argmax(-1)
            older = seen.gather(2, pred.unsqueeze(-1)).squeeze(-1)
            out = torch.where(older, STALE, NEITHER)
            out[pred == latest] = LATEST
            out[latest < 0] = EMPTY
            frames.append(out)
    return torch.stack(frames).numpy()


def draw(data, titles, theme, out: Path, every: int, fps: int, hold: float, dpi: int, cols: int):
    th, n = THEMES[theme], cols
    rows = -(-len(titles) // cols)
    height = 0.45 + 3.4 * rows  # inches: a legend line, then a title, squares and percentages per row
    plt.rcParams["font.family"] = [th["font"], "DejaVu Sans"]
    fig, axes = plt.subplots(rows, n, figsize=(2.75 * n, height), facecolor=th["surface"], squeeze=False)
    fig.subplots_adjust(left=0.02, right=0.98, top=1 - 0.847 / height, bottom=0.462 / height, wspace=0.12, hspace=0.34)
    line = 1 - 0.27 / height
    cells, notes = [], []
    for ax, title in zip(axes.flat, titles):
        ax.set(xlim=(0, 8), ylim=(8, 0), aspect="equal")
        ax.axis("off")
        ax.set_title(title, color=th["ink"], fontsize=13, fontweight="bold", pad=9)
        cells.append([ax.add_patch(FancyBboxPatch((i % 8 + 0.1, i // 8 + 0.1), 0.8, 0.8, linewidth=0,
                                                  boxstyle="round,pad=0,rounding_size=0.12")) for i in range(64)])
        notes.append(ax.text(4, 8.75, "", ha="center", color=th["ink"], fontsize=12))
    counter = fig.text(0.98, line, "", ha="right", va="center", color=th["soft"], fontsize=11)
    x = 0.025
    for name, code in (("latest answer", LATEST), ("old answer", STALE), ("wrong", NEITHER)):
        fig.patches.append(plt.Rectangle((x, line - 0.058 / height), 0.09 / n, 0.1155 / height, transform=fig.transFigure, color=th["cells"][code]))
        label = fig.text(x + 0.12 / n, line, name, va="center", color=th["soft"], fontsize=11)
        x = label.get_window_extent(fig.canvas.get_renderer()).x1 / fig.bbox.width + 0.08 / n

    writer = (PillowWriter if out.suffix == ".gif" else FFMpegWriter)(fps=fps)
    if out.suffix != ".gif":
        writer.extra_args = ["-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart"]
    frames = data[0].shape[0]
    with writer.saving(fig, str(out), dpi=dpi):
        for f in list(range(frames)) + [frames - 1] * int(hold * fps):
            for panel, squares, note in zip(data, cells, notes):
                for square, code in zip(squares, panel[f, 0]):
                    square.set_facecolor(th["cells"][code])
                bound = panel[f][panel[f] != EMPTY]
                note.set_text(f"{100 * (bound == LATEST).mean():.0f}% latest,  {100 * (bound == STALE).mean():.0f}% old")
            counter.set_text(f"{(f + 1) * every:,} writes")
            writer.grab_frame(facecolor=th["surface"])
    if out.suffix != ".gif":  # a still of the last frame, for a video poster
        fig.savefig(out.with_suffix(".png"), dpi=dpi, facecolor=th["surface"])
    plt.close(fig)


def export(data, names, out: Path, every: int):
    """Per panel: the first stream's squares as one digit per key and frame (0 not written yet, 1 latest,
    2 older, 3 wrong), and the share of latest and older answers over all streams, in %."""
    share = lambda d, code: [round(100 * float((f[f != EMPTY] == code).mean())) for f in d]
    out.write_text(json.dumps(dict(every=every, panels={
        name: dict(squares=["".join(map(str, f[0])) for f in d], latest=share(d, LATEST), older=share(d, STALE))
        for name, d in zip(names, data)}), separators=(",", ":")))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--panels", nargs="+", choices=PANELS, default=DEFAULT)
    p.add_argument("--cols", type=int, help="panels per row (default: all in one row)")
    p.add_argument("--theme", choices=THEMES, default="light")
    p.add_argument("--every", type=int, default=8, help="writes per frame")
    p.add_argument("--fps", type=int, default=12)
    p.add_argument("--hold", type=float, default=4, help="seconds to hold the last frame")
    p.add_argument("--dpi", type=int, default=100)
    p.add_argument("--out", type=Path, default=ROOT / "docs" / "media" / "replay.gif")
    a = p.parse_args()
    data = [np.concatenate([replay(PANELS[name][1], s, a.every) for s in SEEDS], axis=1) for name in a.panels]
    for name, d in zip(a.panels, data):
        print(f"{name:11s} latest {100 * (d[-1] == LATEST).mean():5.2f}  stale {100 * (d[-1] == STALE).mean():5.2f}")
    if a.out.suffix == ".json":
        export(data, a.panels, a.out, a.every)
    else:
        draw(data, [PANELS[name][0] for name in a.panels], a.theme, a.out, a.every, a.fps, a.hold, a.dpi, a.cols or len(a.panels))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
