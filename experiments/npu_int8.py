"""Run the memory with INT8 state on the Coral NPU and compare it with the simulator.

    npu_int8.py prepare  WORK        write the task streams and the fixed scales
    npu_int8.py predict  WORK OUT    simulator baselines + the chip model (fastweight/npu.py)
    npu_int8.py compare  WORK OUT    score the NPU's results and check the chip model bit for bit
    npu_int8.py drift    WORK OUT    what if the chip's cast sent exact halves to even? (model only)

Each (task, rule, decay) gets one fixed scale from a held-out float run, as a compiled model
would. Between predict and compare, run each stream on the board (see results/npu/int8/notes.md):
    run_stream.py {task}_{seed}.npz step_{task}_{rule}_{lam}_{form}.vmfb read_{n}.vmfb \\
        {task}_{rule}_{lam}_{form}_{seed}.npu.npz --state int8
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import npu as base  # noqa: E402  (also puts the repo root on the path)

from fastweight import MemoryConfig, RebindTask, RecallTask, stream_through  # noqa: E402
from fastweight import npu as npu_model  # noqa: E402
from fastweight.npu import INT8_FORMS, step_int8  # noqa: E402
from fastweight.rebind import calibrate_rebind  # noqa: E402
from fastweight.recall import calibrate  # noqa: E402

RULES = ("delta", "hebbian")


def settings():
    for task in base.TASKS:
        for rule in RULES:
            for lam in base.LAMS:
                yield task, rule, lam


def read_scales(work):
    return json.loads((work / "scales.json").read_text())


def prepare(work, out):
    base.prepare(work)
    scales = {}
    for task, rule, lam in settings():
        cfg = MemoryConfig(rule=rule, lam=lam, bits=8)
        top = (calibrate(cfg, RecallTask(seed=0)) if task == "recall" else calibrate_rebind(cfg, RebindTask(seed=0))).max()
        scales[f"{task}_{rule}_{lam}"] = (top / 127).to(torch.bfloat16).item()
    (work / "scales.json").write_text(json.dumps(scales, indent=1))
    print(json.dumps(scales, indent=1))


def grade_state(grade, S, queries):
    return grade(torch.einsum("bij,bnj->bni", S.float(), queries))


@torch.no_grad()
def predict(work, out):
    scales, rows = read_scales(work), []
    for task, rule, lam in settings():
        scale = scales[f"{task}_{rule}_{lam}"]
        for seed in base.SEEDS:
            keys, values, queries, grade = base.load_task(task, seed)
            row = dict(task=task, rule=rule, lam=lam, seed=seed)
            for name, bits in (("sim_fp32", None), ("sim_int8", 8)):
                mem = stream_through(MemoryConfig(rule=rule, lam=lam, bits=bits), keys, values, seed + 1,
                                     torch.full((keys.shape[2],), scale * 127) if bits else None)
                rows.append(dict(**row, system=name, **grade_state(grade, mem.S, queries)))
            z = np.load(work / f"{task}_{seed}.npz")
            K, V = base.from_bits(z["keys"]), base.from_bits(z["values"])
            for form in INT8_FORMS:
                S, before = torch.zeros(K.shape[0], K.shape[2], K.shape[2], dtype=torch.float64), []
                for t in range(K.shape[1]):
                    p, S = step_int8(S, K[:, t], V[:, t], form, lam, scale, rule)
                    before.append(p)
                codes, before = S.numpy().astype(np.int8), base.to_bits(torch.stack(before, 1))
                rows.append(dict(**row, system=f"model_{form}", state_sha=base.digest(codes),
                                 readout_sha=base.digest(before), **grade_state(grade, S, queries)))
        print(task, rule, lam, "done", flush=True)
    write(out / "predicted.csv", rows)
    table(rows)


def compare(work, out):
    forecast = list(csv.DictReader(open(out / "predicted.csv")))
    sha = {(r["task"], r["rule"], float(r["lam"]), int(r["seed"]), r["system"]): (r["state_sha"], r["readout_sha"])
           for r in forecast}
    rows, exact = [], 0
    for task, rule, lam in settings():
        for seed in base.SEEDS:
            _, _, queries, grade = base.load_task(task, seed)
            for form in INT8_FORMS:
                z = np.load(work / f"{task}_{rule}_{lam}_{form}_{seed}.npu.npz")
                got = base.digest(z["S"]), base.digest(z["before"])
                same = got == sha[task, rule, lam, seed, f"model_{form}"]
                exact += same
                row = dict(task=task, rule=rule, lam=lam, seed=seed)
                rows.append(dict(**row, system=f"npu_{form}", state_sha=got[0], readout_sha=got[1], matches_model=same,
                                 median_us_per_step=round(float(np.median(z["step_us"]))),
                                 **grade_state(grade, torch.from_numpy(z["S"].copy()), queries)))
                rows.append(dict(**row, system=f"npu_{form}_npu_read",
                                 **grade(base.from_bits(z["answers"]).transpose(1, 2))))
    write(out / "npu.csv", rows)
    table(rows + forecast)
    print(f"runs matching the forecast bit for bit (final state and every readout): {exact} of {len(rows) // 2}")


@torch.no_grad()
def drift(work, out):
    """Rerun seed 0 on the chip model with halves going up (the chip) and to even (what if)."""
    scales, rows, chip_cast = read_scales(work), [], npu_model.to_int8
    casts = {"up": chip_cast, "even": lambda x: torch.round(x).clamp(-128, 127)}
    for task, rule, lam in (("rebind", "hebbian", 0.999), ("rebind", "hebbian", 0.99), ("recall", "delta", 0.99)):
        _, _, queries, grade = base.load_task(task, 0)
        z = np.load(work / f"{task}_0.npz")
        K, V = base.from_bits(z["keys"]), base.from_bits(z["values"])
        for form in INT8_FORMS:
            for halves, cast in casts.items():
                npu_model.to_int8 = cast
                S = torch.zeros(K.shape[0], K.shape[2], K.shape[2], dtype=torch.float64)
                for t in range(K.shape[1]):
                    _, S = step_int8(S, K[:, t], V[:, t], form, lam, scales[f"{task}_{rule}_{lam}"], rule)
                rows.append(dict(task=task, rule=rule, lam=lam, seed=0, form=form, halves=halves,
                                 mean_code=round(S.mean().item(), 2), sd_code=round(S.std().item(), 2),
                                 pct_at_127=round(100 * (S >= 127).double().mean().item(), 2),
                                 **{"current": "", "stale": "", "recalled": "", **grade_state(grade, S, queries)}))
                print(rows[-1], flush=True)
    npu_model.to_int8 = chip_cast
    with open(out / "drift.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["task", "rule", "lam", "seed", "system", "current", "stale", "recalled", "state_sha", "readout_sha"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fields + [k for k in ("matches_model", "median_us_per_step") if k in rows[0]])
        w.writeheader()
        w.writerows(rows)


def table(rows):
    print(f"{'':42}{'rebind latest / old %':>24}{'recall items':>15}   (mean over seeds)")
    for rule in RULES:
        for lam in base.LAMS:
            for system in sorted({r["system"] for r in rows}):
                pick = [r for r in rows if r["rule"] == rule and float(r["lam"]) == lam and r["system"] == system]
                mean = lambda m: np.mean([float(r[m]) for r in pick if r.get(m) not in (None, "")])
                print(f"{rule:8} {lam:<6} {system:26}{mean('current'):>14.2f} / {mean('stale'):<7.2f}{mean('recalled'):>14.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("prepare", "predict", "compare", "drift"))
    ap.add_argument("work", type=Path)
    ap.add_argument("out", type=Path, nargs="?", default=Path("results/npu/int8"))
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    {"prepare": prepare, "predict": predict, "compare": compare, "drift": drift}[a.command](a.work, a.out)
