"""Run the bf16 memory on the Coral NPU and compare it with the simulator.

    npu.py prepare  WORK        write the task streams as bf16 bits
    npu.py predict  WORK OUT    simulator baselines + the chip model (fastweight/npu.py)
    npu.py compare  WORK OUT    score the NPU's results against both
    npu.py verify   WORK OUT    rerun the chip model and check it bit for bit (model_check.csv)

Between predict and compare, run each stream on the board (see results/npu/notes.md):
    run_stream.py {task}_{seed}.npz step_{form}_{lam}.vmfb read_{n}.vmfb {task}_{seed}_{form}_{lam}.npu.npz
With --rule hebbian, {form} is hebbian_direct or hebbian_residual in every file name.
"""

import argparse
import csv
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastweight import MemoryConfig, RebindTask, RecallTask, stream_through
from fastweight.npu import FORMS, constant, step
from fastweight.rebind import make_rebind_stream, score
from fastweight.recall import make_stream

TASKS = ("rebind", "recall")
LAMS = (0.99, 0.999)
SEEDS = (0, 1, 2)


def to_bits(x):
    return x.to(torch.bfloat16).contiguous().view(torch.int16).numpy().view(np.uint16)


def from_bits(a):
    return torch.from_numpy(a.view(np.int16).copy()).view(torch.bfloat16).double()


def load_task(name, seed):
    """keys, values: (B, T, d); queries: (B, n, d); grade(readout) -> {metric: value}."""
    if name == "rebind":
        task = RebindTask(seed=seed)
        pool, key_idx, keys, ids, codebook = make_rebind_stream(task, seed)

        def grade(readout):
            pred = (readout.float() @ codebook.T).argmax(-1).numpy()
            _, current, stale = score(pred, key_idx.numpy(), ids.numpy(), task.T)
            return {"current": 100 * current.mean(), "stale": 100 * stale.mean()}

        return keys, codebook[ids], pool, grade
    task = RecallTask(seed=seed)
    keys, ids, codebook = make_stream(task, seed)

    def grade(readout):
        hit = (readout.float() @ codebook.T).argmax(-1) == ids
        return {"recalled": hit.float().sum(1).mean().item()}

    return keys, codebook[ids], keys, grade


def stem(name, seed, rule, form, lam):
    return f"{name}_{seed}_{form if rule == 'delta' else f'{rule}_{form}'}_{lam}"


def digest(S):
    return hashlib.sha256(np.ascontiguousarray(S).tobytes()).hexdigest()[:16]


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, ["task", "seed", "lam", "system", "current", "stale", "recalled", "state_sha"])
        w.writeheader()
        w.writerows(rows)


def runs():
    for name in TASKS:
        for seed in SEEDS:
            yield name, seed


def prepare(work):
    for name, seed in runs():
        keys, values, queries, _ = load_task(name, seed)
        np.savez(work / f"{name}_{seed}.npz", keys=to_bits(keys), values=to_bits(values),
                 queries=to_bits(queries.transpose(1, 2)))


@torch.no_grad()
def predict(work, out, rule):
    rows = []
    for name, seed in runs():
        keys, values, queries, grade = load_task(name, seed)
        # Simulator at the requested decay, and at the decay the direct form really gets.
        for lam in LAMS:
            for tag, l in (("", lam), ("@effective", constant("direct", lam))):
                for fmt in (None, "bf16"):
                    cfg = MemoryConfig(rule=rule, lam=l, float_format=fmt)
                    S = stream_through(cfg, keys, values, seed + 1).S
                    rows.append(dict(task=name, seed=seed, lam=lam, system=f"sim_{fmt or 'fp32'}{tag}",
                                     **grade(torch.einsum("bij,bnj->bni", S, queries))))
        z = np.load(work / f"{name}_{seed}.npz")
        K, V = from_bits(z["keys"]), from_bits(z["values"])
        for form in FORMS:
            for lam in LAMS:
                S = torch.zeros(K.shape[0], K.shape[2], K.shape[2], dtype=torch.float64)
                before = []
                for t in range(K.shape[1]):
                    p, S = step(S, K[:, t], V[:, t], form, lam, rule)
                    before.append(p)
                bits = to_bits(S)
                np.savez(work / f"{stem(name, seed, rule, form, lam)}.model.npz", S=bits, before=to_bits(torch.stack(before, 1)))
                rows.append(dict(task=name, seed=seed, lam=lam, system=f"model_{form}", state_sha=digest(bits),
                                 **grade(torch.einsum("bij,bnj->bni", S.float(), queries))))
                print(rows[-1], flush=True)
    write_rows(out / "predicted.csv", rows)


def compare(work, out, rule):
    rows = []
    for name, seed in runs():
        _, _, queries, grade = load_task(name, seed)
        for form in FORMS:
            for lam in LAMS:
                run = stem(name, seed, rule, form, lam)
                npu, model = np.load(work / f"{run}.npu.npz"), np.load(work / f"{run}.model.npz")
                S, M = from_bits(npu["S"]), from_bits(model["S"])
                base = dict(task=name, seed=seed, lam=lam)
                rows.append(dict(**base, system=f"npu_{form}", state_sha=digest(npu["S"]),
                                 **grade(torch.einsum("bij,bnj->bni", S.float(), queries))))
                rows.append(dict(**base, system=f"npu_{form}_npu_read", **grade(from_bits(npu["answers"]).transpose(1, 2))))
                step_same = (npu["before"] == model["before"]).all(-1)  # (B, T)
                print(f"{run:32} state bits equal to model: {(S == M).double().mean():.6f}  "
                      f"max diff {(S - M).abs().max():.1e}  readouts equal: {step_same.mean():.6f}  "
                      f"streams fully equal: {int((S == M).all(-1).all(-1).sum())}/{S.shape[0]}  "
                      f"{np.median(npu['step_us']):.0f} us/step")
    write_rows(out / "npu.csv", rows)
    everything = rows + list(csv.DictReader(open(out / "predicted.csv")))
    print(f"\n{'':38}{'rebind current / stale':>26}{'recall items':>16}   (mean over seeds)")
    for lam in LAMS:
        for system in sorted({r["system"] for r in everything}):
            pick = [r for r in everything if float(r["lam"]) == lam and r["system"] == system]
            mean = lambda m: np.mean([float(r[m]) for r in pick if r.get(m) not in (None, "")])
            print(f"lam={lam:<6} {system:28}{mean('current'):>14.2f} / {mean('stale'):<9.2f}{mean('recalled'):>14.2f}")


@torch.no_grad()
def verify(work, out, rule):
    rows = []
    for name, seed in runs():
        z = np.load(work / f"{name}_{seed}.npz")
        K, V = from_bits(z["keys"]), from_bits(z["values"])
        for form in FORMS:
            for lam in LAMS:
                npu = np.load(work / f"{stem(name, seed, rule, form, lam)}.npu.npz")
                N, NP = from_bits(npu["S"]), from_bits(npu["before"])
                S, same = torch.zeros_like(N), 0
                for t in range(K.shape[1]):
                    p, S = step(S, K[:, t], V[:, t], form, lam, rule)
                    same += int((p == NP[:, t]).all(-1).sum())
                rows.append(dict(task=name, seed=seed, form=form, lam=lam, streams=N.shape[0],
                                 streams_exact=int((S == N).all(-1).all(-1).sum()),
                                 steps=NP.shape[0] * NP.shape[1], step_readouts_exact=same,
                                 median_us_per_step=round(float(np.median(npu["step_us"])))))
                print(rows[-1], flush=True)
    with open(out / "model_check.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("prepare", "predict", "compare", "verify"))
    ap.add_argument("work", type=Path)
    ap.add_argument("out", type=Path, nargs="?", default=Path("results/npu"))
    ap.add_argument("--rule", choices=("delta", "hebbian"), default="delta")
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    prepare(a.work) if a.command == "prepare" else {"predict": predict, "compare": compare, "verify": verify}[a.command](a.work, a.out, a.rule)
