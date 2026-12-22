"""Write the memory step with S stored as int8 codes, as MLIR for the Torq compiler.

    step: (S, k, v) -> (S k, S_new)      S: d x d int8 codes, k and v: d x 1 bf16
    read: (S, K)    -> S K, in code units

The real state is scale * S, with one fixed scale. The math runs in bf16 on the codes,
which are small whole numbers and so exact, and tosa.cast turns the result back into int8.
On the NPU that cast saturates, and rounds exact halves toward +infinity.

There are three ways to write the update, with w = e k^T / scale:

    direct    int8(lam*S + w)               lam is rounded to bf16, 0.999 becomes 1
    residual  int8(S + (w - (1-lam)*S))     the sum is rounded to bf16, then to int8
    split     int8(S + int8(w - (1-lam)*S)) only the change is rounded, the sum is exact

None of them adds two int8 tensors, which avoids torq-compiler#28.
Compile with: compile.sh <folder> --iree-input-type=tosa-torq
"""

import argparse
import json
from pathlib import Path

from step_mlir import _HEADER, _Body

FORMS = ("direct", "residual", "split")


class _Int8Body(_Body):
    def to_float(self, a, d):
        e, r = self.new(), self.new()
        i8, bf = f"tensor<{d}x{d}xi8>", f"tensor<{d}x{d}xbf16>"
        self.lines += [
            f"{e} = tensor.empty() : {bf}",
            f"{r} = linalg.generic {{indexing_maps = [#ij, #ij], iterator_types = [\"parallel\", \"parallel\"]}} "
            f"ins({a} : {i8}) outs({e} : {bf}) {{",
            "^bb0(%x: i8, %o: bf16):",
            "  %q = arith.sitofp %x : i8 to bf16",
            "  linalg.yield %q : bf16",
            f"}} -> {bf}",
        ]
        return r

    def to_int8(self, a, d):
        r = self.new()
        i8, bf = f"tensor<{d}x{d}xi8>", f"tensor<{d}x{d}xbf16>"
        self.lines.append(f"{r} = tosa.cast {a} : ({bf}) -> {i8}")
        return r


def step(form: str, rule: str, lam: float, scale: float, d: int = 128) -> str:
    if form not in FORMS:
        raise ValueError(f"unknown form: {form}")
    b, mat, col = _Int8Body(), f"tensor<{d}x{d}xi8>", f"tensor<{d}x1xbf16>"
    S = b.to_float("%S", d)
    p = b.scale(b.matmul(S, "%k", d, d, 1), "%scale", (d, 1))
    err = "%v"
    if rule == "delta":
        faded = b.scale(p, "%c", (d, 1))
        err = (b.binary("sub", "%v", faded, (d, 1)) if form == "direct"
               else b.binary("add", b.binary("sub", "%v", p, (d, 1)), faded, (d, 1)))
    write = b.outer(err, b.scale("%k", "%inv", (d, 1)), d)
    faded = b.scale(S, "%c", (d, d))
    if form == "direct":
        total = b.binary("add", faded, write, (d, d))
    else:
        change = b.binary("sub", write, faded, (d, d))
        if form == "split":
            change = b.to_float(b.to_int8(change, d), d)
        total = b.binary("add", S, change, (d, d))
    new = b.to_int8(total, d)
    body = "\n  ".join(b.lines)
    return (
        f"// int8, {rule}, {form}, lam = {lam}, scale = {scale}\n{_HEADER}"
        f"func.func @step(%S: {mat}, %k: {col}, %v: {col}) -> ({col}, {mat}) {{\n"
        f"  %zero = arith.constant 0.0 : bf16\n"
        f"  %c = arith.constant {lam if form == 'direct' else 1.0 - lam:.9e} : bf16\n"
        f"  %scale = arith.constant {scale:.9e} : bf16\n  %inv = arith.constant {1.0 / scale:.9e} : bf16\n  {body}\n"
        f"  return {p}, {new} : {col}, {mat}\n}}\n"
    )


def read(n: int, d: int = 128) -> str:
    b, out = _Int8Body(), f"tensor<{d}x{n}xbf16>"
    r = b.matmul(b.to_float("%S", d), "%K", d, d, n)
    body = "\n  ".join(b.lines)
    return (
        f"{_HEADER}func.func @read(%S: tensor<{d}x{d}xi8>, %K: {out}) -> {out} {{\n"
        f"  %zero = arith.constant 0.0 : bf16\n  {body}\n  return {r} : {out}\n}}\n"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scales", type=Path, help="scales.json from experiments/npu_int8.py prepare")
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, scale in json.loads(args.scales.read_text()).items():
        _, rule, lam = name.split("_")
        for form in FORMS:
            (args.out / f"step_{name}_{form}.mlir").write_text(step(form, rule, float(lam), scale))
    for n in (64, 512):
        (args.out / f"read_{n}.mlir").write_text(read(n))
