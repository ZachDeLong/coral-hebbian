"""Write the bf16 memory step (and the final read) as MLIR for the Torq compiler.

    step: (S, k, v) -> (S k, S_new)      S: d x d, k and v: d x 1
    read: (S, K)    -> S K               K: d x n, one query key per column

The update is S_new = lam*S + e k^T, with e = v - lam*S k for the delta rule and e = v
for the Hebbian rule. There are two ways to write it:

    direct    lam*S + e k^T              lam itself has to be a bf16 constant
    residual  S + (e k^T - (1-lam)*S)    only 1-lam does, and S is rounded once

bf16 has 8 significant bits, so 0.99 becomes 0.98828 and 0.999 becomes 1.0, while
0.01 and 0.001 survive to within 0.4%.

Elementwise ops are linalg.generic because torq-compile 2.3.2 won't put the named
ops (linalg.add) on the NPU.
"""

import argparse
from pathlib import Path

FORMS = ("direct", "residual")
RULES = ("delta", "hebbian")
_OPS = {"add": "arith.addf", "sub": "arith.subf", "mul": "arith.mulf"}


class _Body:
    def __init__(self):
        self.lines, self.n = [], 0

    def new(self) -> str:
        self.n += 1
        return f"%t{self.n}"

    def matmul(self, a, b, m, k, n):
        e, z, r = self.new(), self.new(), self.new()
        out = f"tensor<{m}x{n}xbf16>"
        self.lines += [
            f"{e} = tensor.empty() : {out}",
            f"{z} = linalg.fill ins(%zero : bf16) outs({e} : {out}) -> {out}",
            f"{r} = linalg.matmul ins({a}, {b} : tensor<{m}x{k}xbf16>, tensor<{k}x{n}xbf16>) "
            f"outs({z} : {out}) -> {out}",
        ]
        return r

    def binary(self, op, a, b, shape):
        """Elementwise op on two tensors of the same shape."""
        e, r = self.new(), self.new()
        ty = f"tensor<{'x'.join(map(str, shape))}xbf16>"
        self.lines += [
            f"{e} = tensor.empty() : {ty}",
            f"{r} = linalg.generic {{indexing_maps = [#ij, #ij, #ij], iterator_types = [\"parallel\", \"parallel\"]}} "
            f"ins({a}, {b} : {ty}, {ty}) outs({e} : {ty}) {{",
            "^bb0(%x: bf16, %y: bf16, %o: bf16):",
            f"  %q = {_OPS[op]} %x, %y : bf16",
            "  linalg.yield %q : bf16",
            f"}} -> {ty}",
        ]
        return r

    def scale(self, a, const, shape):
        e, r = self.new(), self.new()
        ty = f"tensor<{'x'.join(map(str, shape))}xbf16>"
        self.lines += [
            f"{e} = tensor.empty() : {ty}",
            f"{r} = linalg.generic {{indexing_maps = [#ij, #ij], iterator_types = [\"parallel\", \"parallel\"]}} "
            f"ins({a} : {ty}) outs({e} : {ty}) {{",
            "^bb0(%x: bf16, %o: bf16):",
            f"  %q = arith.mulf %x, {const} : bf16",
            "  linalg.yield %q : bf16",
            f"}} -> {ty}",
        ]
        return r

    def outer(self, e_vec, k_vec, d):
        """e k^T for two d x 1 columns."""
        a, b, e, r = self.new(), self.new(), self.new(), self.new()
        col, vec, mat = f"tensor<{d}x1xbf16>", f"tensor<{d}xbf16>", f"tensor<{d}x{d}xbf16>"
        self.lines += [
            f"{a} = tensor.collapse_shape {e_vec} [[0, 1]] : {col} into {vec}",
            f"{b} = tensor.collapse_shape {k_vec} [[0, 1]] : {col} into {vec}",
            f"{e} = tensor.empty() : {mat}",
            f"{r} = linalg.generic {{indexing_maps = [#i, #j, #ij], iterator_types = [\"parallel\", \"parallel\"]}} "
            f"ins({a}, {b} : {vec}, {vec}) outs({e} : {mat}) {{",
            "^bb0(%x: bf16, %y: bf16, %o: bf16):",
            "  %q = arith.mulf %x, %y : bf16",
            "  linalg.yield %q : bf16",
            f"}} -> {mat}",
        ]
        return r


_HEADER = """#ij = affine_map<(i, j) -> (i, j)>
#i = affine_map<(i, j) -> (i)>
#j = affine_map<(i, j) -> (j)>
"""


def step(form: str, lam: float, d: int = 128, rule: str = "delta") -> str:
    b, mat, col = _Body(), f"tensor<{d}x{d}xbf16>", f"tensor<{d}x1xbf16>"
    p = b.matmul("%S", "%k", d, d, 1)
    if form == "direct":
        const = lam
        err = "%v" if rule == "hebbian" else b.binary("sub", "%v", b.scale(p, "%c", (d, 1)), (d, 1))
        new = b.binary("add", b.scale("%S", "%c", (d, d)), b.outer(err, "%k", d), (d, d))
    elif form == "residual":
        const = 1.0 - lam
        err = "%v"
        if rule == "delta":
            err = b.binary("add", b.binary("sub", "%v", p, (d, 1)), b.scale(p, "%c", (d, 1)), (d, 1))
        change = b.binary("sub", b.outer(err, "%k", d), b.scale("%S", "%c", (d, d)), (d, d))
        new = b.binary("add", "%S", change, (d, d))
    else:
        raise ValueError(f"unknown form: {form}")
    body = "\n  ".join(b.lines)
    return (
        f"// {rule}, {form}, lam = {lam}\n{_HEADER}"
        f"func.func @step(%S: {mat}, %k: {col}, %v: {col}) -> ({col}, {mat}) {{\n"
        f"  %zero = arith.constant 0.0 : bf16\n  %c = arith.constant {const:.9e} : bf16\n  {body}\n"
        f"  return {p}, {new} : {col}, {mat}\n}}\n"
    )


def read(n: int, d: int = 128) -> str:
    b = _Body()
    r = b.matmul("%S", "%K", d, d, n)
    body = "\n  ".join(b.lines)
    return (
        f"func.func @read(%S: tensor<{d}x{d}xbf16>, %K: tensor<{d}x{n}xbf16>) -> tensor<{d}x{n}xbf16> {{\n"
        f"  %zero = arith.constant 0.0 : bf16\n  {body}\n  return {r} : tensor<{d}x{n}xbf16>\n}}\n"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--lams", type=float, nargs="+", default=[0.99, 0.999])
    ap.add_argument("--rule", choices=RULES, default="delta")
    ap.add_argument("--reads", type=int, nargs="+", default=[64, 512])
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for form in FORMS:
        for lam in args.lams:
            tag = form if args.rule == "delta" else f"{args.rule}_{form}"
            (args.out / f"step_{tag}_{lam}.mlir").write_text(step(form, lam, rule=args.rule))
    for n in args.reads:
        (args.out / f"read_{n}.mlir").write_text(read(n))
