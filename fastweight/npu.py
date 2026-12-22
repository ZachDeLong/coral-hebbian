"""The memory step as the Coral NPU computes it in bf16.

The simulator in `memory.py` does a whole step in float32 and rounds S once. The NPU
stores every intermediate result as bf16, so it rounds after each operation. These rules
reproduce it bit for bit (results/npu/notes.md):

    add, subtract            exact ties go to even
    elementwise multiply     ties go to even at even positions, toward +infinity at odd
                             ones, counting along the last axis
    matrix-vector product    summed left to right in float32, then rounded, ties to even

`step` follows the two graphs in board/step_mlir.py operation by operation:

    direct    lam*S + e k^T              delta: e = v - lam*p,  p = S k
    residual  S + (e k^T - (1-lam)*S)    delta: e = (v - p) + (1-lam)*p

For the Hebbian rule e = v in both.
"""

import torch

FORMS = ("direct", "residual")


def round_bf16(x: torch.Tensor, multiply: bool = False) -> torch.Tensor:
    """Round to 8 significant bits. Give it float64, so x itself hasn't been rounded yet."""
    m, e = torch.frexp(x)  # x = m * 2^e with 0.5 <= |m| < 1
    q = torch.round(m * 256)  # ties to even
    if multiply:
        q[..., 1::2] = torch.floor(m[..., 1::2] * 256 + 0.5)
    return torch.ldexp(q, e - 8)


def constant(form: str, lam: float) -> float:
    """The one constant baked into each graph, after the compiler converts it to bf16."""
    c = {"direct": lam, "residual": 1.0 - lam}[form]
    return torch.tensor(c, dtype=torch.float32).to(torch.bfloat16).item()


def matvec(S: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    terms = (S * k[:, None, :]).float().unbind(-1)
    total = terms[0].clone()
    for x in terms[1:]:
        total += x
    return round_bf16(total.double())


def step(S: torch.Tensor, k: torch.Tensor, v: torch.Tensor, form: str, lam: float, rule: str = "delta"):
    """S: (B, d, d), k and v: (B, d), all float64 holding bf16 values. Returns (S k, S_new)."""
    c = constant(form, lam)
    add, mul = round_bf16, lambda x: round_bf16(x, multiply=True)
    p = matvec(S, k)
    if form not in FORMS:
        raise ValueError(f"unknown form: {form}")
    if rule == "hebbian":
        err = v
    elif rule == "delta":
        err = add(v - mul(c * p)) if form == "direct" else add(add(v - p) + mul(c * p))
    else:
        raise ValueError(f"unknown rule: {rule}")
    write, decay = mul(err[:, :, None] * k[:, None, :]), mul(c * S)
    return p, add(decay + write) if form == "direct" else add(S + add(write - decay))


INT8_FORMS = ("direct", "residual", "split")


def to_int8(x: torch.Tensor) -> torch.Tensor:
    """The NPU's bf16 -> int8 cast: exact halves go toward +infinity, and it saturates."""
    return torch.floor(x + 0.5).clamp(-128, 127)


def step_int8(S: torch.Tensor, k: torch.Tensor, v: torch.Tensor, form: str, lam: float, scale: float,
              rule: str = "delta"):
    """The step in board/step_int8_mlir.py. S holds int8 codes as float64. Returns (S k * scale, S_new)."""
    if form not in INT8_FORMS or rule not in ("delta", "hebbian"):
        raise ValueError(f"unknown form or rule: {form}, {rule}")
    c = constant("direct" if form == "direct" else "residual", lam)
    bf16 = lambda x: torch.tensor(x, dtype=torch.float32).to(torch.bfloat16).item()
    add, mul = round_bf16, lambda x: round_bf16(x, multiply=True)
    p = mul(matvec(S, k) * bf16(scale))
    err = v
    if rule == "delta":
        err = add(v - mul(c * p)) if form == "direct" else add(add(v - p) + mul(c * p))
    write = mul(err[:, :, None] * mul(k * bf16(1.0 / scale))[:, None, :])
    faded = mul(c * S)
    if form == "direct":
        return p, to_int8(add(faded + write))
    change = add(write - faded)
    return p, to_int8(add(S + (to_int8(change) if form == "split" else change)))
