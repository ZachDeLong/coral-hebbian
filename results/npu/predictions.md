# Delta rule on the NPU: predictions (written 2026-12-21, before any task stream ran on the chip)

Setup: delta rule, β = 1, d = 128, bf16 state fed back on the device. Seeds 0–2, 32 streams each, rebinding (64 keys, T = 1024) and recall (T = 512), λ = 0.99 and 0.999. The step is written two ways (`board/step_mlir.py`):

- **direct:** `λS + e kᵀ`. λ becomes a bf16 constant, so 0.99 turns into 0.98828 (253/256) and 0.999 into exactly 1.
- **residual:** `S + (e kᵀ − (1−λ)S)`. Only 1−λ has to be a bf16 constant, and it survives to within 0.4%.

Already seen before writing this: four short runs on made-up data (2 streams × 40 steps), used to fit the rounding rules in `fastweight/npu.py`. That model matched those runs bit for bit.

1. **The chip model is exact.** The NPU's final S matches `fastweight/npu.py` bit for bit on every task stream. Any mismatch counts as a miss.
2. **The residual form matches the simulator.** Against the simulator's bf16 at the same λ: current and stale within 1 point on rebinding, recall within 1.5 items (3-seed means).
3. **The direct form behaves like the wrong λ.** It lands within the same margins of the simulator run at λ = 0.98828 and λ = 1, not at 0.99 and 0.999. Recall is where this could show.
4. **Rounding after every operation costs nothing measurable** beyond the λ error, because writes are several bf16 steps wide (the write-size rule).
