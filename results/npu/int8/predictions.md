# INT8 state on the NPU: predictions (written 2026-12-21, before any scores were computed)

S is stored as int8 codes with one fixed scale per task, rule and decay, calibrated on a held-out float run. The math inside a step is bf16, because the NPU's int8 add is affected by torq-compiler#28. Same streams as the bf16 runs: seeds 0–2, 32 streams each, rebinding and recall, both rules, λ = 0.99 and 0.999. Three ways of writing the step (`board/step_int8_mlir.py`):

- **direct** `int8(λS + w)`
- **residual** `int8(S + (w − (1−λ)S))`
- **split** `int8(S + int8(w − (1−λ)S))`

Seen before writing this: the chip's bf16 → int8 cast on all 65,536 inputs (saturates, exact halves go up), and development runs on another seed (100), where the chip model was exact in all 24 and some λ = 0.999 states reached code 127. No development run was scored.

The worry is double rounding. In bf16, a sum between 64 and 128 is first rounded to the nearest 0.5. About half the time it lands on an exact half, which the cast then rounds up. That should push large entries steadily upward. `split` avoids it, because the sum of two whole numbers this small is exact.

1. **The chip model is exact:** all 72 runs match its forecast bit for bit, final state and every readout.
2. **Split matches the INT8 simulator** at the same scale: latest and stale within 1 point on rebinding, recall within 1.5 items (3-seed means).
3. **Residual drifts at λ = 0.999.** For at least one rule and task it misses the simulator by more than those margins, in the worse direction. At λ = 0.99 decay keeps entries small, so it stays within them.
4. **Direct is the worst form at λ = 0.999.** λ rounds to 1, and the drift has nothing to oppose it. Hebbian stale answers rise by at least 5 points over the simulator.
