# Delta rule on the Coral NPU: results (2026-12-21)

**The memory works on the chip.** Written the right way, the bf16 delta rule on the NPU scores the same as the simulator to within 0.05 (points or items). Written the obvious way, it runs at the wrong decay rate.

Setup: Coralboard (SL2619), Astra SDK 2.5.0, Torq compiler and runtime 2.3.2, compiled with both CPU fallbacks off. d = 128, β = 1, 3 seeds × 32 streams per task. S stays on the device and is fed back every step: 589,824 steps in all. The NPU's interrupt counter rose by exactly two per call.

## Scores (3-seed means)

| | rebinding, % latest / % stale | recall, items of 512 |
|---|---|---|
| **λ = 0.99** | | |
| simulator, fp32 | 85.92 / 0.76 | 97.70 |
| simulator, bf16 | 85.92 / 0.78 | 97.68 |
| **NPU, residual form** | **85.92 / 0.78** | **97.68** |
| NPU, direct form | 81.75 / 1.09 | 89.17 |
| **λ = 0.999** | | |
| simulator, fp32 | 99.66 / 0.02 | 152.80 |
| simulator, bf16 | 99.64 / 0.02 | 152.82 |
| **NPU, residual form** | **99.66 / 0.02** | **152.78** |
| NPU, direct form | 99.89 / 0.02 | 161.24 |

These decode S on the PC. Doing the final read on the NPU too changes recall by at most 0.02 items and rebinding not at all.

## Why the form matters

bf16 has 8 significant bits, which is coarse near 1. In the direct form, `λS + e kᵀ`, λ is a constant in the graph, so 0.99 becomes 0.98828 and 0.999 becomes exactly 1 (no decay). The residual form, `S + (e kᵀ − (1−λ)S)`, is the same math, but its constant is 1−λ, which bf16 stores to within 0.4%.

Rounding `λS` before adding the write also shifts the decay. Measured on the final states, the direct form at λ = 0.99 really decays at 0.98769, not 0.98828. The fp32 simulator at 0.98769 gives 81.84 / 1.07 and 89.18 items, which accounts for the chip's scores.

The direct form's higher scores at λ = 0.999 aren't an advantage. It simply isn't forgetting, which these streams don't punish.

## Prediction check

The predictions are in [`predictions.md`](predictions.md). They were written before the task streams ran, but not committed first, so git can't show the order.

| # | prediction | outcome |
|---|---|---|
| 1 | the first chip model is bit-exact | ❌ missed: 97.7–99.8% of state entries matched (see below) |
| 2 | residual form matches the bf16 simulator | ✅ held, by a wide margin |
| 3 | direct form behaves like λ = 0.98828 and λ = 1 | ⚠️ held at λ = 0.999; at 0.99, recall was 1.9 items below (margin 1.5) |
| 4 | rounding every operation costs nothing beyond the λ error | ⚠️ true for the residual form; in the direct form at 0.99 it adds extra decay |

## How the chip rounds

`fastweight/npu.py` now reproduces the NPU **bit for bit**: every final state and every per-step readout in all 24 runs ([`model_check.csv`](model_check.csv)). The rules:

- Every operation's result is rounded to bf16, not just the stored state.
- Add and subtract: exact ties go to even.
- Elementwise multiply: ties go to even at even positions along the last axis, and toward +∞ at odd positions.
- Matrix-vector product: summed left to right in float32, then rounded.

The first version, used for the forecast in `predicted.csv`, lacked the float32 summation and the tie rule for the small `c·p` product. Both were fitted **after** seeing the results, using seed 0 only. The 16 runs on seeds 1 and 2 are the held-out check, and all matched. So the exact model is post hoc, but it was tested on data it wasn't fitted to.

Torq's own host simulator also matched the chip bit for bit wherever we compared them (four short made-up runs, and four full rebinding streams for each of two versions).

## Speed

About 0.55 ms per step, including copying k and v in and the readout out. Not optimized.

## Limits

One board, one memory size, synthetic tasks, the delta rule only, β = 1, two decay rates. INT8 hasn't run on the chip. The rounding rules were checked only with this compiler version. The Hebbian rule was run afterward: [results](hebbian/notes.md).

## Reproduce

```bash
python board/step_mlir.py WORK && bash board/compile.sh WORK    # compile.sh needs Linux x86-64 with torq-compiler 2.3.2
python experiments/npu.py prepare WORK
python experiments/npu.py predict WORK results/npu
# on the board, for each task (rebind: read_64, recall: read_512), seed, form and λ:
python run_stream.py rebind_0.npz step_residual_0.99.vmfb read_64.vmfb rebind_0_residual_0.99.npu.npz
# copy the .npu.npz files back to WORK, then:
python experiments/npu.py compare WORK results/npu
python experiments/npu.py verify WORK results/npu
```

Rerunning `predict` uses the final chip model, so its `model_*` rows will differ slightly from the committed forecast. Raw NPU outputs (about 10 MB per run) aren't in the repo.
