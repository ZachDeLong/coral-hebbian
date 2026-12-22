# INT8 state on the Coral NPU: results (2026-12-21)

**INT8 works on the chip too, if only the change to S is rounded.** Written that way, the NPU matches the INT8 simulator for both rules. The more obvious versions round in a way that pushes the memory steadily upward, and at slow decay that ruins the Hebbian rule.

Same setup as the [bf16 runs](../notes.md): d = 128, β = 1, 3 seeds × 32 streams per task, the same streams, both rules, two decay rates. S is stored as int8 codes and fed back on the device. The math inside a step is bf16. Each task, rule and decay has one fixed scale, set in advance from a separate float run. That makes 72 runs and 1,769,472 steps.

## Three ways to write the step

w is the write divided by the scale, and `int8()` is the chip's cast.

| form | update | what goes wrong |
|---|---|---|
| direct | `int8(λS + w)` | λ is stored in bf16, so 0.999 becomes 1. Also rounds twice. |
| residual | `int8(S + (w − (1−λ)S))` | rounds twice |
| **split** | `int8(S + int8(w − (1−λ)S))` | nothing we could measure: the final sum is exact |

## Scores (3-seed means)

| | rebinding, % latest / % stale | recall, items of 512 |
|---|---|---|
| **Delta rule, λ = 0.99** | | |
| simulator, fp32 | 85.92 / 0.76 | 97.70 |
| simulator, INT8 | 86.57 / 0.65 | 99.12 |
| **NPU, split** | **86.54 / 0.67** | **99.04** |
| NPU, residual | 87.26 / 0.59 | 100.74 |
| NPU, direct | 83.12 / 1.01 | 91.72 |
| **Delta rule, λ = 0.999** | | |
| simulator, fp32 | 99.66 / 0.02 | 152.80 |
| simulator, INT8 | 99.66 / 0.03 | 153.03 |
| **NPU, split** | **99.64 / 0.02** | **153.20** |
| NPU, residual | 99.87 / 0.02 | 156.66 |
| NPU, direct | 99.01 / 0.23 | 163.34 |
| **Hebbian, λ = 0.99** | | |
| simulator, fp32 | 79.70 / 11.77 | 159.03 |
| simulator, INT8 | 80.01 / 12.29 | 164.62 |
| **NPU, split** | **80.08 / 12.24** | **164.38** |
| NPU, residual | 79.36 / 13.85 | 173.07 |
| NPU, direct | 79.31 / 10.43 | 145.48 |
| **Hebbian, λ = 0.999** | | |
| simulator, fp32 | 23.84 / 73.76 | 459.20 |
| simulator, INT8 | 19.86 / 76.99 | 461.56 |
| **NPU, split** | **19.81 / 77.08** | **461.50** |
| NPU, residual | 4.54 / 87.04 | 434.79 |
| NPU, direct | 2.05 / 89.65 | 408.38 |

These decode S on the PC. Doing the final read on the NPU changes no average by more than 0.06.

Against full precision, the split delta rule is within 1 point and 1.4% of recall. The split Hebbian rule recalls up to 3.4% more items at λ = 0.99, and gives 4 points fewer latest answers at 0.999. The simulator shows the same differences, so they come from INT8 and not from the chip.

The residual form's extra recall isn't an advantage. It comes from forgetting less, which costs the Hebbian rule more stale answers.

## Why rounding the sum fails

bf16 has 8 significant bits, so a sum between 64 and 128 is first rounded to the nearest 0.5. About half the time it lands exactly halfway between two int8 codes, and the chip always rounds halves up. That happens to every large entry on every step, so S creeps upward.

To check the cause, we reran the chip model with one change: halves go to the nearest even code ([`drift.csv`](drift.csv), seed 0, simulated only). For the Hebbian rule at λ = 0.999:

| form | halves | average code | % latest / % stale |
|---|---|---|---|
| residual | up (the chip) | 38.1 | 4.1 / 86.8 |
| residual | to even | 0.0 | 20.0 / 77.1 |
| split | up (the chip) | 1.4 | 19.5 / 77.5 |
| split | to even | 0.0 | 19.7 / 77.1 |
| direct | up (the chip) | 53.5 | 2.1 / 89.7 |
| direct | to even | 0.0 | 7.7 / 89.0 |

The average code should be near 0. The direct form stays broken without the drift, because its λ is 1.

## Prediction check

The [predictions](predictions.md) and the forecast ([`predicted.csv`](predicted.csv)) were saved before these streams ran on the chip, but not committed first, so git can't show the order. The predictions were written before the forecast's scores were computed.

| # | prediction | outcome |
|---|---|---|
| 1 | the chip model is exact | ✅ held: all 72 runs match bit for bit, final state and every readout ([`npu.csv`](npu.csv)) |
| 2 | split matches the INT8 simulator within 1 point and 1.5 items | ✅ held: within 0.1 point and 0.25 items |
| 3 | residual drifts at λ = 0.999, but stays within those margins at 0.99 | ⚠️ half right: it drifts at 0.999 (Hebbian), but it also misses at 0.99. Hebbian recall is 8.5 items over and stale 1.6 points over, and delta recall 1.6 items over |
| 4 | direct is the worst form at λ = 0.999, with Hebbian stale at least 5 points over the simulator | ✅ held for the Hebbian rule: 12.7 points over |

For prediction 1, the chip's cast had already been tested on all 65,536 bf16 inputs, and the model had matched 24 development runs on another seed.

For the delta rule at λ = 0.999, direct has the lowest rebinding score of the three but the highest recall, because it doesn't forget.

## Speed

0.56–0.64 ms per step, about the same as bf16. INT8 halves the size of S (16 KB instead of 32 KB) but doesn't save time here, since the math is still bf16.

## Limits

One board, one memory size, synthetic tasks, β = 1, two decay rates, one compiler version. The math inside a step is bf16, so this tests INT8 storage, not all-integer math. No run used λ = 1. There, the simulator says the INT8 Hebbian rule starts failing after 1,000–2,000 writes.

The runs were paused once, after 43 of 72. One run was stopped partway and redone. The NPU's interrupt counter rose by exactly two per call over the last 29 runs. The stopped run makes that check inexact for the first 43.

## Reproduce

```bash
python experiments/npu_int8.py prepare WORK           # task streams and fixed scales
python board/step_int8_mlir.py WORK/scales.json WORK
bash board/compile.sh WORK --iree-input-type=tosa-torq    # Linux x86-64 with torq-compiler 2.3.2
python experiments/npu_int8.py predict WORK
# on the board, for each task (rebind: read_64, recall: read_512), rule, λ, form and seed:
python run_stream.py rebind_0.npz step_rebind_delta_0.99_split.vmfb read_64.vmfb rebind_delta_0.99_split_0.npu.npz --state int8
# copy the .npu.npz files back to WORK, then:
python experiments/npu_int8.py compare WORK
python experiments/npu_int8.py drift WORK             # the halves-to-even check
```

Raw NPU outputs aren't in the repo.
