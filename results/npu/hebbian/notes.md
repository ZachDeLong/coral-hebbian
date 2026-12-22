# Hebbian rule on the Coral NPU: results (2026-12-21)

**The Hebbian rule works on the chip too, and we predicted its output bit for bit before running it.** The way the decay is written matters more here than for the delta rule, because decay is the Hebbian rule's only way to forget.

Same setup as the [delta-rule run](../notes.md): bf16 state fed back on the device, d = 128, β = 1, 3 seeds × 32 streams per task, the same streams, 589,824 steps. The NPU's interrupt counter again rose by exactly two per call.

## Scores (3-seed means)

| | rebinding, % latest / % stale | recall, items of 512 |
|---|---|---|
| **λ = 0.99** | | |
| simulator, fp32 | 79.70 / 11.77 | 159.03 |
| simulator, bf16 | 79.70 / 11.74 | 158.99 |
| **NPU, residual form** | **79.77 / 11.65** | **158.75** |
| NPU, direct form | 79.23 / 8.81 | 135.85 |
| **λ = 0.999** | | |
| simulator, fp32 | 23.84 / 73.76 | 459.20 |
| simulator, bf16 | 23.24 / 74.37 | 459.90 |
| **NPU, residual form** | **23.23 / 74.38** | **460.02** |
| NPU, direct form | 8.24 / 88.07 | 478.85 |

These decode S on the PC. Doing the final read on the NPU changes no score by more than 0.06.

The high stale rate at λ = 0.999 comes from the rule, not the chip: full precision gives 74% too. The direct form makes it worse (88%), because bf16 stores 0.999 as 1 and old values never fade. It recalls more items for the same reason.

## Prediction check

The [predictions](predictions.md) and the forecast ([`predicted.csv`](predicted.csv)) were saved before the Hebbian step ran on the chip, but not committed first, so git can't show the order.

| # | prediction | outcome |
|---|---|---|
| 1 | the chip model, fitted only on the delta rule, is exact here too | ✅ held: all 24 forecast state hashes match, and so does every per-step readout ([`model_check.csv`](model_check.csv)) |
| 2 | residual form matches the bf16 simulator | ✅ held: within 0.1 point and 0.3 items |
| 3 | direct form at λ = 0.999 gives more stale answers and behaves like λ = 1 | ✅ held: 88.07% stale, against 88.07% for fp32 at λ = 1 |
| 4 | direct form at λ = 0.99 behaves like λ = 0.9877 | ✅ held: fp32 at 0.9877 gives 79.18 / 8.85 and 135.90 items |

Prediction 1 is the strongest test of the chip model so far. In the delta-rule run, its last two rounding rules were fitted after seeing results. Here nothing was adjusted.

## Limits

One board, one memory size, synthetic tasks, β = 1, two decay rates, one compiler version. INT8 state was run afterward: [results](../int8/notes.md).

## Reproduce

Follow the steps in [the delta-rule notes](../notes.md#reproduce) in a separate work folder, adding `--rule hebbian` to `step_mlir.py` and to `predict`, `compare` and `verify`, and writing to `results/npu/hebbian`. File names become `step_hebbian_residual_0.99.vmfb`, `rebind_0_hebbian_residual_0.99.npu.npz` and so on.
