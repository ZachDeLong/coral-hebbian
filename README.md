# coral-hebbian

**Can a brain-style memory keep learning when it's stored in 8-bit or 4-bit integers?**

In simulation, 8-bit mostly works and 4-bit mostly doesn't:

- **INT8** recall stays within about 6% of full precision, as long as old memories slowly fade.
- **INT4** fails in a stranger way. After a value changes, a Hebbian memory often keeps giving the old one: 57% stale answers in the test below, against 12% at full precision.
- **bf16**, the main format on the chip this is meant for, has matched full precision in every simulated test, and now **on the chip itself**.

![Share of latest, older and wrong answers for each storage format, for the Hebbian and delta rules](results/rebind/answers.png)

*What the memory answers after each of 64 keys has been given a new value about 16 times (decay λ = 0.99, 3 seeds). The delta rule is a variant that subtracts the old value when it writes a new one.*

> **Status:** both rules run on the Coralboard's NPU in bf16 and match the simulator. Everything else here, including all INT8 and INT4 results, is simulation (PyTorch, fake quantization). Findings are **preliminary**: 3–10 seeds, one memory size (d = 128), synthetic tasks.

## Why this matters

NPUs like the Coral NPU on Google's Coralboard (Synaptics Astra SL2619, 1 TOPS) only run inference: a model's weights are fixed when it's compiled, so it can't learn anything new on the device. A *fast-weight* memory gets around that. It learns by updating a state matrix S on every step, and to the NPU that's just a tensor carried from one step to the next. The catch is that the chip stores that tensor in low precision, so every write gets rounded.

## Findings

**1. bf16 and INT8 hold up.** bf16 matched fp32 on both tasks at every decay rate we tried. INT8 (static scale, nearest rounding) depends on the update rule:

- **Delta rule:** recall within 1.5% of fp32, and about the same rate of stale answers.
- **Hebbian:** up to 6% *more* items recalled, because rounding slows the forgetting a little. The cost is slightly staler answers when values change (at λ = 0.998, 61% stale against 55%).

INT8 does need some decay. With none (λ = 1), it loses ground as a Hebbian memory fills up (table in finding 3).

**2. INT4 makes a Hebbian memory answer from the past.** Rounding creates a dead zone: when decay would shrink a small entry by less than half a step, it rounds back to where it was and never fades. In plain recall that looks like a bonus (λ = 0.97: 152 items recalled, against 67 for fp32). When the same keys get new values, the old ones never clear:

| λ = 0.99, % latest / % stale | fp32 | INT4, static scale | INT4, dynamic scale |
|---|---|---|---|
| Hebbian | 80 / 12 | 15 / 57 | 1 / 79 |
| delta rule | 86 / 1 | 94 / 1 | 86 / 4 |

The delta rule avoids this because it forgets by subtracting the old value, not by decaying. It isn't immune to INT4, though: with λ ≥ 0.999 and a dynamic scale, new writes round away and it gets almost nothing right. A Hebbian memory with λ ≥ 0.999 all but stops learning at INT4 under either scale.

**3. One rule explains most of this: a write has to be big enough to survive rounding.** With a static scale and nearest rounding, every configuration whose average write is at least about 0.64 of a rounding step stayed close to fp32 (0.99–1.06×). At about half a step and below, all bets are off: recall ranged from 0.01× to 2.25×, depending on the update rule and λ.

![Recall relative to fp32, against write size in quantization steps](results/writesize/collapse_recalled.png)

The rule made a prediction we could test. Without decay, a Hebbian memory keeps growing, so each write shrinks relative to the fixed INT8 step, and INT8 should start failing after about 1,000–2,000 writes. It did:

| writes stored (λ = 1) | write size (steps) | recall vs fp32 |
|---|---|---|
| 512 | 0.71 | 0.99 |
| 1024 | 0.51 | 0.94 |
| 2048 | 0.37 | 0.85 |
| 4096 | 0.25 | 0.74 |

With λ = 0.999, INT8 stayed at 0.99–1.02× at all four lengths. Two common fixes didn't help INT8: stochastic rounding adds more noise than the bias it removes (0.60 at 4096 writes), and rescaling on every step re-rounds every entry.

**4. We got bf16 wrong, and the mistake was useful.** Before running it, we [committed a prediction](results/bf16/predictions.md) that bf16 would stop forgetting at λ ≥ 0.998, for the same dead-zone reason as INT4. It didn't. The prediction only considered entries sitting still, but every step also adds a write, and a typical write is 4–15 bf16 steps wide. That makes the rounding errors vary from step to step instead of cancelling the decay each time. It's the rule from finding 3 again. ([results](results/bf16/notes.md))

**5. It works on the real chip, if you write the decay carefully.** We ran both rules on the NPU in bf16, 589,824 steps each, with S staying on the device. In bf16, a decay of 0.99 gets stored as 0.988, and 0.999 as exactly 1, so the obvious `λ·S + write` forgets at the wrong rate. Writing the same update as `S + (write − (1−λ)·S)` fixes it. For the delta rule:

| items recalled of 512 | λ = 0.99 | λ = 0.999 |
|---|---|---|
| simulator, fp32 | 97.7 | 152.8 |
| NPU, `S + (write − (1−λ)·S)` | 97.7 | 152.8 |
| NPU, `λ·S + write` | 89.2 | 161.2 (never forgets) |

The Hebbian rule matches the simulator too, and there the obvious form does more harm: at λ = 0.999 it raises stale answers from 74% to 88%, because decay is that rule's only way to forget.

We also worked out how the chip rounds. [`fastweight/npu.py`](fastweight/npu.py), fitted on delta-rule runs, then predicted all 24 Hebbian runs bit for bit before they ran. ([delta](results/npu/notes.md), [Hebbian](results/npu/hebbian/notes.md))

**What to run on the chip:** the delta rule, stored as bf16, or as INT8 with one static scale for the whole state. The chip's Torq compiler supports INT4 only for weights, not for state like S, so the INT4 results are about low-precision memory in general.

**Full numbers and caveats:** [recall](results/phase1-notes.md) · [write size](results/writesize/notes.md) · [changing values](results/rebind/notes.md) · [bf16](results/bf16/notes.md) · on the NPU: [delta](results/npu/notes.md), [Hebbian](results/npu/hebbian/notes.md)

## How it works

The memory stores key→value pairs in S, using one of two update rules:

```
S <- λ·S + β·v·kᵀ            Hebbian: strengthen the key→value association, let old ones decay
S <- λ·S + β·(v - λ·S·k)·kᵀ  delta rule: write only the error, which overwrites the old value
```

λ sets how fast old memories fade (λ = 1 means never). The experiments:

- **Recall:** stream T random key→value pairs into the memory, then query every key and decode against a codebook of 256 values. Accuracy by *age* (writes since a pair was stored) gives the whole forgetting curve in one run.
- **Rebinding:** 64 keys each get a new value about 16 times over 1024 writes. The right answer is a key's latest value. Decoding an older one counts as stale.
- **Quantization:** after every write, S is snapped to a symmetric integer grid (saturating), and the math inside a step stays float. The grid is **static** (calibrated on a held-out float run, the way a compiled model would be) or **dynamic** (rescaled every step). Rounding is **nearest** or **stochastic**.
- Every config sees the identical stream for a given seed, so comparisons are paired.

## Next

1. **Find where bf16 breaks.** Its rounding step is relative to the entry, so writes shrink relative to it as entries grow: very long memories with no decay, or the same association written hundreds of times.
2. **More on the board** ([bring-up notes](docs/board-bringup.md)): INT8 state, where the chip's own requantization comes into play.
3. **Demo:** a camera few-shot learner. Show the Coralboard a new object a few times and it recognizes it afterward, learning with no backprop.

## Reproduce

```bash
python -m venv .venv
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu   # Windows paths; use .venv/bin on macOS/Linux
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pytest -q

# recall sweep (about 1 min per seed on a laptop CPU)
.venv/Scripts/python experiments/sweep.py --seeds 10 --out results/multiseed
# write-size test
.venv/Scripts/python experiments/sweep.py --seeds 3 --out results/writesize/T512
.venv/Scripts/python experiments/sweep.py --seeds 3 --T 4096 --lams 0.999 1.0 --out results/writesize/T4096
.venv/Scripts/python experiments/collapse.py results/writesize/*/summary.csv
# rebinding
.venv/Scripts/python experiments/rebind_sweep.py --seeds 3
# bf16, and the chart at the top
.venv/Scripts/python experiments/sweep.py --seeds 3 --lams 0.99 0.995 0.997 0.998 0.999 1.0 --out results/bf16/recall
.venv/Scripts/python experiments/rebind_sweep.py --seeds 3 --lams 0.99 0.995 0.997 0.998 0.999 1.0 --out results/bf16/rebind
.venv/Scripts/python experiments/answers.py
```

Add `--quick` to any sweep for a few-second smoke test.

## Layout

```
fastweight/quant.py        fake quantization (nearest / stochastic, saturating)
fastweight/memory.py       update rules + quantized state carrier, write-size tracking
fastweight/recall.py       recall task, calibration
fastweight/rebind.py       rebinding task
experiments/sweep.py       recall grid: CSVs + forgetting-curve plots
experiments/collapse.py    quantized/fp32 against write size
experiments/rebind_sweep.py  rebinding grid
experiments/answers.py     the chart at the top of this README
fastweight/npu.py          the memory step with the NPU's exact bf16 rounding
board/                     the step as MLIR, its compile script, and the on-board runner
experiments/npu.py         NPU against simulator: streams, predictions, scoring
tests/                     dead zone, stochastic unbiasedness, exact recall, delta overwrite, rebind scoring
results/                   CSVs, plots, and notes for every run above
```

## License

MIT, see [LICENSE](LICENSE).
