# coral-hebbian

**Can a brain-style memory keep learning on a chip that stores its numbers in very few bits?**

On Google's Coralboard, yes. We ran the memory on the board's NPU for almost three million steps. In bf16 (16 bits per number) it stays within a point of full precision. INT8 (8 bits) works on the chip too, as long as you're careful about what gets rounded. At 4 bits, which we could only simulate, something stranger happens: the memory keeps giving you the old answer.

![64 squares per memory, one for each key, while the keys keep getting new values. Full precision and bf16 stay mostly on the latest answer. The 4-bit Hebbian memory fills up with old answers. The 4-bit delta rule stays on the latest.](docs/media/replay.gif)

*Each square is one key, and each key gets a new value about 16 times. Blue means the memory gives the latest value, orange an older one, gray something wrong. The squares show one run. The percentages cover all 96. All panels use the Hebbian rule unless labeled, with decay λ = 0.99.*

| Stored as | Does the memory hold up? | Tested on |
|---|---|---|
| **bf16** | Yes, it matches full precision | **the chip** and simulation |
| **INT8** | Delta rule: yes. Hebbian: mostly, with a few more old answers, and only if old memories slowly fade | **the chip** and simulation |
| **INT4** | Hebbian: no, 57% old answers. Delta rule: mostly, if the rounding scale is fixed | simulation |

> **Preliminary:** one board, one memory size (128 × 128), synthetic tasks, 3–10 seeds.

## Why this matters

An NPU runs a neural network whose weights were fixed when it was compiled, so it can't learn anything new on the device. A *fast-weight* memory gets around that. It learns by updating a matrix S on every step, and to the chip S is just another input and output.

![A key and value go into a fixed update step on the NPU, which returns an answer and a new memory S that feeds back into the next step.](docs/media/loop.svg)

The catch is that S is stored in low precision, so every write gets rounded. This project measures what that rounding does to the memory.

There are two ways to write:

```
S <- λ·S + β·v·kᵀ            Hebbian: link key k to value v, let old links fade
S <- λ·S + β·(v - λ·S·k)·kᵀ  delta rule: write only the error, which overwrites the old value
```

λ sets how fast old memories fade. At λ = 1 they never do.

## What we found

### 1. It works on the real chip, if you're careful what gets rounded

**bf16.** We ran both rules on the NPU, 589,824 steps each, with S staying on the device. bf16 can't store numbers near 1 precisely: 0.99 becomes 0.988, and 0.999 becomes exactly 1. So the obvious `λ·S + write` forgets at the wrong rate. Writing the same update as `S + (write − (1−λ)·S)` fixes it.

![The careful form matches the simulator for both rules. The obvious form recalls fewer items at decay 0.99 and gives more old answers at 0.999.](docs/media/chip.png)

The 74% old answers on the right are the Hebbian rule's own weakness at slow decay, since full precision has them too. The delta rule gives 0.02% there.

**INT8.** The careful bf16 form isn't enough here. The chip does the math in bf16 and then rounds to INT8, so each sum gets rounded twice, and it always rounds exact halves up. Large entries land on a half about every other step, so the whole memory creeps upward. The fix is to round only the change and then add it, which is exact: `S + round(write − (1−λ)·S)`.

![In INT8, rounding only the change stays close to full precision. Rounding the sum, or using the obvious form, leaves the Hebbian rule with 5% and 2% latest answers at decay 0.999, against 24% at full precision.](docs/media/chip-int8.png)

Written that way, the chip matches the INT8 simulator for both rules. The delta rule stays within 1.4% of full-precision recall. The Hebbian rule at λ = 0.999 gives 20% latest answers against 24%, and the simulator shows the same loss.

**We can also predict the chip exactly.** We worked out how it rounds and put that in [`fastweight/npu.py`](fastweight/npu.py). Fitted only on delta-rule runs, it then predicted all 24 Hebbian runs bit for bit before they ran. With the INT8 rounding added, it did the same for all 72 INT8 runs. ([delta-rule results](results/npu/notes.md), [Hebbian results](results/npu/hebbian/notes.md), [INT8 results](results/npu/int8/notes.md))

### 2. At 4 bits, a Hebbian memory answers from the past

![Share of latest, older and wrong answers for each storage format, for the Hebbian and delta rules](results/rebind/answers.png)

Rounding creates a dead zone. When decay would shrink a small entry by less than half a rounding step, it rounds back to where it was and never fades. In plain recall that looks like a bonus (at λ = 0.97, 152 items recalled against 67 at full precision). When keys get new values, the old ones never clear.

The delta rule avoids this because it forgets by subtracting the old value, not by fading it. It isn't immune, though. If the rounding scale adjusts every step, new writes round away and it gets 3% right or less from λ = 0.995 up. With a fixed scale it stays above 90%, but recalls 15–27% fewer items than full precision at λ ≥ 0.999. A 4-bit Hebbian memory with λ ≥ 0.999 all but stops learning under either scale.

INT8 holds up much better in simulation. The delta rule stays within 1.5% of full-precision recall. The Hebbian rule recalls up to 6% *more*, because rounding slows its forgetting, at the cost of slightly more old answers (61% against 55% at λ = 0.998). ([full results](results/rebind/notes.md))

### 3. A write has to be big enough to survive rounding

One rule explains most of the INT8 and INT4 results. With a static scale and nearest rounding, every configuration whose average write is at least about 0.64 of a rounding step stayed close to fp32 (0.99–1.06×). At about half a step and below, all bets are off: recall ranged from 0.01× to 2.25×, depending on the update rule and λ.

![Recall relative to fp32, against write size in quantization steps](results/writesize/collapse_recalled.png)

The rule made a prediction we could test. Without decay, a Hebbian memory keeps growing, so each write shrinks relative to the fixed INT8 step, and INT8 should start failing after about 1,000–2,000 writes. It did:

| writes stored (λ = 1) | write size (steps) | recall vs fp32 |
|---|---|---|
| 512 | 0.71 | 0.99 |
| 1024 | 0.51 | 0.94 |
| 2048 | 0.37 | 0.85 |
| 4096 | 0.25 | 0.74 |

With λ = 0.999, INT8 stayed at 0.99–1.02× at all four lengths. Two common fixes didn't help INT8: stochastic rounding adds more noise than the bias it removes (0.60 at 4096 writes), and rescaling on every step re-rounds every entry.

### 4. We got bf16 wrong, and the mistake was useful

Before running it, we [committed a prediction](results/bf16/predictions.md) that bf16 would stop forgetting at λ ≥ 0.998, for the same dead-zone reason as INT4. It didn't. The prediction only considered entries sitting still, but every step also adds a write, and a typical write is 4–15 bf16 steps wide. That makes the rounding errors vary from step to step instead of cancelling the decay each time. It's finding 3 again. ([results](results/bf16/notes.md))

### 5. Separately trained memories can be added together

In simulation, 16 memories that each learned 32 pairs were added up and rounded once. At INT8 with λ = 0.99, the merged Hebbian memory recalls 92% of all 512 pairs. One memory that learned all 512 itself recalls 32%, because its early pairs fade while it learns the later ones. With λ = 0.999 the gap is small (93.5% against 90%). The catch: 16 memories take 16 times the space while they learn. Not run on the chip yet. ([results](results/merge/notes.md))

## What to run on the chip

Use the delta rule, stored as bf16, with the decay written as `S + (write − (1−λ)·S)`. INT8 halves the size of S and scores about the same, but it needs a scale picked in advance and the change rounded before it's added. It isn't faster, because the math is still bf16. The chip's Torq compiler supports INT4 only for weights, not for a changing state like S, so the INT4 results are about low-precision memory in general.

## Next

1. **Find where bf16 breaks.** Its rounding step grows with the entry, so very long memories with no decay, or the same pair written hundreds of times, should eventually fail.
2. **A camera demo:** show the board a new object a few times and have it recognize the object afterward, with no training run.

## How the experiments work

- **Recall:** store random key→value pairs, then query every key and pick the closest of 256 possible values. Scoring by age gives the whole forgetting curve in one run.
- **Rebinding:** 64 keys each get a new value about 16 times over 1024 writes. The right answer is a key's latest value. An older one counts as stale.
- **Rounding:** in the simulator, S is snapped to a symmetric integer grid after every write, and the math inside a step stays float. The grid is **static** (fixed in advance from a separate float run, as a compiled model would be) or **dynamic** (rescaled every step). Rounding is **nearest** or **stochastic**.
- Every setup sees the same stream for a given seed, so comparisons are paired.

**Full numbers and caveats:** [recall](results/phase1-notes.md) · [write size](results/writesize/notes.md) · [changing values](results/rebind/notes.md) · [bf16](results/bf16/notes.md) · on the NPU: [delta](results/npu/notes.md), [Hebbian](results/npu/hebbian/notes.md), [INT8](results/npu/int8/notes.md)

## Reproduce

<details>
<summary>Run the simulations and redraw the charts</summary>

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
# bf16, and the chart in finding 2
.venv/Scripts/python experiments/sweep.py --seeds 3 --lams 0.99 0.995 0.997 0.998 0.999 1.0 --out results/bf16/recall
.venv/Scripts/python experiments/rebind_sweep.py --seeds 3 --lams 0.99 0.995 0.997 0.998 0.999 1.0 --out results/bf16/rebind
.venv/Scripts/python experiments/answers.py
# merging memories, finding 5
.venv/Scripts/python experiments/merge.py
# the animation at the top, and the chip charts (from the committed NPU scores)
.venv/Scripts/python experiments/replay.py
.venv/Scripts/python experiments/chip_chart.py
```

Add `--quick` to any sweep for a few-second smoke test.

</details>

To run it on a board, see the [bring-up notes](docs/board-bringup.md) and the NPU steps for [bf16](results/npu/notes.md#reproduce) and [INT8](results/npu/int8/notes.md#reproduce).

<details>
<summary>What's in each folder</summary>

```
fastweight/quant.py        fake quantization (nearest / stochastic, saturating)
fastweight/memory.py       update rules + quantized state carrier, write-size tracking
fastweight/recall.py       recall task, calibration
fastweight/rebind.py       rebinding task
experiments/sweep.py       recall grid: CSVs + forgetting-curve plots
experiments/collapse.py    quantized/fp32 against write size
experiments/rebind_sweep.py  rebinding grid
experiments/merge.py       finding 5: adding separately trained memories
experiments/answers.py     the chart in finding 2
experiments/replay.py      the animation at the top of this README
experiments/chip_chart.py  the charts in finding 1
fastweight/npu.py          the memory step with the NPU's exact bf16 and INT8 rounding
board/                     the step as MLIR, its compile script, and the on-board runner
experiments/npu.py         NPU against simulator: streams, predictions, scoring
experiments/npu_int8.py    the same for INT8 state
tests/                     dead zone, stochastic unbiasedness, exact recall, delta overwrite, rebind scoring, chip rounding
docs/                      board bring-up notes, README images
results/                   CSVs, plots, and notes for every run above
```

</details>

## License

MIT, see [LICENSE](LICENSE).
