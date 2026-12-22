# Merging memories: results (2026-12-21)

**You can add separately trained memories together, and the result remembers more than one brain that learned everything itself.** This holds for both rules and survives 8-bit and 4-bit storage. Simulated only, not run on the chip.

Each brain learns its own 32 random key→value pairs. We add M brains, round the sum once onto a new scale, and query every pair. The merged memory is the same size as one brain. d = 128, β = 1, 3 seeds × 32 streams.

![Share of facts recalled as the total grows, for merged brains and for one brain](merge.png)

## Pairs recalled, 16 brains (512 pairs)

| | merged | one brain |
|---|---|---|
| Hebbian, λ = 0.99, fp32 | 92.1% | 31.3% |
| Hebbian, λ = 0.99, INT8 | 92.2% | 32.3% |
| Hebbian, λ = 0.999, INT8 | 93.5% | 90.0% |
| Hebbian, λ = 1, INT8 | 93.5% | 92.7% |
| Hebbian, λ = 0.999, INT4 | 66.5% | 4.6% |
| Delta, λ = 0.99, INT8 | 85.9% | 19.4% |
| Delta, λ = 0.999, INT8 | 89.4% | 30.0% |
| Delta, λ = 0.999, INT4 | 68.0% | 26.1% |

At 256 pairs and INT8, every merged setup still recalls more than 98%. At 1,024 pairs, 32 brains, that falls to 57–64%. The ceiling is crowding, not merging: a Hebbian memory with no decay and full precision gets 64.4% there with or without merging.

## Why merging wins

- **Nothing gets old.** With decay, one brain fades its early pairs while it learns later ones. In a merge, no pair has faded for more than 32 writes.
- **The delta rule erases as it learns.** Each write removes whatever S held along the new key. For random keys that costs an old pair about 1/128 of its strength per write, even at λ = 1. Separate brains don't erase each other.
- **At 4 bits, small brains round better.** A brain with few pairs has small entries and a fine scale, so each write survives rounding (the [write-size rule](../writesize/notes.md)).

## When the brains disagree

If two brains learned different values for the same 64 keys, the merged brain gives each one's answer about half the time (within 2 points of 50% in every setup). It almost never makes something up: under 2% of answers match neither. It has no way to know which brain is right.

## Prediction check

The [predictions](predictions.md) were saved before the run, but not committed first.

| # | prediction | outcome |
|---|---|---|
| 1 | INT8 merging is within 1 point of fp32 | ✅ held: within 0.25 points |
| 2 | at λ = 0.99 and 512 pairs, the merged Hebbian brain recalls at least twice as many | ✅ held: 2.9 times |
| 3 | the delta rule merges worse than it learns, by 5 points or more at λ = 1 and 128 pairs | ❌ wrong, and backwards: 99.98% merged against 96.9%, and 89.6% against 31.6% at 512 pairs |
| 4 | at INT4 and λ = 1, merged Hebbian brains win from 256 pairs up | ✅ held: 93.7% against 15.7% at 256, and already ahead at 128 |
| 5 | conflicting Hebbian brains split evenly, under 10% neither | ✅ held |

Prediction 3 was wrong because it only considered what the delta rule gains from correcting itself, not what those corrections erase.

## Limits

- **It isn't free.** While learning, M brains take M times the memory. Only the merged result is small.
- Random keys, with no overlap between brains except in the disagreement test. Real objects look alike, so expect more crowding.
- One memory size, 32 pairs per brain, equal numbers of pairs, all brains added at once and rounded once. Merging one at a time would round more often.
- We didn't test whether a merged brain can keep learning well.

For INT8 and INT4, picking a new scale helps when many brains are merged. Keeping the old scale and clipping costs about 4 points at INT8 with 32 brains, and almost nothing up to 8.

## Reproduce

`.venv/Scripts/python experiments/merge.py` writes [`merge.csv`](merge.csv), [`conflict.csv`](conflict.csv) and the chart.
