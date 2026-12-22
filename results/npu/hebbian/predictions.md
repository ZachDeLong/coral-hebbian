# Hebbian rule on the NPU: predictions (written 2026-12-21, before the Hebbian step ran on the chip)

Same setup as the delta-rule run ([`../notes.md`](../notes.md)): β = 1, d = 128, bf16 state fed back on the device, seeds 0–2, 32 streams each, rebinding (T = 1024) and recall (T = 512), λ = 0.99 and 0.999, direct form `λS + v kᵀ` and residual form `S + (v kᵀ − (1−λ)S)`.

The chip model in `fastweight/npu.py` was fitted on the delta rule only. Here it's used unchanged on graphs it has never been compared with. Its forecast, including a hash of every final state, is in `predicted.csv` and was saved before the runs.

1. **The chip model is exact for the Hebbian rule too.** Every final S and every per-step readout matches bit for bit. Any mismatch counts as a miss.
2. **The residual form matches the simulator.** Against the bf16 simulator at the same λ: latest and stale within 1 point on rebinding, recall within 1.5 items (3-seed means).
3. **The direct form gives more stale answers at λ = 0.999.** λ rounds to 1, so old values never fade. It should land within the same margins of the simulator at λ = 1. The delta rule hid this problem, because it erases old values by subtraction. The Hebbian rule only has decay.
4. **The direct form forgets too fast at λ = 0.99.** It should land within the same margins of the fp32 simulator at λ = 0.9877, the effective decay measured in the delta-rule run.
