# Merging memories: predictions (written 2026-12-21, before the experiment was run)

Each brain is a separate memory that learns its own 32 random key→value pairs. We add M of them together, round the sum once back into the same format with a new scale, and query every pair from every brain. The comparison is one brain that learned all the pairs in a row. Simulated, d = 128, β = 1, 3 seeds × 32 streams, λ = 0.99, 0.999 and 1, M = 1 to 32 (32 to 1,024 pairs).

Known from the math, so not a prediction: at fp32 and λ = 1, merged Hebbian brains equal one brain that learned everything.

1. **INT8 merging is nearly free:** within 1 point of the fp32 merge for both rules at every λ and M.
2. **With λ = 0.99, merging beats one brain by a lot.** One brain fades its early pairs. In a merge, no pair is more than 32 writes old. At 512 pairs the merged Hebbian brain should recall at least twice as many.
3. **The delta rule merges worse than it learns.** It works by correcting errors against what it already knows, and separate brains can't correct each other. At λ = 1 and 128 pairs, the merge should be at least 5 points below one brain.
4. **At INT4 and λ = 1, merged Hebbian brains beat one brain from 256 pairs up.** This is the write-size rule: small brains keep a fine scale, so each write survives rounding.
5. **When two Hebbian brains learned different values for the same 64 keys,** the merged brain gives each one's answer about equally often (within 3 points), with under 10% matching neither.
