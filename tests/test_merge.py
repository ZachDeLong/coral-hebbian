import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from merge import learn, merge  # noqa: E402

from fastweight import MemoryConfig, RecallTask  # noqa: E402
from fastweight.recall import make_stream  # noqa: E402


def test_hebbian_brains_that_never_fade_add_up_exactly():
    keys, ids, codebook = make_stream(RecallTask(d=32, T=24, batch=2), 0)
    values, cfg = codebook[ids], MemoryConfig(lam=1.0)
    parts = torch.stack([learn(cfg, keys[:, i : i + 8], values[:, i : i + 8], 0) for i in (0, 8, 16)], 1)
    assert torch.allclose(merge(cfg, parts), learn(cfg, keys, values, 0), atol=1e-6)


def test_int4_merge_stays_on_fifteen_levels():
    states = torch.randint(-7, 8, (2, 3, 8, 8)).float() * 0.1
    out = merge(MemoryConfig(bits=4), states)
    for S in out:
        codes = S / (S.abs().max() / 7)
        assert torch.allclose(codes, codes.round(), atol=1e-4) and codes.abs().max() <= 7 + 1e-4
