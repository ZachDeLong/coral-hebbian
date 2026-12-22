import torch

from fastweight import update
from fastweight.npu import FORMS, INT8_FORMS, constant, round_bf16, step, step_int8, to_int8


def test_round_bf16_matches_torch_except_on_odd_position_ties():
    x = torch.randn(64, 64, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    expected = x.float().to(torch.bfloat16).double()
    assert torch.equal(round_bf16(x), expected)
    assert torch.equal(round_bf16(x, multiply=True), expected)  # random values are never exact ties


def test_ties_go_to_even_in_even_positions_and_up_in_odd_ones():
    tie = 1 + 2**-8  # halfway between the bf16 neighbours 1 (even) and 1 + 2^-7
    up = 1 + 2**-7
    x = torch.tensor([[tie, tie, -tie, -tie]], dtype=torch.float64)
    assert round_bf16(x).tolist() == [[1.0, 1.0, -1.0, -1.0]]
    # Position 3 is odd, but "up" means toward +infinity, so -tie also goes to -1.
    assert round_bf16(x, multiply=True).tolist() == [[1.0, up, -1.0, -1.0]]


def test_round_bf16_keeps_zero():
    assert torch.equal(round_bf16(torch.zeros(2, 2, dtype=torch.float64), multiply=True), torch.zeros(2, 2).double())


def test_decay_constants_after_bf16_conversion():
    assert constant("direct", 0.99) == 253 / 256
    assert constant("direct", 0.999) == 1.0  # the direct form can't decay at all here
    for lam in (0.99, 0.999):
        assert abs(constant("residual", lam) / (1 - lam) - 1) < 0.004


def test_both_forms_are_close_to_the_float_update():
    g = torch.Generator().manual_seed(1)
    S = round_bf16(0.1 * torch.randn(2, 32, 32, generator=g, dtype=torch.float64))
    k = round_bf16(torch.nn.functional.normalize(torch.randn(2, 32, generator=g, dtype=torch.float64), dim=-1))
    v = round_bf16(torch.nn.functional.normalize(torch.randn(2, 32, generator=g, dtype=torch.float64), dim=-1))
    for rule in ("delta", "hebbian"):
        for form in FORMS:
            _, new = step(S, k, v, form, 0.99, rule)
            lam = constant("direct", 0.99) if form == "direct" else 1 - constant("residual", 0.99)
            assert (new - update(S, k, v, rule, lam, 1.0)).abs().max() < 4e-3
            assert torch.equal(new, round_bf16(new))  # the result is storable as bf16


def test_int8_cast_rounds_halves_up_and_saturates():
    x = torch.tensor([0.5, 1.5, -0.5, -1.5, 127.5, 300.0, -300.0], dtype=torch.float64)
    assert to_int8(x).tolist() == [1, 2, 0, -1, 127, 127, -128]


def test_int8_step_tracks_the_simulator_and_split_has_no_upward_drift():
    g = torch.Generator().manual_seed(3)
    k, v = (round_bf16(torch.randn(4, 32, generator=g, dtype=torch.float64) / 32**0.5) for _ in range(2))
    small = torch.randint(-20, 21, (4, 32, 32), generator=g).double()
    large = torch.randint(65, 120, (4, 32, 32), generator=g).double()  # here bf16 sums often land on halves
    scale, drift = 2.0**-8, {}
    # The delta rule reads S first, so it only gets the state with a realistic readout size.
    for rule, S in (("delta", small), ("hebbian", small), ("hebbian", large)):
        for form in INT8_FORMS:
            _, new = step_int8(S, k, v, form, 0.99, scale, rule)
            lam = constant("direct", 0.99) if form == "direct" else 1 - constant("residual", 0.99)
            exact = update(S * scale, k, v, rule, lam, 1.0) / scale
            error = new - exact.clamp(-128, 127)  # int8 saturates
            assert torch.equal(new, new.round()) and error.abs().max() < 1.1
            drift[S is large, form] = error.mean().item()
    assert drift[True, "residual"] > 0.1
    assert abs(drift[True, "split"]) < 0.05
