"""Padded [batch, k] position slots: non-finite position 0 and the size of position errors."""

import re

import pytest
import torch

from transformer_lens.hook_points import HookPoint
from transformer_lens.HookedRootModule import HookedRootModule
from transformer_lens.tools.analysis.interchange import (
    PAD_POSITION,
    SubspaceInterchange,
    collect_activations,
    random_basis,
    run_with_intervention,
)

D_MODEL = 4
P = PAD_POSITION


class _Echo(HookedRootModule):
    """Returns the hook's activation flattened, so a run shows the activation after the
    intervention."""

    def __init__(self):
        super().__init__()
        self.hook_mid = HookPoint()
        self.setup()
        self.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.hook_mid(x).flatten(1)


def _seq(seed: int, n: int = 3, pos: int = 3) -> torch.Tensor:
    return torch.randn(n, pos, D_MODEL, generator=torch.Generator().manual_seed(seed))


# Row 0 pads a slot and does not read position 0; row 2 reads only position 0
SPANS = torch.tensor([[1, 2, P], [0, 1, 2], [0, P, P]])


@pytest.mark.parametrize("bad", [float("inf"), float("nan")])
def test_padded_slots_ignore_a_non_finite_position_0(bad):
    model = _Echo()
    x = _seq(0)
    x[0, 0] = bad
    means = collect_activations(model, "hook_mid", x, model, positions=SPANS, pool="mean")
    torch.testing.assert_close(means[0], x[0, 1:].mean(0))
    # A real slot at the non-finite position still carries it into the mean
    x[2, 0] = bad
    means = collect_activations(model, "hook_mid", x, model, positions=SPANS, pool="mean")
    assert not means[2].isfinite().any()


@pytest.mark.parametrize("bad", [float("inf"), float("nan")])
def test_pooled_intervention_ignores_a_non_finite_padded_position_0(bad):
    model = _Echo()
    base, source = _seq(0), _seq(1)
    base[0, 0] = bad
    basis = random_basis(D_MODEL, 2, seed=0)
    source_means = collect_activations(
        model, "hook_mid", source, model, positions=SPANS, pool="mean"
    )
    after = run_with_intervention(
        model,
        "hook_mid",
        SubspaceInterchange(basis),
        base,
        source_means,
        model,
        positions=SPANS,
        pool="mean",
    ).view_as(base)
    assert after[0, 1:].isfinite().all()
    torch.testing.assert_close(after[0, 1:].mean(0) @ basis, source_means[0] @ basis)
    torch.testing.assert_close(
        after[0, 1:] - after[0, 1:].mean(0), base[0, 1:] - base[0, 1:].mean(0)
    )


@pytest.mark.parametrize(
    "bad_row, message",
    [
        ([0, 3], "must be below the sequence length 3; "),
        ([0, -2], "Pad shorter rows with PAD_POSITION; "),
        ([1, 1], "repeats a position: "),
    ],
)
def test_position_errors_name_the_shape_and_first_bad_row(bad_row, message):
    model = _Echo()
    rows = torch.tensor([[0, 1]] * 256)
    rows[37] = torch.tensor(bad_row)
    rows[200] = torch.tensor(bad_row)
    expected = f"{message}positions of shape (256, 2), row 37: {bad_row}"
    with pytest.raises(ValueError, match=re.escape(expected) + "$") as error:
        collect_activations(model, "hook_mid", _seq(0, n=256), model, positions=rows)
    assert len(str(error.value)) < 200
