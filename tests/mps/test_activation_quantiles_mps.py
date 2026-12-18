"""Check the float64 accumulation fallback on real MPS activations."""

import pytest
import torch

from transformer_lens.utilities import ActivationQuantiles

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")


def test_activation_quantiles_accumulates_mps_rows_in_float64():
    rows = torch.tensor([[16777216.0, 2e38], [1.0, 2e38], [-16777216.0, 2e38]], dtype=torch.float32)
    stats = ActivationQuantiles(max_samples=1)
    stats.update(rows.to("mps"))

    assert stats.mean.device.type == "mps"
    torch.testing.assert_close(stats.mean.cpu(), rows.mean(dim=0, dtype=torch.float64).float())
