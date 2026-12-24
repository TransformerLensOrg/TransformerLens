import pytest
import torch

from transformer_lens.FactoredMatrix import FactoredMatrix
from transformer_lens.utilities.matrix import get_matrix_corner


@pytest.mark.parametrize("n", [2, 3, 5])
def test_get_matrix_corner_2d_respects_n(n: int):
    torch.manual_seed(0)
    fm = FactoredMatrix(torch.randn(8, 4), torch.randn(4, 7))

    result = get_matrix_corner(fm, n=n)
    expected = fm.AB[:n, :n]

    assert result.shape == expected.shape
    assert torch.allclose(result, expected, atol=1e-5)


def test_get_matrix_corner_batched_respects_n():
    torch.manual_seed(0)
    fm = FactoredMatrix(torch.randn(5, 8, 4), torch.randn(5, 4, 7))

    result = get_matrix_corner(fm, n=4)
    expected = fm.AB[:4, :4, :4]

    assert result.shape == expected.shape
    assert torch.allclose(result, expected, atol=1e-5)
