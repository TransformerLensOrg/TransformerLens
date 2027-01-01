import pytest
import torch
from torch.testing import assert_close

from transformer_lens import FactoredMatrix
from transformer_lens.utilities.matrix import composition_scores


@pytest.fixture
def factored_matrix():
    torch.manual_seed(0)
    return FactoredMatrix(torch.randn(2, 3, 5), torch.randn(2, 5, 4))


# Every axis torch.Tensor.unsqueeze accepts for the (2, 3, 4) product.
@pytest.mark.parametrize("dim", range(-4, 4))
def test_unsqueeze_matches_product(factored_matrix, dim):
    expected = factored_matrix.AB.unsqueeze(dim)

    result = factored_matrix.unsqueeze(dim)

    assert isinstance(result, FactoredMatrix)
    assert result.shape == expected.shape
    assert_close(result.AB, expected)


@pytest.mark.parametrize("dim", [-1, -2, 1, 2])
def test_unsqueeze_matrix_axes_without_leading_dims(dim):
    torch.manual_seed(0)
    factored_matrix = FactoredMatrix(torch.randn(3, 5), torch.randn(5, 4))
    expected = factored_matrix.AB.unsqueeze(dim)

    result = factored_matrix.unsqueeze(dim)

    assert result.shape == expected.shape
    assert_close(result.AB, expected)


@pytest.mark.parametrize("dim", [-5, 4])
def test_unsqueeze_out_of_range_raises_index_error(factored_matrix, dim):
    with pytest.raises(IndexError, match="Dimension out of range"):
        factored_matrix.unsqueeze(dim)


def test_unsqueeze_leading_dim_keeps_factors_as_views(factored_matrix):
    result = factored_matrix.unsqueeze(0)

    assert_close(result.A, factored_matrix.A.unsqueeze(0))
    assert_close(result.B, factored_matrix.B.unsqueeze(0))


def test_composition_scores_broadcast_still_pairs_every_left_and_right():
    torch.manual_seed(0)
    left = FactoredMatrix(torch.randn(2, 6, 3), torch.randn(2, 3, 6))
    right = FactoredMatrix(torch.randn(4, 6, 3), torch.randn(4, 3, 6))

    scores = composition_scores(left, right)

    assert scores.shape == (2, 4)
    expected = (left.AB[1] @ right.AB[2]).norm() / (left.AB[1].norm() * right.AB[2].norm())
    assert_close(scores[1, 2], expected, rtol=1e-4, atol=1e-5)
