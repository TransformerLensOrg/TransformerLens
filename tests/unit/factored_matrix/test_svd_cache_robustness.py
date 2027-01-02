import copy
import importlib
import pickle

import pytest
import torch

from transformer_lens import FactoredMatrix


def _assert_svd_matches_product(fm: FactoredMatrix) -> None:
    U, S, V = fm.svd()
    AB = fm.A @ fm.B
    expected_S = torch.linalg.svdvals(AB)[..., : S.shape[-1]]
    assert torch.allclose(S, expected_S, atol=1e-4)
    assert torch.allclose(U @ torch.diag_embed(S) @ V.transpose(-2, -1), AB, atol=1e-4)


def test_svd_on_instance_without_cache_attribute():
    """Instances pickled before the cache attribute existed have no ``_svd_cache`` in ``__dict__``."""
    torch.manual_seed(0)
    fm = FactoredMatrix(torch.randn(4, 3), torch.randn(3, 5))
    state = dict(fm.__dict__)
    state.pop("_svd_cache", None)
    old = FactoredMatrix.__new__(FactoredMatrix)
    old.__dict__.update(state)
    _assert_svd_matches_product(old)


class _TorchFunctionFactor:
    """Not a Tensor subclass, but torch functions accept it via ``__torch_function__``."""

    def __init__(self, t):
        self.t = t

    ndim = property(lambda s: s.t.ndim)
    shape = property(lambda s: s.t.shape)
    dtype = property(lambda s: s.t.dtype)

    def size(self, d):
        return self.t.size(d)

    def unsqueeze(self, d):
        return type(self)(self.t.unsqueeze(d))

    def squeeze(self, d):
        return type(self)(self.t.squeeze(d))

    def broadcast_to(self, s):
        return type(self)(self.t.broadcast_to(s))

    def __matmul__(self, o):
        return type(self)(self.t @ getattr(o, "t", o))

    def __rmatmul__(self, o):
        return type(self)(o @ self.t)

    def __torch_function__(self, func, types, args=(), kwargs=None):
        args = [a.t if isinstance(a, _TorchFunctionFactor) else a for a in args]
        return func(*args, **(kwargs or {}))


def test_svd_with_torch_function_duck_factor(monkeypatch):
    # The test-only runtime type checker rejects non-Tensor factors that plain runtime accepts.
    fm_module = importlib.import_module("transformer_lens.FactoredMatrix")
    for name in ("upcast_for_linalg", "_version_counter"):
        fn = getattr(fm_module, name)
        monkeypatch.setattr(fm_module, name, getattr(fn, "__wrapped__", fn))
    torch.manual_seed(0)
    a, b = torch.randn(4, 3), torch.randn(3, 5)
    fm = FactoredMatrix(_TorchFunctionFactor(a), b)
    assert torch.allclose(fm.S, torch.linalg.svdvals(a @ b)[:3], atol=1e-4)


@pytest.mark.parametrize(
    "clone",
    [copy.deepcopy, lambda fm: pickle.loads(pickle.dumps(fm))],
    ids=["deepcopy", "pickle"],
)
def test_copy_does_not_serve_stale_svd(clone):
    """A copy's factors restart their version counters, so they can land back on the cached versions."""
    torch.manual_seed(0)
    fm = FactoredMatrix(torch.randn(4, 3), torch.randn(3, 5))
    for _ in range(3):
        fm.A.add_(torch.randn(4, 3))
        fm.B.add_(torch.randn(3, 5))
    target_vA, target_vB = fm.A._version, fm.B._version
    fm.svd()

    c = clone(fm)
    assert c.A._version < target_vA and c.B._version < target_vB
    while c.A._version < target_vA:
        c.A.add_(torch.randn(4, 3))
    while c.B._version < target_vB:
        c.B.add_(torch.randn(3, 5))
    assert (c.A._version, c.B._version) == (target_vA, target_vB)
    _assert_svd_matches_product(c)


def test_svd_with_one_inference_factor():
    torch.manual_seed(0)
    with torch.inference_mode():
        a = torch.randn(4, 3)
    b = torch.randn(3, 5)
    fm = FactoredMatrix(a, b)
    _assert_svd_matches_product(fm)

    fm.B.add_(torch.randn(3, 5))
    _assert_svd_matches_product(fm)
