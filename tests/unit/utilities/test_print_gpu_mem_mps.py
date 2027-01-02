"""print_gpu_mem reports MPS memory on Apple silicon instead of CUDA's zero."""

import pytest
import torch

from transformer_lens.utilities import print_gpu_mem


def _backends(monkeypatch, cuda: bool, mps: bool) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *args, **kwargs: 2**30)
    monkeypatch.setattr(torch.mps, "current_allocated_memory", lambda: 3 * 2**29)


@pytest.mark.parametrize(
    "cuda, mps, expected",
    [
        (True, False, "step ~ 1.0 GiB allocated on GPU."),
        (True, True, "step ~ 1.0 GiB allocated on GPU."),
        (False, True, "step ~ 1.5 GiB allocated on MPS."),
        (False, False, "step ~ 1.0 GiB allocated on GPU."),
    ],
)
def test_backend_selection(monkeypatch, capsys, cuda, mps, expected):
    _backends(monkeypatch, cuda, mps)

    print_gpu_mem("step")

    assert capsys.readouterr().out.strip() == expected


@pytest.mark.skipif(
    torch.cuda.is_available() or not torch.backends.mps.is_available(),
    reason="needs MPS without CUDA",
)
def test_reports_a_live_mps_allocation(capsys):
    tensor = torch.ones(64 * 2**20, device="mps")  # 256 MiB of float32

    print_gpu_mem("after")

    out = capsys.readouterr().out.strip()
    assert out.startswith("after ~ ") and out.endswith(" GiB allocated on MPS."), out
    assert float(out.split(" ~ ")[1].split()[0]) >= 0.25 - 0.01
    del tensor
