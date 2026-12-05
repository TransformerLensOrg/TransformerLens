import pytest
import torch

from transformer_lens.utilities import print_gpu_mem


@pytest.fixture(autouse=True)
def _cuda_available(monkeypatch):
    """Take the CUDA branch on any host, including MPS-only ones."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)


def test_print_gpu_mem_reports_gib(monkeypatch, capsys):
    """The allocated byte count must be converted with 2**30 bytes per GiB."""
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *args, **kwargs: 3 * 2**30)

    print_gpu_mem("step")

    assert capsys.readouterr().out.strip() == "step ~ 3.0 GiB allocated on GPU."


def test_print_gpu_mem_reports_fractional_gib(monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *args, **kwargs: 2**29)

    print_gpu_mem()

    assert "0.5 GiB allocated on GPU." in capsys.readouterr().out


def test_print_gpu_mem_rounds_to_two_places(monkeypatch, capsys):
    monkeypatch.setattr(
        torch.cuda, "memory_allocated", lambda *args, **kwargs: int(1.234 * 2**30)
    )

    print_gpu_mem()

    assert " 1.23 GiB allocated on GPU." in capsys.readouterr().out
