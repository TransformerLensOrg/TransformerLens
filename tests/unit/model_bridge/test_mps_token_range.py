"""Out-of-range token ids raise on MPS, whose embedding lookup does not check them."""

import pytest
import torch

from transformer_lens.model_bridge import TransformerBridge

GPT2 = "hf-internal-testing/tiny-random-gpt2"

requires_mps = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="needs an MPS device"
)


@pytest.fixture(scope="module")
def mps_bridge():
    return TransformerBridge.boot_transformers(GPT2, device="mps", dtype=torch.float32).eval()


@requires_mps
@pytest.mark.parametrize("which", ["d_vocab", "negative"])
def test_out_of_range_ids_raise_on_mps(mps_bridge, which) -> None:
    d_vocab = mps_bridge.cfg.d_vocab
    bad = d_vocab if which == "d_vocab" else -1
    tokens = torch.tensor([[1, 2, bad]], device="mps")
    with pytest.raises(ValueError, match=rf"\[0, {d_vocab}\)"):
        mps_bridge(tokens)
    with pytest.raises(ValueError, match=rf"\[0, {d_vocab}\)"):
        mps_bridge.input_to_embed(tokens)


@requires_mps
def test_valid_ids_run_unchanged_on_mps(mps_bridge, monkeypatch) -> None:
    tokens = torch.tensor([[0, 5, mps_bridge.cfg.d_vocab - 1]], device="mps")
    with torch.no_grad():
        checked = mps_bridge(tokens)
        monkeypatch.setattr(mps_bridge, "_check_token_range_on_mps", lambda tokens: None)
        unchecked = mps_bridge(tokens)

    assert torch.equal(checked, unchecked)


def test_cpu_keeps_the_embedding_lookup_error(monkeypatch) -> None:
    bridge = TransformerBridge.boot_transformers(GPT2, device="cpu", dtype=torch.float32).eval()
    calls = []
    monkeypatch.setattr(bridge, "_check_token_range_on_mps", lambda tokens: calls.append(tokens))
    with pytest.raises(IndexError, match="index out of range"):
        bridge(torch.tensor([[1, 2, bridge.cfg.d_vocab]]))
    assert calls == []
