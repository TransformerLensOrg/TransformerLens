"""``return_type="logits_and_cache"`` returns a cache that resumes the HF model."""

import copy
from types import SimpleNamespace

import pytest
import torch
from transformers import (
    FalconMambaConfig,
    FalconMambaForCausalLM,
    Mamba2Config,
    Mamba2ForCausalLM,
    MambaConfig,
    MambaForCausalLM,
)

from transformer_lens.model_bridge.driver_protocol import ForwardResult
from transformer_lens.model_bridge.sources._bridge_builder import (
    build_bridge_from_module,
)

TOKENS = torch.tensor([[1, 3, 4, 5, 7, 9]])


def _mamba():
    config = MambaConfig(
        vocab_size=32,
        hidden_size=16,
        state_size=4,
        num_hidden_layers=2,
        expand=2,
        time_step_rank=2,
        conv_kernel=4,
        bos_token_id=1,
        eos_token_id=31,
    )
    return "MambaForCausalLM", MambaForCausalLM(config), config


def _mamba2():
    config = Mamba2Config(
        vocab_size=32,
        hidden_size=16,
        state_size=4,
        num_hidden_layers=2,
        expand=2,
        head_dim=8,
        num_heads=4,
        n_groups=1,
        conv_kernel=4,
        chunk_size=4,
        bos_token_id=1,
        eos_token_id=31,
    )
    return "Mamba2ForCausalLM", Mamba2ForCausalLM(config), config


def _falcon_mamba():
    config = FalconMambaConfig(
        vocab_size=32,
        hidden_size=16,
        state_size=4,
        num_hidden_layers=2,
        expand=2,
        time_step_rank=2,
        conv_kernel=4,
        bos_token_id=1,
        eos_token_id=31,
    )
    return "FalconMambaForCausalLM", FalconMambaForCausalLM(config), config


def _bridge(factory):
    torch.manual_seed(0)
    architecture, hf_model, config = factory()
    # Default init is near-uniform; larger weights make each step's logits distinct.
    with torch.no_grad():
        for param in hf_model.parameters():
            param.normal_(0, 0.5)
    hf_model.eval()
    # Bridging swaps submodules in place, so the reference must be an untouched copy.
    reference = copy.deepcopy(hf_model)
    bridge = build_bridge_from_module(hf_model, architecture, hf_config=config, device="cpu").eval()
    return bridge, reference


@pytest.mark.parametrize("cache_name", ["cache_params", "past_key_values"])
@pytest.mark.parametrize("factory", [_mamba, _mamba2, _falcon_mamba])
def test_ssm_manual_cached_loop_matches_hf(factory, cache_name):
    bridge, reference = _bridge(factory)
    with torch.no_grad():
        full = reference(TOKENS).logits
        hf_prefill = reference(TOKENS[:, :-1], use_cache=True)
        hf_step = reference(TOKENS[:, -1:], cache_params=hf_prefill.cache_params, use_cache=True)

        prefill_logits, cache = bridge(
            TOKENS[:, :-1], return_type="logits_and_cache", use_cache=True
        )
        step_logits, _ = bridge(
            TOKENS[:, -1:], return_type="logits_and_cache", use_cache=True, **{cache_name: cache}
        )

    # A stateless last-token forward differs by O(1); the cached step must not.
    assert (full[:, -1] - full[:, -2]).abs().max() > 0.1
    torch.testing.assert_close(prefill_logits, full[:, :-1], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(step_logits[:, -1], hf_step.logits[:, -1], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(step_logits[:, -1], full[:, -1], atol=1e-5, rtol=1e-5)


def test_ssm_generate_stream_kv_path_matches_greedy():
    bridge, reference = _bridge(_mamba)
    max_new_tokens = 4
    expected = TOKENS[:, :4]
    with torch.no_grad():
        for _ in range(max_new_tokens):
            next_token = reference(expected).logits[:, -1].argmax(-1, keepdim=True)
            expected = torch.cat([expected, next_token], dim=-1)

    chunks = list(
        bridge.generate_stream(
            TOKENS[:, :4],
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_past_kv_cache=True,
            stop_at_eos=False,
            verbose=False,
        )
    )
    streamed = torch.cat([c if isinstance(c, torch.Tensor) else c[0] for c in chunks], dim=-1)
    assert torch.equal(streamed, expected)


@pytest.mark.parametrize("field", ["cache", "past_key_values"])
def test_logits_and_cache_reads_output_field(field, monkeypatch):
    bridge, _ = _bridge(_mamba)
    logits = torch.zeros(1, 2, 32)
    sentinel = object()
    raw_output = SimpleNamespace(logits=logits, **{field: sentinel})
    monkeypatch.setattr(
        bridge._driver,
        "forward",
        lambda **kwargs: ForwardResult(logits=logits, raw_output=raw_output),
    )

    returned_logits, cache = bridge(TOKENS[:, :2], return_type="logits_and_cache")

    assert returned_logits is logits
    assert cache is sentinel
