"""Integration tests for the GLM-ASR architecture adapter."""

import gc

import pytest
import torch

from transformer_lens.model_bridge.bridge import TransformerBridge

MODEL = "zai-org/GLM-ASR-Nano-2512"

# 2.26B params, 9 GB in fp32. Excluded from CI tiers via -m "not slow".
pytestmark = pytest.mark.slow

SAMPLE_TOKENS_LEN = 12


@pytest.fixture(scope="module")
def fresh_hf_run():
    """Tokens and logits of a copy the bridge never touched.

    The copy is released before ``bridge`` boots: both at once need 18 GB, more than
    the nightly runner's memory.
    """
    from transformers import AutoModelForSeq2SeqLM

    fresh = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL, dtype=torch.float32, attn_implementation="eager"
    )
    fresh.eval()
    torch.manual_seed(0)
    tokens = torch.randint(0, fresh.config.text_config.vocab_size - 10, (1, SAMPLE_TOKENS_LEN))
    with torch.no_grad():
        logits = fresh(input_ids=tokens).logits
    del fresh
    gc.collect()
    return tokens, logits


@pytest.fixture(scope="module")
def bridge(fresh_hf_run):
    return TransformerBridge.boot_transformers(MODEL, device="cpu", dtype=torch.float32)


class TestGlmAsrBridgeCreation:
    def test_adapter_selected(self, bridge):
        from transformer_lens.model_bridge.supported_architectures.glm_asr import (
            GlmAsrArchitectureAdapter,
        )

        assert isinstance(bridge.adapter, GlmAsrArchitectureAdapter)


class TestGlmAsrForwardEquivalence:
    def test_text_forward_matches_fresh_hf(self, bridge, fresh_hf_run):
        tokens, hf_out = fresh_hf_run
        with torch.no_grad():
            bridge_out = bridge(tokens)
        max_diff = (bridge_out - hf_out).abs().max().item()
        assert max_diff < 1e-5, f"Bridge vs fresh HF max diff = {max_diff}"


class TestGlmAsrHooks:
    def test_hooks_fire(self, bridge, sample_tokens):
        d_model = bridge.cfg.d_model
        seq = sample_tokens.shape[1]
        expected = {
            "blocks.0.attn.hook_out": (1, seq, d_model),
            "blocks.0.mlp.hook_out": (1, seq, d_model),
        }
        captured = {}

        def grab(tensor, hook):
            captured[hook.name] = tuple(tensor.shape)

        with torch.no_grad():
            bridge.run_with_hooks(sample_tokens, fwd_hooks=[(name, grab) for name in expected])
        for name, shape in expected.items():
            assert captured.get(name) == shape, f"{name}: {captured.get(name)}"


class TestGlmAsrGeneration:
    def test_generate(self, bridge):
        text = bridge.generate(
            "The capital of France is", max_new_tokens=5, do_sample=False, verbose=False
        )
        assert isinstance(text, str)
        assert "Paris" in text
