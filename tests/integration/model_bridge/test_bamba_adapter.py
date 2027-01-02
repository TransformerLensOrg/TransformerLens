"""Integration tests for the Bamba hybrid architecture adapter."""

import copy

import pytest
import torch
from transformers import AutoModelForCausalLM, BambaConfig

from transformer_lens.model_bridge.bridge import TransformerBridge
from transformer_lens.model_bridge.sources import build_bridge_from_module

MODEL = "hmellor/tiny-random-BambaForCausalLM"


@pytest.fixture(scope="module")
def bridge():
    return TransformerBridge.boot_transformers(MODEL, device="cpu", dtype=torch.float32)


class TestBambaBridgeCreation:
    def test_adapter_and_layer_types(self, bridge):
        from transformer_lens.model_bridge.supported_architectures.bamba import (
            BambaArchitectureAdapter,
        )

        assert isinstance(bridge.adapter, BambaArchitectureAdapter)
        # The tiny checkpoint covers both mixer types.
        assert set(bridge.cfg.layers_block_type) == {"linear_attention", "full_attention"}

    def test_layer_type_module_presence(self, bridge):
        types = bridge.cfg.layers_block_type
        for i, layer_type in enumerate(types):
            block = bridge.blocks[i]
            if layer_type == "linear_attention":
                assert "mixer" in block._modules
                assert "attn" not in block._modules
            else:
                assert "attn" in block._modules
                assert "mixer" not in block._modules


class TestBambaForwardEquivalence:
    def test_forward_matches_hf(self, bridge, sample_tokens):
        hf_model = bridge.original_model
        with torch.no_grad():
            bridge_out = bridge(sample_tokens)
            hf_out = hf_model(input_ids=sample_tokens).logits
        max_diff = (bridge_out - hf_out).abs().max().item()
        assert max_diff < 1e-5, f"Bridge vs HF max diff = {max_diff}"


class TestBambaHooks:
    def test_hooks_fire_on_both_layer_types(self, bridge, sample_tokens):
        types = bridge.cfg.layers_block_type
        mamba_i = types.index("linear_attention")
        attn_i = types.index("full_attention")
        d_model = bridge.cfg.d_model
        captured = {}

        def grab(tensor, hook):
            captured[hook.name] = tuple(tensor.shape)

        hooks = [
            f"blocks.{mamba_i}.mixer.hook_out",
            f"blocks.{mamba_i}.mlp.hook_out",
            f"blocks.{attn_i}.attn.hook_out",
            f"blocks.{attn_i}.mlp.hook_out",
        ]
        with torch.no_grad():
            bridge.run_with_hooks(
                sample_tokens, use_cache=False, fwd_hooks=[(name, grab) for name in hooks]
            )
        seq = sample_tokens.shape[1]
        for name in hooks:
            assert captured.get(name) == (1, seq, d_model), f"{name}: {captured.get(name)}"


def _perturbed_tiny_bamba():
    """Return a random tiny Bamba bridge and an independent HF copy of the same weights."""
    hf_config = BambaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        attn_layer_indices=[1],
        mamba_n_heads=8,
        mamba_d_state=16,
        mamba_chunk_size=16,
    )
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(hf_config, attn_implementation="eager").eval()
    with torch.no_grad():
        # Large enough weights that greedy decoding does not repeat one token.
        for param in model.parameters():
            param.add_(0.2 * torch.randn_like(param))
    reference = copy.deepcopy(model)
    bridge = build_bridge_from_module(model, "BambaForCausalLM", hf_config=hf_config).eval()
    return bridge, reference


class TestBambaStatefulGeneration:
    def test_generation_runs_with_past_key_values_cache(self, bridge):
        """Bamba's top-level forward takes past_key_values, not cache_params;
        the stateful loop must pick the right kwarg or the layer receives a
        duplicate cache_params and crashes."""
        out = bridge.generate("Hello world", max_new_tokens=4, do_sample=False, verbose=False)
        assert isinstance(out, str)
        assert out.startswith("Hello world")
        assert len(out) > len("Hello world")

    def test_cached_generation_matches_hf(self):
        """Decode steps pass position_ids: without them Bamba starts every new token at 0."""
        bridge, reference = _perturbed_tiny_bamba()
        prompt = torch.tensor([[5, 17, 42, 9, 77, 31]])
        with torch.no_grad():
            expected = reference.generate(
                prompt, max_new_tokens=8, do_sample=False, eos_token_id=[]
            )
            tokens = bridge.generate(
                prompt,
                max_new_tokens=8,
                do_sample=False,
                stop_at_eos=False,
                verbose=False,
                return_type="tokens",
            )
        assert tokens.tolist() == expected.tolist()

    def test_left_padded_cached_generation_matches_hf(self):
        """A left-padded row's decode positions come from its mask, not its column index."""
        bridge, reference = _perturbed_tiny_bamba()
        prompt = torch.tensor([[5, 17, 42, 9, 77, 31], [0, 0, 0, 12, 88, 64]])
        mask = torch.tensor([[1, 1, 1, 1, 1, 1], [0, 0, 0, 1, 1, 1]])
        with torch.no_grad():
            expected = reference.generate(
                prompt,
                attention_mask=mask,
                max_new_tokens=8,
                do_sample=False,
                eos_token_id=[],
                pad_token_id=0,
                output_logits=True,
                return_dict_in_generate=True,
            )
            result = bridge.generate(
                prompt,
                attention_mask=mask,
                max_new_tokens=8,
                do_sample=False,
                stop_at_eos=False,
                verbose=False,
                output_logits=True,
            )
        assert result.sequences.tolist() == expected.sequences.tolist()
        # A wrong position can shift the logits without flipping a greedy token.
        for actual, reference_logits in zip(result.logits, expected.logits, strict=True):
            torch.testing.assert_close(actual, reference_logits, rtol=1e-4, atol=1e-4)


class TestBambaHFDelegation:
    def test_components_are_shared_wrappers(self, bridge):
        types = bridge.cfg.layers_block_type
        mamba_i = types.index("linear_attention")
        attn_i = types.index("full_attention")
        hf_model = bridge.original_model
        assert bridge.blocks[mamba_i].mixer is hf_model.model.layers[mamba_i].mamba
        assert bridge.blocks[attn_i].attn.q is hf_model.model.layers[attn_i].self_attn.q_proj
        assert (
            bridge.blocks[mamba_i].mlp.submodules["gate"]
            is hf_model.model.layers[mamba_i].feed_forward.gate_proj
        )
