"""hook_rot_q / hook_rot_k on bridges that apply RoPE themselves after a fused QKV.

GPT-NeoX (Pythia), Phi-3 and CodeGen rebuild attention in the bridge: the rotary
hooks must fire on the Q and K that enter the attention scores. Tiny configs, no
downloads.
"""

import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM, DynamicCache

from transformer_lens.model_bridge.sources import build_bridge_from_module

_SHARED = dict(vocab_size=128, pad_token_id=0, bos_token_id=1, eos_token_id=2)

CASES = {
    # Partial rotary (rotary_pct < 1), as in the Pythia checkpoints.
    "neox": (
        "GPTNeoXForCausalLM",
        "gpt_neox",
        dict(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            rotary_pct=0.25,
            max_position_embeddings=64,
            **_SHARED,
        ),
    ),
    # Fused qkv_proj with grouped K/V heads.
    "phi3": (
        "Phi3ForCausalLM",
        "phi3",
        dict(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=64,
            **_SHARED,
        ),
    ),
    # GPT-J-style rotate_every_two on the first rotary_dim dims.
    "codegen": (
        "CodeGenForCausalLM",
        "codegen",
        dict(n_embd=64, n_layer=2, n_head=4, n_positions=64, rotary_dim=8, **_SHARED),
    ),
}


# Separate q/k/v projections (PositionEmbeddingsAttentionBridge), as a control for cache order.
LLAMA_CASE = (
    "LlamaForCausalLM",
    "llama",
    dict(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        **_SHARED,
    ),
)


def _build(architecture, model_type, kwargs):
    hf_config = AutoConfig.for_model(model_type, **kwargs)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(hf_config, attn_implementation="eager").eval()
    return build_bridge_from_module(model, architecture, hf_config=hf_config).eval()


@pytest.fixture(scope="module", params=sorted(CASES), ids=sorted(CASES))
def bridge(request):
    return _build(*CASES[request.param])


@pytest.fixture(scope="module")
def tokens():
    return torch.randint(3, 128, (2, 7), generator=torch.Generator().manual_seed(1))


def test_rotary_hooks_fire_with_documented_shapes(bridge, tokens):
    with torch.no_grad():
        _, cache = bridge.run_with_cache(tokens)
    n_heads, d_head = bridge.cfg.n_heads, bridge.cfg.d_head
    n_kv_heads = getattr(bridge.cfg, "n_key_value_heads", None) or n_heads
    for layer in range(bridge.cfg.n_layers):
        assert cache[f"blocks.{layer}.attn.hook_rot_q"].shape == (2, 7, n_heads, d_head)
        assert cache[f"blocks.{layer}.attn.hook_rot_k"].shape == (2, 7, n_kv_heads, d_head)


def test_rotary_q_and_k_match_the_attention_scores(bridge, tokens):
    with torch.no_grad():
        _, cache = bridge.run_with_cache(tokens)
    n_heads, d_head = bridge.cfg.n_heads, bridge.cfg.d_head
    visible = torch.tril(torch.ones(7, 7, dtype=torch.bool))
    for layer in range(bridge.cfg.n_layers):
        rot_q = cache[f"blocks.{layer}.attn.hook_rot_q"]
        rot_k = cache[f"blocks.{layer}.attn.hook_rot_k"]
        rot_k = rot_k.repeat_interleave(n_heads // rot_k.shape[2], dim=2)
        scores = torch.einsum("bqhd,bkhd->bhqk", rot_q, rot_k) / d_head**0.5
        hooked = cache[f"blocks.{layer}.attn.hook_attn_scores"]
        torch.testing.assert_close(scores[..., visible], hooked[..., visible])
        # RoPE moved Q away from the projection output.
        q = cache[f"blocks.{layer}.attn.hook_q"]
        assert not torch.allclose(q, rot_q)


@pytest.mark.parametrize("hook_name", ["hook_rot_q", "hook_rot_k"])
def test_edit_at_rotary_hook_reaches_the_output(bridge, tokens, hook_name):
    # Zeroing either rotated tensor makes every visible score 0: the same as zeroing those scores.
    visible = torch.tril(torch.ones(7, 7, dtype=torch.bool))

    def zero(tensor, hook):
        return torch.zeros_like(tensor)

    def zero_visible_scores(scores, hook):
        return scores.masked_fill(visible, 0.0)

    with torch.no_grad():
        clean = bridge(tokens)
        via_hook = bridge.run_with_hooks(tokens, fwd_hooks=[(f"blocks.0.attn.{hook_name}", zero)])
        via_scores = bridge.run_with_hooks(
            tokens, fwd_hooks=[("blocks.0.attn.hook_attn_scores", zero_visible_scores)]
        )
    assert (via_hook - clean).abs().max() > 1e-3
    torch.testing.assert_close(via_hook, via_scores)


@pytest.mark.parametrize("case", sorted(CASES) + ["llama"])
def test_cached_decode_step_rotary_hooks_see_only_the_new_position(case, tokens):
    # The hooks fire before the KV-cache update, so cached keys are not re-exposed.
    model = _build(*(LLAMA_CASE if case == "llama" else CASES[case]))
    names = ("blocks.0.attn.hook_rot_q", "blocks.0.attn.hook_rot_k")
    with torch.no_grad():
        _, full = model.run_with_cache(tokens, names_filter=lambda name: name in names)
        kv_cache = DynamicCache()
        model(tokens[:, :6], past_key_values=kv_cache, use_cache=True)
        _, step = model.run_with_cache(
            tokens[:, 6:],
            past_key_values=kv_cache,
            use_cache=True,
            names_filter=lambda name: name in names,
        )
    for name in names:
        assert step[name].shape[1] == 1, name
        torch.testing.assert_close(step[name], full[name][:, 6:])
