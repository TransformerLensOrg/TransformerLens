"""``use_attn_in`` on grouped-query models: each copy of the residual reaches its own head only.

A grouped-query model equals the model with one K/V head per query head whose K and V weights are
repeated over each group. The bridge of that ungrouped model is the reference here.
Tiny programmatic configs, no weight downloads.
"""

import copy

import pytest
import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    DynamicCache,
    StableLmConfig,
    StableLmForCausalLM,
)

import transformer_lens.patching as patching
from transformer_lens.model_bridge.sources import build_bridge_from_module

N_HEADS = 4
_SHARED = dict(vocab_size=64, pad_token_id=0, bos_token_id=1, eos_token_id=2)
_GROUPED = dict(
    hidden_size=32,
    intermediate_size=40,
    num_hidden_layers=2,
    num_attention_heads=N_HEADS,
    num_key_value_heads=2,
    max_position_embeddings=32,
    **_SHARED,
)

# (architecture, model_type, config)
CASES = {
    "llama": ("LlamaForCausalLM", "llama", dict(_GROUPED, attention_bias=True)),
    # K-norm over all K/V heads at once.
    "olmo2": ("Olmo2ForCausalLM", "olmo2", _GROUPED),
    # K-norm with one gain vector per K/V head.
    "cohere": ("CohereForCausalLM", "cohere", dict(_GROUPED, use_qk_norm=True)),
    # K scaled between its projection and hook_k.
    "falcon_h1": (
        "FalconH1ForCausalLM",
        "falcon_h1",
        dict(_GROUPED, key_multiplier=0.7, mamba_d_ssm=32, mamba_n_heads=4, mamba_d_head=8),
    ),
    # Fused QKV projections: rotary, plain with one K/V head, ALiBi with one K/V head.
    "phi3": ("Phi3ForCausalLM", "phi3", _GROUPED),
    "gpt_bigcode": (
        "GPTBigCodeForCausalLM",
        "gpt_bigcode",
        dict(n_embd=32, n_layer=2, n_head=N_HEADS, n_positions=32, **_SHARED),
    ),
    "falcon_alibi": (
        "FalconForCausalLM",
        "falcon",
        dict(
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=N_HEADS,
            alibi=True,
            multi_query=True,
            new_decoder_architecture=False,
            **_SHARED,
        ),
    ),
}
TOKENS = torch.tensor([[5, 9, 3, 17, 8, 21], [4, 4, 30, 6, 12, 7]])


def _hf_model(name):
    _, model_type, kwargs = CASES[name]
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(
        AutoConfig.for_model(model_type, **kwargs), attn_implementation="eager"
    ).eval()
    with torch.no_grad():
        # Biases and norm gains that differ between heads.
        for param_name, param in model.named_parameters():
            if param.ndim == 1 or "norm" in param_name:
                param.add_(0.2 * torch.randn_like(param))
    return model


def _bridge(name, model):
    bridge = build_bridge_from_module(model, CASES[name][0], hf_config=model.config).eval()
    bridge.set_use_attn_in(True)
    return bridge


def _ungrouped(model):
    """The same function with one K/V head per query head."""
    config = copy.deepcopy(model.config)
    n_kv_heads, config.num_key_value_heads = config.num_key_value_heads, N_HEADS
    state = model.state_dict()
    for key, value in state.items():
        if key.split(".")[-2] in ("k_proj", "v_proj", "k_norm"):
            per_head = value.reshape(n_kv_heads, -1, *value.shape[1:])
            per_head = per_head.repeat_interleave(N_HEADS // n_kv_heads, dim=0)
            state[key] = per_head.reshape(-1, *value.shape[1:])
    twin = type(model)(config).eval()
    twin.load_state_dict(state)
    return twin


@pytest.mark.parametrize("name", sorted(CASES))
def test_unedited_copies_give_hf_logits(name):
    model = _hf_model(name)
    with torch.no_grad():
        expected = model(TOKENS).logits
        torch.testing.assert_close(_bridge(name, model)(TOKENS), expected, rtol=1e-4, atol=1e-5)


# OLMo 2 is left out: its Q and K norms run over all heads together, so heads do interact.
@pytest.mark.parametrize("name", sorted(set(CASES) - {"olmo2"}))
def test_copy_reaches_only_its_own_head(name):
    bridge = _bridge(name, _hf_model(name))
    hooks = [f"blocks.0.attn.hook_{x}" for x in ("q", "k", "v", "z")]
    with torch.no_grad():
        _, base = bridge.run_with_cache(TOKENS, names_filter=hooks)
        for head in range(N_HEADS):

            def shift_head(resid, hook):
                resid[:, :, head] += torch.randn(resid.shape[-1])
                return resid

            with bridge.hooks(fwd_hooks=[("blocks.0.hook_attn_in", shift_head)]):
                _, edited = bridge.run_with_cache(TOKENS, names_filter=hooks)
            for hook in hooks:
                moved = (edited[hook] - base[hook]).abs().amax(dim=(0, 1, 3)) > 1e-6
                assert moved.tolist() == [h == head for h in range(N_HEADS)], hook


@pytest.mark.parametrize("compatibility", [False, True])
@pytest.mark.parametrize("name", ["llama", "olmo2", "cohere"])
def test_matches_the_ungrouped_model(name, compatibility):
    model = _hf_model(name)
    edits = torch.randn(2, *TOKENS.shape, N_HEADS, model.config.hidden_size)
    names = [f"blocks.{i}.attn.hook_{x}" for i in range(2) for x in ("k", "v", "rot_k", "z")]

    def run(hf_model):
        bridge = _bridge(name, hf_model)
        if compatibility:
            bridge.enable_compatibility_mode()
        copies = []

        def edit(resid, hook):
            resid = resid + edits[hook.layer()]
            resid.retain_grad()
            copies.append(resid)
            return resid

        with bridge.hooks(fwd_hooks=[(f"blocks.{i}.hook_attn_in", edit) for i in range(2)]):
            logits, cache = bridge.run_with_cache(TOKENS, names_filter=names)
        logits[:, -1, 7].sum().backward()
        return logits, [cache[n] for n in names], [c.grad for c in copies]

    expected = run(_ungrouped(model))  # first: the bridge rewires the model it wraps
    torch.testing.assert_close(run(model), expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("name", ["llama", "falcon_h1", "phi3"])
def test_k_and_v_edits_land_on_one_query_head(name):
    bridge = _bridge(name, _hf_model(name))
    z = "blocks.0.attn.hook_z"

    def zero_head(value, hook):
        assert value.shape == (*TOKENS.shape, N_HEADS, bridge.cfg.d_head)
        value[:, :, 1] = 0.0
        return value

    with torch.no_grad():
        _, base = bridge.run_with_cache(TOKENS, names_filter=z)
        for hook in ("hook_k", "hook_v"):
            # The attribute, since Falcon-H1 owns a hook_k that fires after its key multiplier.
            getattr(bridge.blocks[0].attn, hook).add_hook(zero_head)
            _, edited = bridge.run_with_cache(TOKENS, names_filter=z)
            bridge.reset_hooks()
            moved = (edited[z] - base[z]).abs().amax(dim=(0, 1, 3)) > 1e-6
            assert moved.tolist() == [False, True, False, False], hook


@pytest.mark.parametrize("name", ["llama", "phi3"])
def test_cached_decoding_matches_full_forward(name):
    bridge = _bridge(name, _hf_model(name))
    with torch.no_grad():
        full = bridge(TOKENS)
        cache = DynamicCache(config=bridge.original_model.config)
        bridge(TOKENS[:, :-1], past_key_values=cache, use_cache=True)
        step = bridge(TOKENS[:, -1:], past_key_values=cache, use_cache=True)
    torch.testing.assert_close(step[:, -1], full[:, -1], rtol=1e-4, atol=1e-5)


def test_value_patching_sweeps_query_heads():
    bridge = _bridge("llama", _hf_model("llama"))
    clean, corrupted = TOKENS[:1], TOKENS[1:]
    _, clean_cache = bridge.run_with_cache(clean)
    sweep = patching.get_act_patch_attn_head_v_all_pos(
        bridge, corrupted, clean_cache, lambda logits: logits[0, -1, 7]
    )
    assert sweep.shape == (2, N_HEADS)
    for head in range(N_HEADS):

        def patch(value, hook):
            value[:, :, head] = clean_cache["blocks.1.attn.hook_v"][:, :, head]
            return value

        logits = bridge.run_with_hooks(corrupted, fwd_hooks=[("blocks.1.attn.hook_v", patch)])
        torch.testing.assert_close(sweep[1, head], logits[0, -1, 7])


@pytest.mark.parametrize("cached_with_flag", [True, False])
def test_patching_refuses_a_cache_made_with_the_other_setting(cached_with_flag):
    bridge = _bridge("llama", _hf_model("llama"))
    bridge.set_use_attn_in(cached_with_flag)
    _, clean_cache = bridge.run_with_cache(TOKENS[:1])
    bridge.set_use_attn_in(not cached_with_flag)
    for sweep in (
        patching.get_act_patch_attn_head_k_by_pos,
        patching.get_act_patch_attn_head_v_all_pos,
    ):
        with pytest.raises(ValueError, match="same `use_attn_in` setting"):
            sweep(bridge, TOKENS[1:], clean_cache, lambda logits: logits[0, -1, 7])


def test_refuses_one_k_norm_module_per_kv_head():
    config = StableLmConfig(**_GROUPED, qk_layernorm=True)
    config.architectures = ["StableLmForCausalLM"]
    bridge = build_bridge_from_module(
        StableLmForCausalLM(config).eval(), "StableLmForCausalLM", hf_config=config
    )
    bridge.set_use_attn_in(True)
    with pytest.raises(NotImplementedError, match="use_split_qkv_input"):
        bridge(TOKENS)
