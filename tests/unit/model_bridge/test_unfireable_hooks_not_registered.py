"""A bridge offers only hook points some forward path can fire.

A registered HookPoint no path reaches silently ignores a user's hook. Each removed name is
checked absent where it cannot fire and present and firing where the same name can.
"""

import copy
import pickle
from typing import Any, Callable, Dict, List

import pytest
import torch
from transformers import (
    AutoModelForCausalLM,
    Gemma4TextConfig,
    GPT2Config,
    GPTJConfig,
    GPTNeoXConfig,
    LlamaConfig,
    MambaConfig,
)

from transformer_lens.model_bridge.sources import build_bridge_from_module

TOKENS = torch.tensor([[1, 17, 42, 9, 7, 33, 5, 20]])


def _bridge(architecture: str, config: Any) -> Any:
    config._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        hf_model = AutoModelForCausalLM.from_config(config).eval()
    return build_bridge_from_module(
        hf_model, architecture, hf_config=copy.deepcopy(config), device="cpu"
    ).eval()


@pytest.fixture(scope="module")
def llama() -> Any:
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
    )
    return _bridge("LlamaForCausalLM", config)


@pytest.fixture(scope="module")
def gpt2() -> Any:
    return _bridge(
        "GPT2LMHeadModel", GPT2Config(vocab_size=64, n_positions=32, n_embd=32, n_layer=2, n_head=4)
    )


@pytest.fixture(scope="module")
def gptj() -> Any:
    config = GPTJConfig(vocab_size=64, n_positions=32, n_embd=32, n_layer=2, n_head=4, rotary_dim=4)
    return _bridge("GPTJForCausalLM", config)


@pytest.fixture(scope="module")
def gpt_neox() -> Any:
    config = GPTNeoXConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=32,
    )
    return _bridge("GPTNeoXForCausalLM", config)


@pytest.fixture(scope="module")
def gemma4() -> Any:
    """Gemma 4 runs HF's attention natively, RoPE included."""
    config = Gemma4TextConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=64,
        sliding_window=4,
        vocab_size_per_layer_input=64,
        hidden_size_per_layer_input=16,
    )
    return _bridge("Gemma4ForCausalLM", config)


@pytest.fixture(scope="module")
def mamba() -> Any:
    config = MambaConfig(vocab_size=64, hidden_size=32, num_hidden_layers=2, state_size=4, expand=2)
    return _bridge("MambaForCausalLM", config)


def _record(fired: List[str]) -> Callable[..., None]:
    def hook(tensor: torch.Tensor, *, hook: Any) -> None:
        fired.append(hook.name)

    return hook


def _assert_unknown(bridge: Any, name: str) -> None:
    assert name not in bridge.hook_dict
    with pytest.raises(KeyError, match="does not exist on this model"):
        bridge.run_with_hooks(TOKENS, fwd_hooks=[(name, _record([]))])


def _assert_fires(bridge: Any, name: str) -> None:
    assert name in bridge.hook_dict
    fired: List[str] = []
    bridge.run_with_hooks(TOKENS, fwd_hooks=[(name, _record(fired))])
    assert fired


def test_rotary_embedding_has_no_hook_out_and_its_tables_fire(llama: Any) -> None:
    _assert_unknown(llama, "rotary_emb.hook_out")
    _assert_fires(llama, "rotary_emb.hook_cos")
    _assert_fires(llama, "rotary_emb.hook_sin")


def test_hook_pos_embed_is_absent_on_rotary_and_fires_on_learned_positions(
    llama: Any, gpt2: Any
) -> None:
    _assert_unknown(llama, "hook_pos_embed")
    _, cache = gpt2.run_with_cache(TOKENS)
    expected = gpt2.pos_embed.original_component.weight[: TOKENS.shape[1]]
    torch.testing.assert_close(cache["hook_pos_embed"][0], expected)


def test_hidden_states_hook_only_on_fused_qkv_attention(llama: Any, gpt2: Any) -> None:
    _assert_unknown(llama, "blocks.0.attn.hook_hidden_states")
    _, cache = gpt2.run_with_cache(TOKENS)
    torch.testing.assert_close(
        cache["blocks.0.attn.hook_hidden_states"], cache["blocks.0.attn.hook_out"]
    )


def test_fused_qkv_projection_keeps_its_weight_but_offers_no_hooks(gpt2: Any) -> None:
    _assert_unknown(gpt2, "blocks.0.attn.qkv.hook_in")
    _assert_unknown(gpt2, "blocks.0.attn.qkv.hook_out")
    qkv = gpt2.blocks[0].attn.qkv
    # GPT-2's Conv1D c_attn stores [d_model, 3 * d_model]; W_Q is its first third.
    w_q = qkv.original_component.weight[:, : gpt2.cfg.d_model]
    torch.testing.assert_close(
        gpt2.blocks[0].attn.W_Q, w_q.reshape(gpt2.cfg.d_model, gpt2.cfg.n_heads, -1).transpose(0, 1)
    )
    _assert_fires(gpt2, "blocks.0.attn.hook_q")


def test_component_hook_methods_handle_a_dropped_hook_point(llama: Any, gpt2: Any) -> None:
    for component in (llama.rotary_emb, gpt2.blocks[0].attn.qkv):
        component.remove_hooks()
        with pytest.raises(ValueError, match="has no hook_out"):
            component.add_hook(lambda tensor, hook: tensor)


def test_hookless_qkv_survives_state_dict_deepcopy_and_pickle(gpt2: Any) -> None:
    with torch.no_grad():
        expected = gpt2(TOKENS)
    clone = copy.deepcopy(gpt2)
    clone.load_state_dict(gpt2.state_dict(), strict=True)
    with torch.no_grad():
        torch.testing.assert_close(clone(TOKENS), expected)
    assert "blocks.0.attn.qkv.hook_in" not in clone.hook_dict
    # The whole bridge holds unpicklable local hooks; the hook-stripped component must not.
    qkv = gpt2.blocks[0].attn.qkv
    restored = pickle.loads(pickle.dumps(qkv))
    assert not hasattr(restored, "hook_in") and not restored._hook_registry
    torch.testing.assert_close(restored.original_component.weight, qkv.original_component.weight)


@pytest.mark.parametrize("fixture", ["gptj", "gemma4"])
def test_rotary_hooks_absent_where_hf_applies_rope(fixture: str, request: Any) -> None:
    bridge = request.getfixturevalue(fixture)
    assert bridge.cfg.positional_embedding_type == "rotary"
    _assert_unknown(bridge, "blocks.0.attn.hook_rot_q")
    _assert_unknown(bridge, "blocks.0.attn.hook_rot_k")


@pytest.mark.parametrize("fixture", ["llama", "gpt_neox"])
def test_rotary_hooks_fire_where_the_bridge_applies_rope(fixture: str, request: Any) -> None:
    bridge = request.getfixturevalue(fixture)
    _assert_fires(bridge, "blocks.0.attn.hook_rot_q")
    _assert_fires(bridge, "blocks.0.attn.hook_rot_k")


# Opt-in hooks no default path reaches; each needs a setting the sweep does not make.
OPT_IN_HOOKS = {
    # Fire only on Mamba's eager scan, which runs with eager_scan=True and use_cache=False.
    "hook_ssm_state",
    "hook_ssm_write",
}

# Hooks a family registers but cannot fire on any path; each entry is a known gap,
# not an opt-in, and is listed here so a new dead hook still fails the sweep.
KNOWN_UNFIREABLE = {
    # set_use_attn_result / set_use_split_qkv_input / set_use_attn_in refuse a bridge
    # that runs HF's attention natively, so the fork hooks they gate never fire.
    "gemma4": {"hook_attn_in", "hook_q_input", "hook_k_input", "hook_v_input", "hook_result"},
}

FLAGS = ("use_attn_result", "use_split_qkv_input", "use_attn_in", "use_hook_mlp_in")


def _fired_names(bridge: Any) -> set:
    points: Dict[int, Any] = {}
    names: Dict[int, List[str]] = {}
    for name, point in bridge.hook_dict.items():
        points[id(point)] = point
        names.setdefault(id(point), []).append(name)
    fired: set = set()
    try:
        for key, point in points.items():
            point.add_hook(lambda tensor, hook, key=key: fired.add(key))
        with torch.no_grad():
            bridge(TOKENS)
            for flag in FLAGS:
                setter = getattr(bridge, f"set_{flag}")
                try:
                    setter(True)
                except NotImplementedError:
                    continue
                try:
                    bridge(TOKENS)
                finally:
                    setter(False)
    finally:
        for point in points.values():
            point.remove_hooks()
    return {name for key in fired for name in names[key]}


@pytest.mark.parametrize("fixture", ["llama", "gpt2", "mamba", "gemma4"])
# The sweep's counting hook on attn.hook_in is bypassed under the fork flags by design.
@pytest.mark.filterwarnings("ignore:A hook on .*attn.hook_in has no effect:UserWarning")
def test_every_registered_hook_fires_on_some_path(fixture: str, request: Any) -> None:
    bridge = request.getfixturevalue(fixture)
    fired = _fired_names(bridge)
    exempt = OPT_IN_HOOKS | KNOWN_UNFIREABLE.get(fixture, set())
    never = sorted(
        name
        for name in bridge.hook_dict
        if name not in fired and name.rsplit(".", 1)[-1] not in exempt
    )
    assert not never, f"registered but no path fires them: {never}"
