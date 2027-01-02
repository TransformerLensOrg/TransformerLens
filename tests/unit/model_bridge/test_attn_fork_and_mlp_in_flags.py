"""Fork flags warn when an `attn.hook_in` edit is bypassed; `hook_mlp_in` refuses blocks it cannot reach."""

import copy
import warnings
from typing import Any, Callable, List, Tuple

import pytest
import torch
from transformers import (
    AutoModelForCausalLM,
    CodeGenConfig,
    Cohere2Config,
    CohereConfig,
    FalconConfig,
    GPT2Config,
    GPTJConfig,
    GPTNeoXConfig,
    PhiConfig,
    StableLmConfig,
)

from transformer_lens.model_bridge.sources import build_bridge_from_module

TOKENS = torch.tensor([[1, 17, 42, 99, 7, 63, 5, 80]])
SPECIAL: dict[str, Any] = dict(vocab_size=128, pad_token_id=0, bos_token_id=1, eos_token_id=2)
LAYERS: dict[str, Any] = dict(
    hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4
)
FORK_SETTERS = ["set_use_split_qkv_input", "set_use_attn_in"]


def _bridge(architecture: str, config: Any) -> Any:
    config._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        hf_model = AutoModelForCausalLM.from_config(config).eval()
    return build_bridge_from_module(
        hf_model, architecture, hf_config=copy.deepcopy(config), device="cpu"
    ).eval()


@pytest.fixture
def gpt2() -> Any:
    return _bridge(
        "GPT2LMHeadModel", GPT2Config(n_embd=32, n_layer=2, n_head=4, n_positions=64, **SPECIAL)
    )


@pytest.fixture
def codegen() -> Any:
    config = CodeGenConfig(
        n_embd=64, n_layer=2, n_head=4, n_positions=128, rotary_dim=16, **SPECIAL
    )
    return _bridge("CodeGenForCausalLM", config)


def _zero(tensor: torch.Tensor, hook: Any) -> torch.Tensor:
    return torch.zeros_like(tensor)


def _bypass_warnings(run: Callable[[], Any]) -> Tuple[Any, List[str]]:
    """``run()``'s result and the hook_in-bypass warnings it raised."""
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        result = run()
    return result, [str(r.message) for r in records if "bypassed" in str(r.message)]


@pytest.mark.parametrize("setter", FORK_SETTERS)
def test_hook_in_edit_under_a_fork_flag_is_a_no_op_and_each_hooked_layer_warns(
    gpt2: Any, setter: str
) -> None:
    getattr(gpt2, setter)(True)
    with torch.no_grad():
        plain = gpt2(TOKENS)
        hooks = [(f"blocks.{i}.attn.hook_in", _zero) for i in range(2)]
        edited, messages = _bypass_warnings(lambda: gpt2.run_with_hooks(TOKENS, fwd_hooks=hooks))
    torch.testing.assert_close(edited, plain, rtol=0, atol=1e-6)
    fork_hook = "hook_q_input" if setter == "set_use_split_qkv_input" else "hook_attn_in"
    assert len(messages) == 2
    for layer, message in enumerate(messages):
        assert f"blocks.{layer}.attn.hook_in" in message
        assert f"blocks.{layer}.attn.{fork_hook}" in message


def test_only_the_hooked_layer_warns(gpt2: Any) -> None:
    gpt2.set_use_split_qkv_input(True)
    hooks = [("blocks.1.attn.hook_in", _zero)]
    _, messages = _bypass_warnings(lambda: gpt2.run_with_hooks(TOKENS, fwd_hooks=hooks))
    assert len(messages) == 1
    assert "blocks.1.attn.hook_in" in messages[0] and "blocks.0." not in messages[0]


def test_overriding_subclass_warns(codegen: Any) -> None:
    assert type(codegen.blocks[0].attn).__name__ == "CodeGenAttentionBridge"
    codegen.set_use_split_qkv_input(True)
    with torch.no_grad():
        plain = codegen(TOKENS)
        hooks = [("blocks.1.attn.hook_in", _zero)]
        edited, messages = _bypass_warnings(lambda: codegen.run_with_hooks(TOKENS, fwd_hooks=hooks))
    torch.testing.assert_close(edited, plain, rtol=0, atol=1e-6)
    assert len(messages) == 1 and "blocks.1.attn.hook_in" in messages[0]


def test_flag_off_hook_in_edit_takes_effect_without_warning(gpt2: Any) -> None:
    with torch.no_grad():
        plain = gpt2(TOKENS)
        hooks = [("blocks.0.attn.hook_in", _zero)]
        edited, messages = _bypass_warnings(lambda: gpt2.run_with_hooks(TOKENS, fwd_hooks=hooks))
    assert (edited - plain).abs().max() > 1e-2
    assert messages == []


@pytest.mark.parametrize("setter", FORK_SETTERS)
def test_fork_flag_without_a_hook_or_with_only_a_cache_read_is_silent(
    gpt2: Any, setter: str
) -> None:
    getattr(gpt2, setter)(True)
    assert _bypass_warnings(lambda: gpt2(TOKENS))[1] == []
    (_, cache), messages = _bypass_warnings(lambda: gpt2.run_with_cache(TOKENS))
    assert messages == []
    assert "blocks.0.attn.hook_in" in cache


PARALLEL_WITHOUT_LN2 = [
    (
        "GPTJForCausalLM",
        lambda: GPTJConfig(n_embd=64, n_layer=2, n_head=4, n_positions=64, rotary_dim=8, **SPECIAL),
    ),
    (
        "CodeGenForCausalLM",
        lambda: CodeGenConfig(
            n_embd=64, n_layer=2, n_head=4, n_positions=128, rotary_dim=16, **SPECIAL
        ),
    ),
    (
        "StableLmForCausalLM",
        lambda: StableLmConfig(
            use_parallel_residual=True, num_key_value_heads=4, **LAYERS, **SPECIAL
        ),
    ),
    ("CohereForCausalLM", lambda: CohereConfig(num_key_value_heads=4, **LAYERS, **SPECIAL)),
    ("Cohere2ForCausalLM", lambda: Cohere2Config(num_key_value_heads=4, **LAYERS, **SPECIAL)),
    ("PhiForCausalLM", lambda: PhiConfig(**LAYERS, **SPECIAL)),
    (
        "FalconForCausalLM",
        lambda: FalconConfig(
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            parallel_attn=True,
            new_decoder_architecture=False,
            **SPECIAL,
        ),
    ),
    (
        "FalconForCausalLM",
        lambda: FalconConfig(
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            parallel_attn=True,
            new_decoder_architecture=True,
            num_kv_heads=2,
            num_ln_in_parallel_attn=1,
            **SPECIAL,
        ),
    ),
]


@pytest.mark.parametrize(
    "architecture, make_config",
    PARALLEL_WITHOUT_LN2,
    ids=[
        "gptj",
        "codegen",
        "stablelm-parallel",
        "cohere",
        "cohere2",
        "phi",
        "falcon-parallel",
        "falcon-new-decoder-one-ln",
    ],
)
def test_hook_mlp_in_refuses_parallel_blocks_without_ln2(
    architecture: str, make_config: Callable[[], Any]
) -> None:
    bridge = _bridge(architecture, make_config())
    with pytest.raises(NotImplementedError, match=r"blocks \[0, 1\].*blocks\.N\.mlp\.hook_in"):
        bridge.set_use_hook_mlp_in(True)
    assert bridge.cfg.use_hook_mlp_in is False
    bridge.set_use_hook_mlp_in(False)


def _cache_with_mlp_in_enabled(bridge: Any) -> Any:
    bridge.set_use_hook_mlp_in(True)
    with torch.no_grad():
        _, cache = bridge.run_with_cache(TOKENS)
        plain = bridge(TOKENS)
        edited = bridge.run_with_hooks(TOKENS, fwd_hooks=[("blocks.0.hook_mlp_in", _zero)])
    assert (edited - plain).abs().max() > 1e-3, "an edit at hook_mlp_in reaches the output"
    return cache


def test_hook_mlp_in_still_fires_on_a_sequential_model(gpt2: Any) -> None:
    cache = _cache_with_mlp_in_enabled(gpt2)
    torch.testing.assert_close(cache["blocks.0.hook_mlp_in"], cache["blocks.0.hook_resid_mid"])


def test_hook_mlp_in_still_fires_on_a_parallel_block_with_ln2() -> None:
    neox = _bridge(
        "GPTNeoXForCausalLM", GPTNeoXConfig(use_parallel_residual=True, **LAYERS, **SPECIAL)
    )
    cache = _cache_with_mlp_in_enabled(neox)
    # Parallel: the MLP branch reads the block input, not a post-attention residual.
    torch.testing.assert_close(cache["blocks.0.hook_mlp_in"], cache["blocks.0.hook_resid_pre"])
