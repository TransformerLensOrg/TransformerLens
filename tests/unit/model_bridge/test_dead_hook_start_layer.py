"""Hooks that fire only below start_at_layer, and embedding hooks on an inputs_embeds run.

A resumed run computes blocks below ``start_at_layer`` (and GPT-2's position embedding) from a
placeholder input, so hooks there fire on activations that never reach the output.
"""

import copy
import warnings
from typing import Any

import pytest
import torch
from transformers import (
    AutoModelForCausalLM,
    BertConfig,
    BertForMaskedLM,
    BloomConfig,
    BloomForCausalLM,
    GPT2Config,
    ModernBertDecoderConfig,
    ModernBertDecoderForCausalLM,
    NanoChatConfig,
    NanoChatForCausalLM,
    Wav2Vec2Config,
    Wav2Vec2Model,
)

from transformer_lens.config import TransformerBridgeConfig
from transformer_lens.hook_points import HookPoint
from transformer_lens.model_bridge import TransformerBridge
from transformer_lens.model_bridge.sources import build_bridge_from_module

TOKENS = torch.tensor([[1, 17, 42, 99, 7, 63, 5, 80]])
DEAD = "blocks.2.hook_off_path"
BELOW = "ran only below start_at_layer"


@pytest.fixture
def bridge() -> Any:
    """A three-layer GPT-2 with one registered hook point no forward pass reaches."""
    config = GPT2Config(vocab_size=128, n_embd=32, n_layer=3, n_head=4, n_positions=64)
    config._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        hf_model = AutoModelForCausalLM.from_config(config).eval()
    model = build_bridge_from_module(
        hf_model, "GPT2LMHeadModel", hf_config=copy.deepcopy(config), device="cpu"
    ).eval()
    model.blocks[2].hook_off_path = HookPoint()
    model.clear_hook_registry()
    model._initialize_hook_registry()
    return model


def _messages(records: Any, phrase: str) -> list[str]:
    return [str(r.message) for r in records if phrase in str(r.message)]


def _recorded(fn: Any) -> Any:
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        result = fn()
    return result, records


def _zero(fired: list[str]) -> Any:
    def hook(tensor: torch.Tensor, *, hook: Any) -> torch.Tensor:
        fired.append(hook.name)
        return torch.zeros_like(tensor)

    return hook


def _keep(tensor: torch.Tensor, *, hook: Any) -> None:
    return None


@pytest.mark.parametrize("start", [1, -2])
def test_hooks_context_names_a_hook_that_fired_only_below_the_start_layer(
    bridge: Any, start: int
) -> None:
    fired: list[str] = []
    with torch.no_grad():
        logits, cache = bridge.run_with_cache(TOKENS)

        def resume() -> torch.Tensor:
            with bridge.hooks(fwd_hooks=[("blocks.0.hook_resid_post", _zero(fired))]):
                return bridge(cache["blocks.1.hook_resid_pre"], start_at_layer=start)

        resumed, records = _recorded(resume)

    assert fired, "the hook ran on the discarded path"
    torch.testing.assert_close(resumed, logits, atol=1e-5, rtol=0)
    (message,) = _messages(records, BELOW)
    assert message.startswith("hooks:") and "blocks.0.hook_resid_post" in message
    assert not _messages(records, "never fired")


def test_run_with_hooks_inside_a_context_judges_the_context_hook_and_drops_its_own(
    bridge: Any,
) -> None:
    context_fired: list[str] = []
    own_fired: list[str] = []
    with torch.no_grad():
        logits, cache = bridge.run_with_cache(TOKENS)

        def resume() -> torch.Tensor:
            with bridge.hooks(fwd_hooks=[("blocks.0.hook_mlp_out", _zero(context_fired))]):
                return bridge.run_with_hooks(
                    cache["blocks.1.hook_resid_pre"],
                    start_at_layer=1,
                    fwd_hooks=[("blocks.0.hook_resid_post", _zero(own_fired)), (DEAD, _keep)],
                )

        resumed, records = _recorded(resume)

    torch.testing.assert_close(resumed, logits, atol=1e-5, rtol=0)
    assert context_fired and not own_fired
    (below,) = _messages(records, BELOW)
    assert below.startswith("hooks:") and "blocks.0.hook_mlp_out" in below
    assert "blocks.0.hook_resid_post" not in below
    # run_with_hooks never attaches its own hooks below the start layer.
    (dead,) = _messages(records, "never fired")
    assert "run_with_hooks" in dead and DEAD in dead and "hook_resid_post" not in dead


@pytest.mark.parametrize("resume_first", [True, False])
def test_a_hook_that_also_fired_in_a_full_run_is_not_named(bridge: Any, resume_first: bool) -> None:
    with torch.no_grad():
        _, cache = bridge.run_with_cache(TOKENS)

        def runs() -> None:
            with bridge.hooks(fwd_hooks=[("blocks.0.hook_resid_post", _keep), (DEAD, _keep)]):
                if resume_first:
                    bridge(cache["blocks.1.hook_resid_pre"], start_at_layer=1)
                bridge(TOKENS)
                if not resume_first:
                    bridge(cache["blocks.1.hook_resid_pre"], start_at_layer=1)

        _, records = _recorded(runs)

    assert not _messages(records, BELOW)
    (dead,) = _messages(records, "never fired")
    assert DEAD in dead and "hook_resid_post" not in dead


def test_hooks_at_and_above_the_start_layer_take_effect_and_are_not_named(bridge: Any) -> None:
    live = [
        "blocks.1.hook_resid_pre",
        "blocks.1.attn.hook_pattern",
        "blocks.1.hook_resid_post",
        "blocks.2.hook_mlp_out",
        "ln_final.hook_out",
    ]
    with torch.no_grad():
        logits, cache = bridge.run_with_cache(TOKENS)
        resid = cache["blocks.1.hook_resid_pre"]
        for name in live:
            with bridge.hooks(fwd_hooks=[(name, lambda tensor, hook: tensor * 0.5)]):
                edited = bridge(resid, start_at_layer=1)
            assert (edited - logits).abs().max() > 1e-2, f"{name} edit did not reach the output"

        def resume() -> None:
            with bridge.hooks(fwd_hooks=[(name, _keep) for name in live] + [(DEAD, _keep)]):
                bridge(resid, start_at_layer=1)

        _, records = _recorded(resume)

    assert not _messages(records, BELOW)
    (dead,) = _messages(records, "never fired")
    assert DEAD in dead and not any(name in dead for name in live)


def test_a_position_embedding_hook_is_named_on_gpt2_resume(bridge: Any) -> None:
    fired: list[str] = []
    with torch.no_grad():
        logits, cache = bridge.run_with_cache(TOKENS)

        def resume() -> torch.Tensor:
            with bridge.hooks(fwd_hooks=[("pos_embed.hook_out", _zero(fired))]):
                return bridge(cache["blocks.0.hook_resid_pre"], start_at_layer=0)

        resumed, records = _recorded(resume)

    assert fired
    torch.testing.assert_close(resumed, logits, atol=1e-5, rtol=0)
    (message,) = _messages(records, BELOW)
    assert "pos_embed.hook_out" in message


def _native(positional_embedding_type: str) -> Any:
    cfg = TransformerBridgeConfig(
        d_model=32,
        d_head=16,
        n_heads=4,
        n_layers=3,
        n_ctx=8,
        d_vocab=16,
        d_mlp=64,
        act_fn="silu",
        normalization_type="LN",
        attention_dir="causal",
        positional_embedding_type=positional_embedding_type,
        seed=0,
    )
    return TransformerBridge.boot_native(cfg)


@pytest.mark.parametrize("kind, expect_named", [("shortformer", False), ("standard", True)])
def test_a_shortformer_position_embedding_feeds_resumed_blocks(
    kind: str, expect_named: bool
) -> None:
    model = _native(kind)
    tokens = torch.tensor([[1, 5, 3, 5, 2, 7]])
    with torch.no_grad():
        logits, cache = model.run_with_cache(tokens)
        resid = cache["blocks.1.hook_resid_pre"]

        def resume() -> torch.Tensor:
            with model.hooks(fwd_hooks=[("pos_embed.hook_out", lambda tensor, hook: tensor * 0)]):
                return model(resid, start_at_layer=1)

        resumed, records = _recorded(resume)

    edit_reached_output = bool((resumed - logits).abs().max() > 1e-2)
    assert edit_reached_output is not expect_named
    assert bool(_messages(records, BELOW)) is expect_named


def test_inputs_embeds_does_not_report_the_token_embedding(bridge: Any) -> None:
    with torch.no_grad():
        logits, cache = bridge.run_with_cache(TOKENS)
        embeds = cache["embed.hook_out"]
        hooks = [("embed.hook_out", _keep), ("pos_embed.hook_out", _keep), (DEAD, _keep)]

        def run() -> torch.Tensor:
            with bridge.hooks(fwd_hooks=hooks):
                bridge(embeds)
            return bridge.run_with_hooks(embeds, fwd_hooks=hooks)

        from_embeds, records = _recorded(run)

    torch.testing.assert_close(from_embeds, logits, atol=1e-5, rtol=0)
    assert not _messages(records, BELOW)
    messages = _messages(records, "never fired")
    assert len(messages) == 2 and all(DEAD in m for m in messages)
    assert all("'embed.hook_out'" not in m and "pos_embed" not in m for m in messages)


def test_inputs_embeds_does_not_hide_a_dead_embedding_hook_in_a_token_run(bridge: Any) -> None:
    dead = "embed.hook_off_path"
    bridge.embed.hook_off_path = HookPoint()
    bridge.clear_hook_registry()
    bridge._initialize_hook_registry()
    with torch.no_grad():
        _, cache = bridge.run_with_cache(TOKENS)

        def runs() -> None:
            with bridge.hooks(fwd_hooks=[(dead, _keep)]):
                bridge(cache["embed.hook_out"])
                bridge(TOKENS)

        _, records = _recorded(runs)

    (message,) = _messages(records, "never fired")
    assert dead in message


_TINY: dict[str, Any] = dict(vocab_size=128, hidden_size=16, pad_token_id=0)
_TINY_DECODER: dict[str, Any] = dict(
    _TINY, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2
)


@pytest.mark.parametrize(
    "hf_class, config",
    [
        (BertForMaskedLM, BertConfig(**_TINY_DECODER)),
        (BloomForCausalLM, BloomConfig(**_TINY, n_layer=2, n_head=2)),
        (ModernBertDecoderForCausalLM, ModernBertDecoderConfig(**_TINY_DECODER)),
        (NanoChatForCausalLM, NanoChatConfig(**_TINY_DECODER, num_key_value_heads=2)),
    ],
)
def test_a_resumed_run_skips_the_embedding_norm(hf_class: Any, config: Any) -> None:
    config._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        hf_model = hf_class(config).eval()
    model = build_bridge_from_module(
        hf_model, hf_class.__name__, hf_config=config, device="cpu"
    ).eval()
    own_fired: list[str] = []
    context_fired: list[str] = []
    with torch.no_grad():
        logits, cache = model.run_with_cache(TOKENS)
        assert "embed_ln.hook_out" in cache
        resid = cache["blocks.1.hook_resid_pre"]
        _, resumed_cache = model.run_with_cache(resid, start_at_layer=1)
        resumed = model.run_with_hooks(
            resid, start_at_layer=1, fwd_hooks=[("hook_embed", _zero(own_fired))]
        )

        def resume() -> None:
            with model.hooks(fwd_hooks=[("embed_ln.hook_out", _zero(context_fired))]):
                model(resid, start_at_layer=1)

        _, records = _recorded(resume)

    assert not [name for name in resumed_cache if "embed" in name.replace("unembed", "")]
    assert "ln_final.hook_out" in resumed_cache
    torch.testing.assert_close(resumed, logits, atol=1e-5, rtol=0)
    assert not own_fired and context_fired
    (message,) = _messages(records, BELOW)
    assert "embed_ln.hook_out" in message


@pytest.mark.parametrize("stable", [True, False])
def test_a_stopped_audio_run_knows_where_embed_ln_runs(stable: bool) -> None:
    """Stable-LN wav2vec2 runs ``embed_ln`` after the blocks, so a stop comes before it."""
    config = Wav2Vec2Config(
        vocab_size=16,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        conv_dim=(8,),
        conv_kernel=(10,),
        conv_stride=(5,),
        num_feat_extract_layers=1,
        num_conv_pos_embeddings=4,
        num_conv_pos_embedding_groups=2,
        do_stable_layer_norm=stable,
        feat_extract_norm="layer" if stable else "group",
    )
    config._attn_implementation = "eager"
    model = build_bridge_from_module(
        Wav2Vec2Model(config).eval(), "Wav2Vec2Model", hf_config=config, device="cpu"
    ).eval()
    dead = "embed_ln.hook_off_path"
    model.embed_ln.hook_off_path = HookPoint()
    model.clear_hook_registry()
    model._initialize_hook_registry()

    def stopped() -> None:
        with torch.no_grad():
            model.run_with_hooks(
                torch.randn(1, 400),
                stop_at_layer=1,
                return_type=None,
                fwd_hooks=[("embed_ln.hook_out", _keep), (dead, _keep)],
            )

    _, records = _recorded(stopped)
    # Before the blocks the stop does not excuse a dead hook; after them neither hook was due.
    assert [dead in m for m in _messages(records, "never fired")] == ([] if stable else [True])
