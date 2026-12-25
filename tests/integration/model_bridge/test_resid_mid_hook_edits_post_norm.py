"""``hook_resid_mid`` edits reach the residual stream when the MLP has no pre-norm.

OLMo 2 / 3, EXAONE 4, FlexOlmo and OLMo Hybrid's attention layers norm the MLP's output, not
its input, so ``hook_resid_mid`` aliases ``mlp.hook_in`` there. GPT-1 norms each sum. The skip
path around the MLP must carry the edit on all of them, as it does on pre-norm models
(``test_resid_mid_hook_edits.py``).
"""

from typing import Any

import pytest
import torch
from transformers import (
    AutoModelForCausalLM,
    Exaone4Config,
    FlexOlmoConfig,
    Olmo2Config,
    Olmo3Config,
    OpenAIGPTConfig,
)
from transformers.models.olmo_hybrid import OlmoHybridConfig

from transformer_lens.model_bridge import TransformerBridge
from transformer_lens.model_bridge.sources._bridge_builder import (
    build_bridge_from_module,
)

CLEAN = torch.tensor([[1, 5, 9, 13, 7, 21, 30]])
CORRUPT = torch.tensor([[1, 30, 3, 22, 6, 18, 11]])

LLAMA_LIKE: dict[str, Any] = dict(
    vocab_size=40,
    hidden_size=32,
    intermediate_size=48,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    max_position_embeddings=32,
    pad_token_id=0,
    bos_token_id=1,
    eos_token_id=2,
)
MOE: dict[str, Any] = dict(num_experts=2, num_experts_per_tok=1)
CONFIGS = {
    "Olmo2ForCausalLM": lambda: Olmo2Config(**LLAMA_LIKE),
    "Olmo3ForCausalLM": lambda: Olmo3Config(**LLAMA_LIKE),
    "Exaone4ForCausalLM": lambda: Exaone4Config(
        **LLAMA_LIKE, sliding_window=4, sliding_window_pattern=2
    ),
    "FlexOlmoForCausalLM": lambda: FlexOlmoConfig(**LLAMA_LIKE, **MOE),
    "OlmoHybridForCausalLM": lambda: OlmoHybridConfig(
        **LLAMA_LIKE, layer_types=["full_attention", "linear_attention"]
    ),
    "OpenAIGPTLMHeadModel": lambda: OpenAIGPTConfig(
        vocab_size=40, n_embd=32, n_layer=2, n_head=4, n_positions=32
    ),
}


@pytest.fixture(scope="module", params=list(CONFIGS))
def bridge(request: pytest.FixtureRequest) -> TransformerBridge:
    torch.manual_seed(0)
    config = CONFIGS[request.param]()
    config.architectures = [request.param]
    config._attn_implementation = "eager"
    hf_model = AutoModelForCausalLM.from_config(config).float().eval()
    return build_bridge_from_module(hf_model, request.param, hf_config=config)


@pytest.mark.parametrize("in_place", [False, True], ids=["returned", "in_place"])
@pytest.mark.parametrize("layer", [0, 1])
def test_patching_resid_mid_replaces_the_whole_stream(
    bridge: TransformerBridge, layer: int, in_place: bool
) -> None:
    """Everything after resid_mid depends on it alone, so the clean value gives the clean logits."""
    mid = f"blocks.{layer}.hook_resid_mid"

    def patch(act: torch.Tensor, hook: Any) -> torch.Tensor:
        return act.copy_(cache[mid]) if in_place else cache[mid]

    with torch.no_grad():
        clean_logits, cache = bridge.run_with_cache(CLEAN)
        patched = bridge.run_with_hooks(CORRUPT, fwd_hooks=[(mid, patch)])

    torch.testing.assert_close(patched, clean_logits)


def test_resid_mid_edit_lands_once_and_leaves_attn_out_alone(bridge: TransformerBridge) -> None:
    mid, attn_out = "blocks.0.hook_resid_mid", "blocks.0.hook_attn_out"
    with torch.no_grad():
        _, base = bridge.run_with_cache(CLEAN)
        with bridge.hooks(fwd_hooks=[(mid, lambda act, hook: act + 1.0)]):
            _, steered = bridge.run_with_cache(CLEAN)

    torch.testing.assert_close(steered[mid], base[mid] + 1.0)
    torch.testing.assert_close(steered[attn_out], base[attn_out])


def test_resid_mid_gradient_covers_the_skip_path(bridge: TransformerBridge) -> None:
    """Attribution patching reads this gradient, so it must include the path around the MLP."""
    mid = "blocks.0.hook_resid_mid"
    probe = torch.zeros(bridge.cfg.d_model, requires_grad=True)

    def add_probe(act: torch.Tensor, hook: Any) -> torch.Tensor:
        # In place, so the probe sits on the residual stream with or without the fix.
        return act.add_(probe)

    bridge.run_with_hooks(CLEAN, return_type="loss", fwd_hooks=[(mid, add_probe)]).backward()

    _, cache = bridge.run_with_cache(CLEAN, incl_bwd=True, return_type="loss")
    torch.testing.assert_close(cache[f"{mid}_grad"].sum(dim=(0, 1)), probe.grad)


def test_hook_mlp_in_sees_the_resid_mid_edit(bridge: TransformerBridge) -> None:
    mid, mlp_in = "blocks.0.hook_resid_mid", "blocks.0.hook_mlp_in"
    bridge.set_use_hook_mlp_in(True)
    try:
        with torch.no_grad(), bridge.hooks(fwd_hooks=[(mid, lambda act, hook: act + 1.0)]):
            _, cache = bridge.run_with_cache(CLEAN)
    finally:
        bridge.set_use_hook_mlp_in(False)
    torch.testing.assert_close(cache[mlp_in], cache[mid])
