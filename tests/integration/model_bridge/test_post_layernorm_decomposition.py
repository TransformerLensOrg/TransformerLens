"""Residual decompositions refuse post-LayerNorm models instead of returning a wrong sum.

These blocks norm the whole stream after each add, which rescales every earlier write, so the
component outputs do not add up to the residual stream.
"""

from typing import Any

import pytest
import torch
import transformers

from transformer_lens.benchmarks.adapter_coverage import _check_residual_sum
from transformer_lens.config import TransformerBridgeConfig
from transformer_lens.model_bridge import TransformerBridge
from transformer_lens.model_bridge.sources import build_bridge_from_module

TEXT: dict[str, Any] = dict(vocab_size=40, max_position_embeddings=16)
SIZES: dict[str, Any] = dict(
    hidden_size=16, num_hidden_layers=2, num_attention_heads=4, intermediate_size=32
)
OPT: dict[str, Any] = dict(
    **TEXT, hidden_size=16, num_hidden_layers=2, num_attention_heads=4, ffn_dim=32
)
GPT: dict[str, Any] = dict(vocab_size=40, n_positions=16, n_embd=16, n_layer=2, n_head=4)
AUDIO: dict[str, Any] = dict(
    **SIZES,
    conv_dim=(8,),
    conv_kernel=(4,),
    conv_stride=(4,),
    num_feat_extract_layers=1,
    num_conv_pos_embeddings=4,
    num_conv_pos_embedding_groups=2,
)
POST_LN = [
    ("BertForMaskedLM", "BertConfig", {**TEXT, **SIZES}),
    ("RobertaForMaskedLM", "RobertaConfig", {**TEXT, **SIZES, "pad_token_id": 1}),
    ("OpenAIGPTLMHeadModel", "OpenAIGPTConfig", GPT),
    (
        "OPTForCausalLM",
        "OPTConfig",
        {**OPT, "do_layer_norm_before": False, "word_embed_proj_dim": 8},
    ),
    ("HubertModel", "HubertConfig", AUDIO),
    ("Wav2Vec2Model", "Wav2Vec2Config", AUDIO),
]
PRE_LN = [
    ("GPT2LMHeadModel", "GPT2Config", GPT),
    ("OPTForCausalLM", "OPTConfig", {**OPT, "do_layer_norm_before": True}),
]


def _run(architecture: str, config_class: str, options: dict[str, Any]) -> tuple[Any, Any]:
    torch.manual_seed(0)
    config = getattr(transformers, config_class)(**options)
    config._attn_implementation = "eager"
    hf_model = getattr(transformers, architecture)(config).eval()
    bridge = build_bridge_from_module(hf_model, architecture, hf_config=config)
    audio = architecture in ("HubertModel", "Wav2Vec2Model")
    inputs = torch.randn(1, 64) if audio else torch.randint(3, 40, (1, 7))
    with torch.no_grad():
        return bridge, bridge.run_with_cache(inputs)[1]


@pytest.fixture(scope="module", params=POST_LN, ids=lambda param: param[0])
def post_ln(request: pytest.FixtureRequest) -> tuple[TransformerBridge, Any]:
    return _run(*request.param)


@pytest.mark.parametrize("kwargs", [{}, {"layer": 0}, {"layer": 1, "mlp_input": True}])
def test_post_layernorm_models_refuse(post_ln: Any, kwargs: dict[str, Any]) -> None:
    _, cache = post_ln
    for decompose in (
        cache.decompose_resid,
        cache.decompose_resid_labels,
        cache.get_full_resid_decomposition,
    ):
        with pytest.raises(NotImplementedError, match="accumulated_resid"):
            decompose(**kwargs)


def test_suggested_alternatives_work(post_ln: Any) -> None:
    bridge, cache = post_ln
    stream = cache.accumulated_resid(layer=1)
    torch.testing.assert_close(stream[-1], cache["blocks.1.hook_resid_pre"])
    assert cache.stack_activation("mlp_out").shape[0] == bridge.cfg.n_layers


def test_coverage_check_skips_with_the_reason(post_ln: Any) -> None:
    result = _check_residual_sum(*post_ln)
    assert result["status"] == "skip"
    assert "post-LN" in result["reason"]


@pytest.mark.parametrize("model", PRE_LN, ids=lambda param: param[0])
def test_pre_layernorm_models_still_decompose(model: Any) -> None:
    _, cache = _run(*model)
    stream = cache["blocks.1.hook_resid_post"]
    torch.testing.assert_close(cache.decompose_resid().sum(0), stream)
    torch.testing.assert_close(cache.get_full_resid_decomposition().sum(0), stream)


def test_pre_layernorm_hubert_is_not_refused() -> None:
    """The same architecture has both layouts; the adapter tells them apart by the config."""
    _, cache = _run("HubertModel", "HubertConfig", {**AUDIO, "do_stable_layer_norm": True})
    written = cache.decompose_resid(incl_embeds=False).sum(0)
    stream_change = cache["blocks.1.hook_resid_post"] - cache["blocks.0.hook_resid_pre"]
    torch.testing.assert_close(written, stream_change)


@pytest.mark.parametrize("family", ["Hubert", "Wav2Vec2"])
def test_pre_layernorm_audio_is_not_refused_with_a_bare_tl_config(family: str) -> None:
    """A hand-written tl_config need not name the layout; the wrapped model's config has it."""
    torch.manual_seed(0)
    config = getattr(transformers, f"{family}Config")(**AUDIO, do_stable_layer_norm=True)
    config._attn_implementation = "eager"
    hf_model = getattr(transformers, f"{family}Model")(config).eval()
    tl_config = TransformerBridgeConfig(
        d_model=16, d_head=4, n_heads=4, n_layers=2, n_ctx=64, d_mlp=32, act_fn="gelu"
    )
    bridge = build_bridge_from_module(hf_model, f"{family}Model", tl_config=tl_config)
    with torch.no_grad():
        cache: Any = bridge.run_with_cache(torch.randn(1, 64))[1]
    written = cache.decompose_resid(incl_embeds=False).sum(0)
    stream_change = cache["blocks.1.hook_resid_post"] - cache["blocks.0.hook_resid_pre"]
    torch.testing.assert_close(written, stream_change)
    assert cache.decompose_resid_labels(incl_embeds=False)
    cache.get_full_resid_decomposition()
