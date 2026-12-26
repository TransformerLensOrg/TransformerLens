"""Residual hooks on post-LayerNorm models name the tensors their names promise.

These blocks norm each sum, ``ln1(x + attn)`` then ``ln2(mid + mlp)``, so ``ln2``'s input is
the sum after the MLP, not the mid residual. HF's ``BertAttention`` also adds the residual and
applies ``ln1`` itself, so BERT's ``attn.hook_out`` is the whole stream.
"""

from typing import Any, NamedTuple

import pytest
import torch
import transformers

from transformer_lens.config import TransformerBridgeConfig
from transformer_lens.model_bridge import TransformerBridge
from transformer_lens.model_bridge.sources import build_bridge_from_module

N_LAYERS = 2
TEXT: dict[str, Any] = dict(vocab_size=40, max_position_embeddings=16)
ENCODER: dict[str, Any] = dict(
    hidden_size=16, num_hidden_layers=N_LAYERS, num_attention_heads=4, intermediate_size=32
)
AUDIO: dict[str, Any] = dict(
    conv_dim=(8,),
    conv_kernel=(4,),
    conv_stride=(4,),
    num_feat_extract_layers=1,
    num_conv_pos_embeddings=4,
    num_conv_pos_embedding_groups=2,
)
SEQ2SEQ: dict[str, Any] = dict(
    d_model=16,
    encoder_layers=N_LAYERS,
    decoder_layers=N_LAYERS,
    encoder_attention_heads=4,
    decoder_attention_heads=4,
    encoder_ffn_dim=32,
    decoder_ffn_dim=32,
    pad_token_id=1,
    decoder_start_token_id=2,
)
# OPT-350m: post-LN, with the narrow embedding that stands in for a final norm.
OPT_350M: dict[str, Any] = dict(
    hidden_size=16,
    num_hidden_layers=N_LAYERS,
    num_attention_heads=4,
    ffn_dim=32,
    word_embed_proj_dim=8,
    do_layer_norm_before=False,
)
CONFIGS: dict[str, tuple[str, dict[str, Any]]] = {
    "BertForMaskedLM": ("BertConfig", {**TEXT, **ENCODER}),
    "RobertaForMaskedLM": ("RobertaConfig", {**TEXT, **ENCODER, "pad_token_id": 1}),
    "BartForConditionalGeneration": ("BartConfig", {**TEXT, **SEQ2SEQ}),
    "MarianMTModel": ("MarianConfig", {**TEXT, **SEQ2SEQ}),
    "HubertModel": ("HubertConfig", {**ENCODER, **AUDIO}),
    "Wav2Vec2Model": ("Wav2Vec2Config", {**ENCODER, **AUDIO}),
    "OPTForCausalLM": ("OPTConfig", {**TEXT, **OPT_350M}),
}


class Case(NamedTuple):
    bridge: TransformerBridge
    stack: str
    clean: torch.Tensor
    corrupt: torch.Tensor
    kwargs: dict[str, Any]


def _build(architecture: str, config_class: str, options: dict[str, Any]) -> TransformerBridge:
    torch.manual_seed(0)
    config = getattr(transformers, config_class)(**options)
    config._attn_implementation = "eager"
    hf_model = getattr(transformers, architecture)(config).eval()
    return build_bridge_from_module(hf_model, architecture, hf_config=config)


@pytest.fixture(scope="module", params=list(CONFIGS))
def case(request: pytest.FixtureRequest) -> Case:
    bridge = _build(request.param, *CONFIGS[request.param])
    generator = torch.Generator().manual_seed(0)
    if request.param in ("HubertModel", "Wav2Vec2Model"):
        clean, corrupt = torch.randn(2, 1, 64, generator=generator)
        return Case(bridge, "blocks", clean, corrupt, {})
    clean, corrupt = torch.randint(3, 40, (2, 1, 7), generator=generator)
    if hasattr(bridge, "encoder_blocks"):
        decoder_input = torch.tensor([[2, 5, 6]])
        return Case(bridge, "encoder_blocks", clean, corrupt, {"decoder_input": decoder_input})
    return Case(bridge, "blocks", clean, corrupt, {})


def _cache(case: Case, inputs: torch.Tensor, fwd_hooks: Any = ()) -> Any:
    with torch.no_grad(), case.bridge.hooks(fwd_hooks=list(fwd_hooks)):
        return case.bridge.run_with_cache(inputs, **case.kwargs)[1]


@pytest.mark.parametrize("layer", range(N_LAYERS))
def test_hooks_hold_each_sublayers_contribution(case: Case, layer: int) -> None:
    cache = _cache(case, case.clean)
    pre, attn_out, mid, mlp_out, ln1_in, ln1_out, ln2_in = (
        cache[f"{case.stack}.{layer}.{name}"]
        for name in (
            "hook_resid_pre",
            "hook_attn_out",
            "hook_resid_mid",
            "hook_mlp_out",
            "ln1.hook_in",
            "ln1.hook_out",
            "ln2.hook_in",
        )
    )
    torch.testing.assert_close(pre + attn_out, ln1_in)
    torch.testing.assert_close(mid, ln1_out)
    torch.testing.assert_close(mid + mlp_out, ln2_in)


def test_zeroing_attn_out_removes_only_the_attention(case: Case) -> None:
    """The residual stream survives the ablation: ln1 then sees resid_pre alone."""
    block = f"{case.stack}.0"
    zero_attn = (f"{block}.hook_attn_out", lambda act, hook: torch.zeros_like(act))
    cache = _cache(case, case.clean, [zero_attn])
    torch.testing.assert_close(cache[f"{block}.ln1.hook_in"], cache[f"{block}.hook_resid_pre"])


@pytest.mark.parametrize("layer", range(N_LAYERS))
def test_patching_resid_mid_reaches_the_mlp_and_the_stream(case: Case, layer: int) -> None:
    block = f"{case.stack}.{layer}"
    mid = f"{block}.hook_resid_mid"
    clean = _cache(case, case.clean)
    patched = _cache(case, case.corrupt, [(mid, lambda act, hook: clean[mid])])
    for name in (f"{block}.hook_mlp_out", f"{block}.hook_resid_post"):
        torch.testing.assert_close(patched[name], clean[name])


def test_bart_decoder_resid_mid_is_read_before_the_cross_attention() -> None:
    bridge = _build("BartForConditionalGeneration", *CONFIGS["BartForConditionalGeneration"])
    tokens = torch.tensor([[5, 6, 7]])
    with torch.no_grad():
        _, cache = bridge.run_with_cache(tokens, decoder_input=tokens)
    mid = cache["decoder_blocks.0.hook_resid_mid"]
    torch.testing.assert_close(mid, cache["decoder_blocks.0.ln1.hook_out"])


@pytest.mark.parametrize(
    "architecture, options",
    [
        ("HubertModel", {**ENCODER, **AUDIO, "do_stable_layer_norm": True}),
        ("OPTForCausalLM", {**TEXT, **OPT_350M, "word_embed_proj_dim": 16}),
    ],
)
def test_pre_layernorm_variants_keep_ln2_hook_in(architecture: str, options: dict) -> None:
    options = {**options, "do_layer_norm_before": True} if "OPT" in architecture else options
    bridge = _build(architecture, CONFIGS[architecture][0], options)
    assert bridge.blocks[0].hook_aliases["hook_resid_mid"] == "ln2.hook_in"


@pytest.mark.parametrize("family", ["Hubert", "Wav2Vec2"])
def test_pre_layernorm_audio_resid_mid_with_a_bare_tl_config(family: str) -> None:
    """A hand-written tl_config need not name the layout; the wrapped model's config has it."""
    torch.manual_seed(0)
    config = getattr(transformers, f"{family}Config")(**ENCODER, **AUDIO, do_stable_layer_norm=True)
    config._attn_implementation = "eager"
    hf_model = getattr(transformers, f"{family}Model")(config).eval()
    tl_config = TransformerBridgeConfig(
        d_model=16, d_head=4, n_heads=4, n_layers=N_LAYERS, n_ctx=64, d_mlp=32, act_fn="gelu"
    )
    bridge = build_bridge_from_module(hf_model, f"{family}Model", tl_config=tl_config)
    with torch.no_grad():
        cache: Any = bridge.run_with_cache(torch.randn(1, 64))[1]
    pre, attn_out, mid = (
        cache[f"blocks.0.{name}"] for name in ("hook_resid_pre", "hook_attn_out", "hook_resid_mid")
    )
    torch.testing.assert_close(mid, pre + attn_out)
