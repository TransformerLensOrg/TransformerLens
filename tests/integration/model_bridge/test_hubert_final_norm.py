"""Pre-LayerNorm HuBERT and Wav2Vec2 (``do_stable_layer_norm``) norm the stream after the blocks.

HF calls that norm ``encoder.layer_norm``, the name post-LayerNorm variants use for the norm in
front of the blocks, so its place in the bridge depends on the config.
"""

from typing import Any

import pytest
import torch
import transformers

from transformer_lens.model_bridge.sources import build_bridge_from_module

CONFIG: dict[str, Any] = dict(
    vocab_size=12,
    hidden_size=16,
    num_hidden_layers=2,
    num_attention_heads=4,
    intermediate_size=32,
    conv_dim=(8,),
    conv_kernel=(4,),
    conv_stride=(4,),
    num_feat_extract_layers=1,
    num_conv_pos_embeddings=4,
    num_conv_pos_embedding_groups=2,
)
AUDIO = torch.randn(1, 64, generator=torch.Generator().manual_seed(0))


def _run(architecture: str, stable: bool = True) -> tuple[Any, Any]:
    torch.manual_seed(0)
    config_class = "HubertConfig" if architecture.startswith("Hubert") else "Wav2Vec2Config"
    config = getattr(transformers, config_class)(**CONFIG, do_stable_layer_norm=stable)
    config._attn_implementation = "eager"
    hf_model = getattr(transformers, architecture)(config).eval()
    bridge = build_bridge_from_module(hf_model, architecture, hf_config=config)
    with torch.no_grad():
        return bridge, bridge.run_with_cache(AUDIO)[1]


@pytest.fixture(scope="module", params=["HubertModel", "HubertForCTC", "Wav2Vec2Model"])
def pre_ln(request: pytest.FixtureRequest) -> tuple[Any, Any]:
    return _run(request.param)


def test_embedding_hooks_hold_what_enters_the_first_block(pre_ln: Any) -> None:
    """They used to hold the output of the last block."""
    _, cache = pre_ln
    torch.testing.assert_close(
        cache["hook_embed"] + cache["hook_pos_embed"], cache["blocks.0.hook_resid_pre"]
    )


def test_ln_final_reads_the_last_block(pre_ln: Any) -> None:
    bridge, cache = pre_ln
    assert "embed_ln" not in bridge._modules
    torch.testing.assert_close(cache["ln_final.hook_in"], cache["blocks.1.hook_resid_post"])


def test_editing_the_embedding_reaches_the_blocks(pre_ln: Any) -> None:
    bridge, clean = pre_ln
    zero_embed = ("hook_embed", lambda act, hook: torch.zeros_like(act))
    with torch.no_grad(), bridge.hooks(fwd_hooks=[zero_embed]):
        _, cache = bridge.run_with_cache(AUDIO)
    name = "blocks.0.hook_resid_pre"
    assert not torch.allclose(cache[name], clean[name])


def test_the_residual_stream_decomposes(pre_ln: Any) -> None:
    _, cache = pre_ln
    stream = cache["blocks.1.hook_resid_post"]
    torch.testing.assert_close(cache.decompose_resid().sum(0), stream)


def test_post_layernorm_variant_keeps_its_embedding_norm() -> None:
    bridge, cache = _run("HubertModel", stable=False)
    assert "ln_final" not in bridge._modules
    torch.testing.assert_close(cache["hook_embed"], cache["blocks.0.hook_resid_pre"])
