"""A shortformer_pos_embed tensor raises instead of being silently dropped by the forward."""

from unittest.mock import MagicMock

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from transformer_lens.config import TransformerBridgeConfig
from transformer_lens.factories.architecture_adapter_factory import (
    ArchitectureAdapterFactory,
)
from transformer_lens.model_bridge import TransformerBridge
from transformer_lens.model_bridge.sources._bridge_builder import (
    build_bridge_config_from_hf,
)

TOKENS = torch.tensor([[1, 5, 3, 5, 2, 7], [4, 4, 0, 9, 9, 1]])


def _native(positional_embedding_type: str) -> TransformerBridge:
    cfg = TransformerBridgeConfig(
        d_model=32,
        d_head=16,
        n_heads=2,
        n_layers=2,
        n_ctx=8,
        d_vocab=16,
        d_mlp=64,
        act_fn="gelu",
        normalization_type="LN",
        attention_dir="causal",
        positional_embedding_type=positional_embedding_type,
        seed=0,
    )
    return TransformerBridge.boot_native(cfg)


def _hf_gpt2() -> TransformerBridge:
    torch.manual_seed(0)
    config = GPT2Config(n_layer=2, n_embd=32, n_head=2, vocab_size=16, n_positions=8)
    config.architectures = ["GPT2LMHeadModel"]
    hf = GPT2LMHeadModel(config).eval()
    cfg = build_bridge_config_from_hf(hf.config, "GPT2LMHeadModel", "tiny", torch.float32)
    adapter = ArchitectureAdapterFactory.select_architecture_adapter(cfg)
    return TransformerBridge(model=hf, adapter=adapter, tokenizer=MagicMock())


BRIDGES = {
    "native-shortformer": lambda: _native("shortformer"),
    "native-standard": lambda: _native("standard"),
    "hf-gpt2": _hf_gpt2,
}


@pytest.fixture(params=list(BRIDGES))
def bridge(request) -> TransformerBridge:
    return BRIDGES[request.param]()


def test_none_from_input_to_embed_resumes_unchanged(bridge):
    with torch.no_grad():
        expected = bridge(TOKENS)
        residual, _, shortformer_pos_embed, _ = bridge.input_to_embed(TOKENS)
        assert shortformer_pos_embed is None
        resumed = bridge(residual, start_at_layer=0, shortformer_pos_embed=shortformer_pos_embed)
    torch.testing.assert_close(resumed, expected, atol=1e-5, rtol=0)


@pytest.mark.parametrize("resume", [True, False])
def test_tensor_raises(bridge, resume):
    with torch.no_grad():
        residual = bridge.input_to_embed(TOKENS)[0]
        pos = torch.randn_like(residual)
        args = (residual,) if resume else (TOKENS,)
        kwargs = {"start_at_layer": 0} if resume else {}
        with pytest.raises(ValueError, match="re-derive"):
            bridge(*args, shortformer_pos_embed=pos, **kwargs)
        with pytest.raises(ValueError, match="re-derive"):
            bridge.run_with_cache(*args, shortformer_pos_embed=pos, **kwargs)
