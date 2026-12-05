"""boot_tl_legacy names the tokenizer and the fix when the repo's tokenizer will not load."""

from unittest.mock import patch

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from transformer_lens.config import TransformerBridgeConfig
from transformer_lens.model_bridge.bridge import TransformerBridge
from transformer_lens.model_bridge.sources import tl_legacy

REPO = "ArthurConmy/redwood_attn_2l"
TOKENIZER = "ArthurConmy/redwood_tokenizer"


def _cfg() -> TransformerBridgeConfig:
    cfg = TransformerBridgeConfig(
        d_model=16,
        d_head=8,
        n_heads=2,
        n_layers=1,
        n_ctx=8,
        d_vocab=12,
        act_fn="gelu",
        attn_only=True,
        normalization_type="LN",
        positional_embedding_type="shortformer",
        tokenizer_name=TOKENIZER,
        architecture="TransformerLensNative",
        seed=0,
    )
    setattr(cfg, "original_architecture", "neel")
    return cfg


def _defective_tokenizer(*args, **kwargs):
    raise Exception("Error while initializing BPE: Token `Ġpati` out of vocabulary")


def test_tokenizer_failure_names_tokenizer_model_and_fix():
    with (
        patch.object(tl_legacy, "derive_tl_legacy_config", return_value=_cfg()),
        patch.object(AutoTokenizer, "from_pretrained", side_effect=_defective_tokenizer),
        pytest.raises(RuntimeError) as excinfo,
    ):
        TransformerBridge.boot_tl_legacy(REPO, device="cpu")

    message = str(excinfo.value)
    assert TOKENIZER in message and REPO in message and "tokenizer=" in message
    assert "Ġpati" in str(excinfo.value.__cause__)


def test_supplied_tokenizer_skips_the_load():
    cfg = _cfg()
    weights = TransformerBridge.boot_native(cfg).state_dict()
    vocab = {f"t{i}": i for i in range(12)}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="t0")), unk_token="t0"
    )
    with (
        patch.object(tl_legacy, "derive_tl_legacy_config", return_value=cfg),
        patch.object(AutoTokenizer, "from_pretrained", side_effect=_defective_tokenizer) as load,
        patch.object(tl_legacy, "fetch_tl_legacy_state_dict", return_value={}),
        patch.object(tl_legacy, "convert_tl_checkpoint", return_value=weights),
    ):
        bridge = TransformerBridge.boot_tl_legacy(REPO, device="cpu", tokenizer=tokenizer)

    load.assert_not_called()
    assert bridge.tokenizer is tokenizer
    with torch.no_grad():
        assert bridge(torch.tensor([[1, 2, 3]])).shape == (1, 3, 12)
