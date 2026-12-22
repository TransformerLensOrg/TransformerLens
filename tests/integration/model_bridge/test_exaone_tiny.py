"""Tiny EXAONE-3.x checkpoints with random weights, loaded with transformers' own classes.

transformers 5.24 and later load them as ``LlamaForCausalLM``. The Hub's modeling code, which
older versions need, is covered by the slow test_exaone_adapter.py.
"""

import pytest
import torch
import transformers
from packaging import version
from transformers import CONFIG_MAPPING, AutoModelForCausalLM, LlamaConfig

from tests.integration.model_bridge.helpers import (
    make_tiny_pair,
    save_with_unusable_hub_code,
)
from transformer_lens.model_bridge.bridge import TransformerBridge

TINY = dict(
    vocab_size=128,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    max_position_embeddings=64,
    pad_token_id=0,
    bos_token_id=1,
    eos_token_id=2,
)


def test_bridge_maps_the_llama_module_names() -> None:
    bridge, ref = make_tiny_pair(LlamaConfig(**TINY), "ExaoneForCausalLM")
    assert bridge.cfg.default_prepend_bos is False
    ids = torch.randint(0, 128, (1, 12))
    with torch.no_grad():
        logits, cache = bridge.run_with_cache(ids)
        torch.testing.assert_close(logits, ref(input_ids=ids).logits)
    assert cache["blocks.1.attn.hook_pattern"].shape == (1, 4, 12, 12)
    assert cache["blocks.1.attn.hook_k"].shape == (1, 12, 2, 8)
    assert cache["blocks.1.mlp.hook_post"].shape == (1, 12, 64)
    # verify_models compares the attention blocks with this model's rotary embedding.
    bridge.adapter.setup_component_testing(ref, bridge_model=bridge)
    assert bridge.blocks[1].attn._rotary_emb is ref.model.rotary_emb


@pytest.mark.skipif(
    version.parse(transformers.__version__).release < (5, 25),
    reason="the Hub's modeling code is used below transformers 5.25",
)
@pytest.mark.parametrize("trust_remote_code", [False, True])
def test_published_weight_names_load(tmp_path, gpt2_tokenizer, trust_remote_code: bool) -> None:
    config = CONFIG_MAPPING["exaone"](**TINY)
    ref = AutoModelForCausalLM.from_config(config, attn_implementation="eager").eval()
    path = save_with_unusable_hub_code(ref, tmp_path, "ExaoneForCausalLM")
    bridge = TransformerBridge.boot_transformers(
        path, device="cpu", tokenizer=gpt2_tokenizer, trust_remote_code=trust_remote_code
    )
    ids = torch.randint(0, 128, (1, 12))
    with torch.no_grad():
        torch.testing.assert_close(bridge(ids), ref(input_ids=ids).logits)
