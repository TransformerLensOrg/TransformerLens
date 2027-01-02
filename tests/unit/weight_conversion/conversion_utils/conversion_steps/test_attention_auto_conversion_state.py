"""AttentionAutoConversion keeps no per-call state across forwards."""

import torch
from transformers import AutoConfig, AutoModelForCausalLM

from transformer_lens.conversion_utils.conversion_steps import AttentionAutoConversion
from transformer_lens.hook_points import HookPoint
from transformer_lens.model_bridge import TransformerBridge


def _state_sizes(conversion: AttentionAutoConversion) -> dict:
    return {
        key: len(value) if isinstance(value, (dict, list, set)) else value
        for key, value in vars(conversion).items()
    }


def test_repeated_forwards_leave_conversion_state_unchanged():
    cfg = AutoConfig.for_model(
        "gpt2", n_embd=32, n_layer=2, n_head=4, n_positions=64, vocab_size=100
    )
    torch.manual_seed(0)
    hf_model = AutoModelForCausalLM.from_config(cfg).eval()
    bridge = TransformerBridge.boot_transformers("gpt2", hf_model=hf_model, device="cpu")
    conversions = {
        id(module.hook_conversion): module.hook_conversion
        for module in bridge.modules()
        if isinstance(module, HookPoint)
        and isinstance(module.hook_conversion, AttentionAutoConversion)
    }
    assert conversions

    tokens = torch.tensor([[1, 5, 9, 2, 7, 3]])
    with torch.no_grad():
        bridge.run_with_cache(tokens)
        before = {key: _state_sizes(conv) for key, conv in conversions.items()}
        for _ in range(5):
            bridge.run_with_cache(tokens)
    assert {key: _state_sizes(conv) for key, conv in conversions.items()} == before
