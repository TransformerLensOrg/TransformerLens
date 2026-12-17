"""generate and generate_stream reject max_new_tokens below 1 with a clear error, as HF does.

With zero new tokens the sampling loop ran no steps, and the bridge failed later in
``torch.cat`` on an empty list, an error that does not name the argument.
"""

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from transformer_lens.model_bridge.sources._bridge_builder import (
    build_bridge_from_module,
)


def _tiny_bridge():
    config = GPT2Config(vocab_size=50, n_positions=32, n_embd=16, n_layer=1, n_head=2)
    config._attn_implementation = "eager"
    torch.manual_seed(42)
    hf = GPT2LMHeadModel(config).eval()
    return build_bridge_from_module(
        hf, "GPT2LMHeadModel", hf_config=config, tokenizer=None, device="cpu"
    )


@pytest.mark.parametrize("max_new_tokens", [0, -1])
@pytest.mark.parametrize("use_past_kv_cache", [True, False])
def test_generate_rejects_max_new_tokens_below_one(
    max_new_tokens: int, use_past_kv_cache: bool
) -> None:
    bridge = _tiny_bridge()
    tokens = torch.tensor([[1, 17, 42, 9]])

    with pytest.raises(ValueError, match=f"max_new_tokens.*greater than 0.*{max_new_tokens}"):
        bridge.generate(
            tokens,
            max_new_tokens=max_new_tokens,
            use_past_kv_cache=use_past_kv_cache,
            return_type="tokens",
            verbose=False,
        )


def test_generate_one_new_token_still_works() -> None:
    bridge = _tiny_bridge()
    tokens = torch.tensor([[1, 17, 42, 9]])

    out = bridge.generate(
        tokens, max_new_tokens=1, do_sample=False, return_type="tokens", verbose=False
    )

    assert out.shape == (1, 5)
    assert torch.equal(out[:, :4], tokens)


@pytest.mark.parametrize("max_new_tokens", [0, -1])
@pytest.mark.parametrize("use_past_kv_cache", [True, False])
def test_generate_stream_rejects_max_new_tokens_below_one(
    max_new_tokens: int, use_past_kv_cache: bool
) -> None:
    bridge = _tiny_bridge()
    tokens = torch.tensor([[1, 17, 42, 9]])

    with pytest.raises(ValueError, match=f"max_new_tokens.*greater than 0.*{max_new_tokens}"):
        list(
            bridge.generate_stream(
                tokens,
                max_new_tokens=max_new_tokens,
                use_past_kv_cache=use_past_kv_cache,
                return_type="tokens",
                verbose=False,
            )
        )
