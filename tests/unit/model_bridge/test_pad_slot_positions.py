"""A padded string batch and the same tokens under its mask give pad slots one position rule."""

import pytest
import torch
from transformers import AutoModelForMaskedLM

from transformer_lens.model_bridge import TransformerBridge

PROMPTS = ["The capital of France is a city", "Hello"]
GPT2 = "hf-internal-testing/tiny-random-gpt2"
LLAMA = "hf-internal-testing/tiny-random-LlamaForCausalLM"
BERT = "hf-internal-testing/tiny-random-BertForMaskedLM"


@pytest.fixture(scope="module", params=[GPT2, LLAMA, BERT])
def bridge(request):
    return TransformerBridge.boot_transformers(
        request.param, device="cpu", dtype=torch.float32
    ).eval()


@pytest.mark.parametrize("padding_side", ["left", "right"])
def test_string_batch_matches_tokens_under_its_mask(bridge, padding_side) -> None:
    """Pad slots included: the string path must not derive its own pad positions."""
    if padding_side == "right" and bridge.cfg.attention_dir == "causal":
        pytest.skip("a causal right-padded string batch runs unmasked")
    tokens, mask = bridge._to_tokens_and_mask(PROMPTS, prepend_bos=None, padding_side=padding_side)
    assert not bool(mask.all())
    with torch.no_grad():
        from_strings = bridge(PROMPTS, padding_side=padding_side)
        from_tokens = bridge(tokens, attention_mask=mask)

    torch.testing.assert_close(from_strings, from_tokens, rtol=0, atol=1e-6)


def test_string_batch_matches_resumed_forward_at_pad_slots(bridge) -> None:
    with torch.no_grad():
        logits, cache = bridge.run_with_cache(PROMPTS, padding_side="left")
        residual, _, _, mask = bridge.input_to_embed(PROMPTS, padding_side="left")
        resumed = bridge(residual, start_at_layer=0, attention_mask=mask)

    assert mask is not None and not bool(mask.all())
    torch.testing.assert_close(residual, cache["blocks.0.hook_resid_pre"], rtol=0, atol=1e-6)
    torch.testing.assert_close(resumed, logits, rtol=0, atol=1e-6)


@pytest.mark.parametrize("padding_side", ["left", "right"])
def test_attended_slots_match_each_prompt_alone(bridge, padding_side) -> None:
    _, mask = bridge._to_tokens_and_mask(PROMPTS, prepend_bos=None, padding_side=padding_side)
    with torch.no_grad():
        batched = bridge(PROMPTS, padding_side=padding_side)
        for row, prompt in enumerate(PROMPTS):
            alone = bridge(prompt)[0]
            torch.testing.assert_close(
                batched[row][mask[row].bool()], alone, rtol=0, atol=1e-5, msg=prompt
            )


def test_right_padded_bert_pad_slots_match_hugging_face() -> None:
    """HF's own forward leaves an unshifted row's positions at arange, pads included."""
    hf_model = AutoModelForMaskedLM.from_pretrained(BERT, attn_implementation="eager").eval()
    bridge = TransformerBridge.boot_transformers(BERT, device="cpu", dtype=torch.float32).eval()
    tokens, mask = bridge._to_tokens_and_mask(PROMPTS, prepend_bos=None, padding_side="right")
    with torch.no_grad():
        expected = hf_model(input_ids=tokens, attention_mask=mask).logits
        actual = bridge(PROMPTS, padding_side="right")

    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-5)
