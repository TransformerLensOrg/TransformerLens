"""Florence-2's generate() gives HF's tokens and logits at every step."""

import copy
from types import SimpleNamespace

import pytest
import torch
import transformers

from transformer_lens.model_bridge.sources import build_bridge_from_module

PAD, IMAGE = 1, 4
STEPS = 5


@pytest.fixture(scope="module")
def pair():
    text = dict(
        model_type="bart",
        vocab_size=99,
        max_position_embeddings=64,
        d_model=16,
        encoder_layers=1,
        encoder_ffn_dim=16,
        encoder_attention_heads=2,
        decoder_layers=1,
        decoder_ffn_dim=16,
        decoder_attention_heads=2,
        init_std=0.5,
        pad_token_id=PAD,
        bos_token_id=0,
        eos_token_id=2,
        decoder_start_token_id=2,
        forced_eos_token_id=None,
    )
    vision = dict(
        depths=[1],
        patch_size=[7],
        patch_stride=[4],
        patch_padding=[3],
        patch_prenorm=[False],
        embed_dim=[16],
        num_heads=[1],
        num_groups=[1],
        projection_dim=16,
    )
    config = transformers.Florence2Config(
        text_config=text, vision_config=vision, image_token_id=IMAGE
    )
    config._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = transformers.Florence2ForConditionalGeneration(config).eval()
    reference = copy.deepcopy(model)
    bridge = build_bridge_from_module(
        model,
        "Florence2ForConditionalGeneration",
        hf_config=config,
        tokenizer=None,
        dtype=torch.float32,
        device="cpu",
    ).eval()
    return SimpleNamespace(bridge=bridge, reference=reference)


def _inputs():
    """Two prompts of different length, each with its own image of 5 tokens."""
    tokens = torch.tensor([[IMAGE] * 5 + [10, 11, 12, 2], [IMAGE] * 5 + [20, 2, PAD, PAD]])
    images = 5 * torch.randn(2, 3, 8, 8, generator=torch.Generator().manual_seed(0))
    return tokens, {"attention_mask": (tokens != PAD).long(), "pixel_values": images}


def _bridge_generate(bridge, tokens, inputs):
    return bridge.generate(
        tokens,
        max_new_tokens=STEPS,
        do_sample=False,
        stop_at_eos=False,
        verbose=False,
        return_type="tokens",
        output_logits=True,
        **inputs,
    )


@pytest.mark.parametrize("with_image", [True, False])
def test_generate_matches_hf(pair, with_image):
    tokens, inputs = _inputs()
    if not with_image:
        tokens, inputs = tokens[:, 5:], {"attention_mask": inputs["attention_mask"][:, 5:]}
    with torch.no_grad():
        expected = pair.reference.generate(
            tokens,
            max_new_tokens=STEPS,
            do_sample=False,
            num_beams=1,
            eos_token_id=[],
            output_logits=True,
            return_dict_in_generate=True,
            **inputs,
        )
    actual = _bridge_generate(pair.bridge, tokens, inputs)
    assert torch.equal(actual.sequences, expected.sequences)
    torch.testing.assert_close(torch.stack(actual.logits), torch.stack(expected.logits))


def test_image_is_encoded_once(pair):
    fired = []
    names = ["vision_encoder.hook_out", "encoder_blocks.0.hook_out", "decoder_blocks.0.hook_out"]
    with pair.bridge.hooks(
        fwd_hooks=[(name, lambda value, hook: fired.append(hook.name)) for name in names]
    ):
        _bridge_generate(pair.bridge, *_inputs())
    assert [fired.count(name) for name in names] == [1, 1, STEPS]
