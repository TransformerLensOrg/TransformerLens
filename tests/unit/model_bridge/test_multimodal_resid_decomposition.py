"""The residual decomposition adds up when image features replace part of the prompt.

A vision-language model overwrites the embedding at its image placeholder positions, so
``hook_embed`` there is not what enters the stream. The decomposition carries those
positions in their own ``image_embed`` row. The fixture is a seeded tiny LLaVA built from
a local config, so no Hub access is needed.
"""

import copy
from typing import Any

import pytest
import torch
from transformers import (
    CLIPVisionConfig,
    LlamaConfig,
    LlavaConfig,
    LlavaForConditionalGeneration,
)

from transformer_lens.model_bridge.sources import build_bridge_from_module

IMAGE_TOKEN = 127
# Four image placeholders (a 28px image in 14px patches), then text.
TOKENS = torch.tensor([[1, IMAGE_TOKEN, IMAGE_TOKEN, IMAGE_TOKEN, IMAGE_TOKEN, 17, 42, 99, 7]])
IMAGE_POSITIONS = TOKENS[0] == IMAGE_TOKEN


@pytest.fixture(scope="module")
def bridge() -> Any:
    vision = CLIPVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        image_size=28,
        patch_size=14,
        projection_dim=32,
    )
    text = LlamaConfig(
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
    config = LlavaConfig(
        vision_config=vision,
        text_config=text,
        image_token_index=IMAGE_TOKEN,
        vision_feature_layer=-1,
        image_seq_length=4,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        hf_model = LlavaForConditionalGeneration(config).eval()
    return build_bridge_from_module(
        hf_model,
        "LlavaForConditionalGeneration",
        hf_config=copy.deepcopy(hf_model.config),
        device="cpu",
    ).eval()


@pytest.fixture(scope="module")
def pixels() -> torch.Tensor:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1)
        return torch.randn(1, 3, 28, 28)


@pytest.fixture()
def image_cache(bridge: Any, pixels: torch.Tensor) -> Any:
    with torch.no_grad():
        _, cache = bridge.run_with_cache(TOKENS, pixel_values=pixels)
    return cache


def _final_stream(cache: Any) -> torch.Tensor:
    return cache["blocks.1.hook_resid_post"]


def test_decomposition_adds_up_with_an_image(image_cache: Any) -> None:
    rows, labels = image_cache.decompose_resid(return_labels=True)
    assert labels[:2] == ["embed", "image_embed"]
    assert torch.allclose(rows.sum(0), _final_stream(image_cache), atol=1e-5)


def test_image_row_holds_the_features_and_embed_gives_those_positions_up(image_cache: Any) -> None:
    rows, labels = image_cache.decompose_resid(layer=0, return_labels=True)
    by_label = dict(zip(labels, rows))
    entered = image_cache["blocks.0.hook_resid_pre"]
    assert torch.equal(by_label["image_embed"][0, IMAGE_POSITIONS], entered[0, IMAGE_POSITIONS])
    assert not by_label["image_embed"][0, ~IMAGE_POSITIONS].any()
    assert not by_label["embed"][0, IMAGE_POSITIONS].any()
    assert torch.equal(
        by_label["embed"][0, ~IMAGE_POSITIONS], image_cache["hook_embed"][0, ~IMAGE_POSITIONS]
    )


def test_full_decomposition_adds_up_with_an_image(image_cache: Any) -> None:
    rows, labels = image_cache.get_full_resid_decomposition(
        expand_neurons=False, return_labels=True
    )
    assert "image_embed" in labels
    assert torch.allclose(rows.sum(0), _final_stream(image_cache), atol=1e-5)


def test_a_text_prompt_keeps_its_rows(bridge: Any) -> None:
    with torch.no_grad():
        _, cache = bridge.run_with_cache(TOKENS[:, 5:])
    labels = cache.decompose_resid_labels()
    assert [label for label in labels if "embed" in label] == ["embed"]


def test_an_unreplaced_placeholder_stays_in_embed(bridge: Any) -> None:
    """Without pixels the model embeds the placeholder like any token."""
    with torch.no_grad():
        _, cache = bridge.run_with_cache(TOKENS)
    assert "image_embed" not in cache.decompose_resid_labels()


def test_positions_come_from_the_prompt_when_the_embedding_saw_padding(image_cache: Any) -> None:
    """Gemma swaps placeholder ids for padding before embedding; the prompt still has them."""
    assert torch.equal(image_cache.input_ids, TOKENS)
    image_cache.cache_dict["embed.hook_in"] = torch.zeros_like(TOKENS)
    assert "image_embed" in image_cache.decompose_resid_labels()
    image_cache.input_ids = None
    assert "image_embed" not in image_cache.decompose_resid_labels()


def test_a_batch_slice_keeps_the_prompt_ids(image_cache: Any) -> None:
    image_cache.cache_dict["embed.hook_in"] = torch.zeros_like(TOKENS)
    sliced = image_cache.apply_slice_to_batch_dim(0)
    assert torch.equal(sliced.input_ids, TOKENS[0])
    assert "image_embed" in sliced.decompose_resid_labels()


def test_features_added_between_blocks_get_a_row_at_image_positions_only(image_cache: Any) -> None:
    """DeepStack-style models add tower features to the stream between blocks."""
    entered = image_cache.cache_dict["blocks.1.hook_resid_pre"]
    added = torch.ones_like(entered)
    image_cache.cache_dict["blocks.1.hook_resid_pre"] = entered + added
    rows, labels = image_cache.decompose_resid(layer=1, return_labels=True)
    by_label = dict(zip(labels, rows))
    assert torch.allclose(
        by_label["1_image_embed"][0, IMAGE_POSITIONS], added[0, IMAGE_POSITIONS], atol=1e-6
    )
    # A step at a text position has no tower to come from, so no row absorbs it.
    assert not by_label["1_image_embed"][0, ~IMAGE_POSITIONS].any()


def test_features_added_after_the_last_block_are_read_at_the_final_norm(image_cache: Any) -> None:
    final = _final_stream(image_cache)
    image_cache.cache_dict["ln_final.hook_in"] = final + 1.0
    rows, labels = image_cache.decompose_resid(return_labels=True)
    assert "2_image_embed" in labels
    summed = rows.sum(0)
    assert torch.allclose(summed[0, IMAGE_POSITIONS], final[0, IMAGE_POSITIONS] + 1.0, atol=1e-5)
    assert torch.allclose(summed[0, ~IMAGE_POSITIONS], final[0, ~IMAGE_POSITIONS], atol=1e-5)
