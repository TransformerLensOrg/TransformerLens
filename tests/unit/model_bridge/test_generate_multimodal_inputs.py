"""generate() with an image or audio prompt gives HF's tokens and logits at every step."""

import copy
from types import SimpleNamespace

import pytest
import torch
import transformers
from tokenizers import Tokenizer, models, pre_tokenizers

from transformer_lens.model_bridge.sources import build_bridge_from_module

PAD, MEDIA_ID, START_ID, END_ID, VIDEO_ID = 0, 90, 91, 92, 93
STEPS = 4

TEXT = dict(
    vocab_size=100,
    hidden_size=32,
    intermediate_size=37,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    max_position_embeddings=128,
    initializer_range=0.2,
    pad_token_id=PAD,
    bos_token_id=1,
    eos_token_id=2,
)
GRID_VISION = dict(
    depth=2,
    hidden_size=32,
    intermediate_size=32,
    out_hidden_size=32,
    num_heads=4,
    patch_size=4,
    spatial_merge_size=1,
    temporal_patch_size=2,
    initializer_range=0.2,
)
GRID_TOKENS = dict(
    image_token_id=MEDIA_ID,
    video_token_id=VIDEO_ID,
    vision_start_token_id=START_ID,
    vision_end_token_id=END_ID,
)
GLM_TOKENS = dict(
    image_token_id=MEDIA_ID,
    video_token_id=VIDEO_ID,
    image_start_token_id=START_ID,
    image_end_token_id=END_ID,
    video_start_token_id=94,
    video_end_token_id=95,
)


def _mrope_text(**extra):
    # A new dict each time, because config classes write into the one they are given.
    rope = {"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 1, 1]}
    return {**TEXT, "rope_parameters": rope, **extra}


def _qwen2_5_vl_config():
    return transformers.Qwen2_5_VLConfig(
        text_config=_mrope_text(), vision_config=GRID_VISION, **GRID_TOKENS
    )


def _qwen3_vl_config():
    vision = {**GRID_VISION, "num_position_embeddings": 16, "deepstack_visual_indexes": [0, 1]}
    return transformers.Qwen3VLConfig(
        text_config=_mrope_text(head_dim=8),
        vision_config=vision,
        **GRID_TOKENS,
    )


def _qwen3_5_config():
    text = _mrope_text(
        head_dim=8,
        layer_types=["full_attention", "linear_attention"],
        linear_conv_kernel_dim=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=4,
        linear_num_value_heads=8,
    )
    return transformers.Qwen3_5Config(
        text_config=text,
        vision_config={**GRID_VISION, "num_position_embeddings": 16},
        **GRID_TOKENS,
    )


def _glm4v_config():
    return transformers.Glm4vConfig(
        text_config=_mrope_text(),
        vision_config={**GRID_VISION, "image_size": 16},
        **GLM_TOKENS,
    )


def _gemma3_config():
    vision = dict(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        image_size=8,
        patch_size=4,
    )
    return transformers.Gemma3Config(
        text_config={**TEXT, "head_dim": 8, "sliding_window": 8},
        vision_config=vision,
        mm_tokens_per_image=4,
        image_token_index=MEDIA_ID,
    )


def _qwen2_audio_config():
    audio = dict(
        num_mel_bins=8,
        d_model=16,
        encoder_layers=1,
        encoder_attention_heads=2,
        encoder_ffn_dim=16,
        max_source_positions=8,
        init_std=0.2,
    )
    return transformers.Qwen2AudioConfig(
        audio_config=audio, text_config={"model_type": "qwen2", **TEXT}, audio_token_index=MEDIA_ID
    )


CONFIGS = {
    "Qwen2_5_VLForConditionalGeneration": _qwen2_5_vl_config,
    "Qwen3VLForConditionalGeneration": _qwen3_vl_config,
    "Qwen3_5ForConditionalGeneration": _qwen3_5_config,
    "Glm4vForConditionalGeneration": _glm4v_config,
    "Gemma3ForConditionalGeneration": _gemma3_config,
    "Qwen2AudioForConditionalGeneration": _qwen2_audio_config,
}


def _media(architecture, generator):
    """Two prompts' media inputs and the number of placeholder tokens of each."""
    if architecture == "Gemma3ForConditionalGeneration":
        return {"pixel_values": torch.randn(2, 3, 8, 8, generator=generator)}, [4, 4]
    if architecture == "Qwen2AudioForConditionalGeneration":
        features = torch.randn(2, 8, 16, generator=generator)
        mask = torch.ones(2, 16, dtype=torch.long)
        return {"input_features": features, "feature_attention_mask": mask}, [4, 4]
    # Images of different sizes give the two rows different mRoPE offsets.
    patches = torch.randn(4 + 16, 3 * 2 * 4 * 4, generator=generator)
    grid = torch.tensor([[1, 2, 2], [1, 4, 4]])
    return {"pixel_values": patches, "image_grid_thw": grid}, [4, 16]


def _batch(architecture):
    """A left-padded batch of two prompts, as a processor returns it."""
    generator = torch.Generator().manual_seed(0)
    media, counts = _media(architecture, generator)
    rows = [
        [5, START_ID, *[MEDIA_ID] * counts[0], END_ID, 6, 7],
        [8, 9, 10, START_ID, *[MEDIA_ID] * counts[1], END_ID, 11],
    ]
    width = max(map(len, rows))
    tokens = torch.tensor([[PAD] * (width - len(row)) + row for row in rows])
    inputs = {"attention_mask": (tokens != PAD).long(), **media}
    if "image_grid_thw" in media:
        inputs["mm_token_type_ids"] = (tokens == MEDIA_ID).long()
    elif "pixel_values" in media:
        inputs["token_type_ids"] = (tokens == MEDIA_ID).long()
    return tokens, inputs


def _single(architecture):
    """The second, unpadded prompt on its own, without an attention mask."""
    tokens, inputs = _batch(architecture)
    single = {name: value[1:] for name, value in inputs.items() if name != "attention_mask"}
    if "image_grid_thw" in inputs:
        single["pixel_values"] = inputs["pixel_values"][4:]
    return tokens[1:], single


def _tokenizer():
    """Word ``w<i>`` is token ``i``."""
    vocab = {"<pad>": PAD, "<bos>": 1, "<eos>": 2, **{f"w{i}": i for i in range(3, 100)}}
    words = Tokenizer(models.WordLevel(vocab, unk_token="<pad>"))
    words.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return transformers.PreTrainedTokenizerFast(
        tokenizer_object=words, pad_token="<pad>", bos_token="<bos>", eos_token="<eos>"
    )


@pytest.fixture(scope="module", params=list(CONFIGS))
def pair(request):
    architecture = request.param
    config = CONFIGS[architecture]()
    config._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = getattr(transformers, architecture)(config).eval()
        with torch.no_grad():
            # HF rejects a generated placeholder token; a zero row is never the largest logit.
            model.get_output_embeddings().weight[[MEDIA_ID, VIDEO_ID]] = 0
            if architecture == "Gemma3ForConditionalGeneration":
                # Zero-initialized, which would hide the image.
                model.model.multi_modal_projector.mm_input_projection_weight.normal_(0, 0.2)
    reference = copy.deepcopy(model)
    bridge = build_bridge_from_module(
        model,
        architecture,
        hf_config=config,
        tokenizer=_tokenizer(),
        dtype=torch.float32,
        device="cpu",
    ).eval()
    return SimpleNamespace(architecture=architecture, bridge=bridge, reference=reference)


def _hf_generate(pair, tokens, inputs, cached):
    with torch.no_grad():
        return pair.reference.generate(
            tokens,
            max_new_tokens=STEPS,
            do_sample=False,
            use_cache=cached,
            eos_token_id=[],
            pad_token_id=PAD,
            output_logits=True,
            return_dict_in_generate=True,
            **inputs,
        )


def _bridge_generate(pair, prompt, inputs, cached, **kwargs):
    return pair.bridge.generate(
        prompt,
        max_new_tokens=STEPS,
        do_sample=False,
        use_past_kv_cache=cached,
        stop_at_eos=False,
        verbose=False,
        return_type="tokens",
        output_logits=True,
        **inputs,
        **kwargs,
    )


def _assert_same_generation(actual, expected):
    assert torch.equal(actual.sequences, expected.sequences)
    for step, (logits, reference) in enumerate(zip(actual.logits, expected.logits, strict=True)):
        torch.testing.assert_close(
            logits, reference, rtol=1e-4, atol=1e-4, msg=lambda text: f"step {step}: {text}"
        )


@pytest.mark.parametrize("cached", [True, False])
@pytest.mark.parametrize("prompt", [_single, _batch], ids=["single", "left_padded_batch"])
def test_generate_matches_hf(pair, prompt, cached):
    tokens, inputs = prompt(pair.architecture)
    expected = _hf_generate(pair, tokens, inputs, cached)
    _assert_same_generation(_bridge_generate(pair, tokens, inputs, cached), expected)


@pytest.mark.parametrize("pair", ["Qwen3VLForConditionalGeneration"], indirect=True)
def test_padded_string_batch_matches_hf(pair):
    """The mask the bridge derives for a list of strings sets the cached positions too."""
    tokens, inputs = _batch(pair.architecture)
    expected = _hf_generate(pair, tokens, inputs, cached=True)
    strings = [" ".join(f"w{i}" for i in row if i != PAD) for row in tokens.tolist()]
    del inputs["attention_mask"]
    actual = _bridge_generate(pair, strings, inputs, cached=True, prepend_bos=False)
    _assert_same_generation(actual, expected)


@pytest.mark.parametrize("cached", [True, False])
@pytest.mark.parametrize("pair", ["Qwen2_5_VLForConditionalGeneration"], indirect=True)
def test_video_prompt_matches_hf(pair, cached):
    """Frame times can put a video's last position beyond that of the text after it."""
    tokens = torch.tensor([[5, START_ID, *[VIDEO_ID] * 12, END_ID, 6, 7]])
    frames = torch.randn(12, 3 * 2 * 4 * 4, generator=torch.Generator().manual_seed(0))
    inputs = {
        "pixel_values_videos": frames,
        "video_grid_thw": torch.tensor([[3, 2, 2]]),
        "mm_token_type_ids": 2 * (tokens == VIDEO_ID).long(),
    }
    expected = _hf_generate(pair, tokens, inputs, cached)
    _assert_same_generation(_bridge_generate(pair, tokens, inputs, cached), expected)


@pytest.mark.parametrize("pair", ["Qwen3VLForConditionalGeneration"], indirect=True)
def test_text_prompt_after_an_image_matches_hf(pair):
    """The image's position offset does not carry over to the next call."""
    _bridge_generate(pair, *_single(pair.architecture), cached=True)
    tokens = torch.tensor([[5, 6, 7, 8]])
    expected = _hf_generate(pair, tokens, {}, cached=True)
    _assert_same_generation(_bridge_generate(pair, tokens, {}, cached=True), expected)


@pytest.mark.parametrize("pair", ["Gemma3ForConditionalGeneration"], indirect=True)
@pytest.mark.parametrize("cached, runs", [(True, 1), (False, STEPS)])
def test_vision_hooks_fire_when_the_prompt_is_run(pair, cached, runs):
    tokens, inputs = _single(pair.architecture)
    fired = []
    hook = ("vision_encoder.hook_out", lambda value, hook: fired.append(hook.name))
    with pair.bridge.hooks(fwd_hooks=[hook]):
        _bridge_generate(pair, tokens, inputs, cached)
    assert len(fired) == runs
