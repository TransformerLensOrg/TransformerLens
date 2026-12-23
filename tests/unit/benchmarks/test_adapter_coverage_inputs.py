"""The coverage checks run on the input each kind of model takes, not only on text.

A vision or audio model has no text prompt, and a vision-language model checked on text
alone never runs its tower. Fixtures are seeded tiny models from local HF configs.
"""

import copy
from typing import Any, Callable, Optional

import pytest
import torch
from transformers import (
    CLIPVisionConfig,
    HubertConfig,
    HubertModel,
    LlamaConfig,
    LlavaConfig,
    LlavaForConditionalGeneration,
    SiglipConfig,
    SiglipForImageClassification,
    ViTConfig,
    ViTForImageClassification,
    WhisperConfig,
    WhisperForConditionalGeneration,
)

from transformer_lens.benchmarks import adapter_coverage as coverage
from transformer_lens.benchmarks import adapter_coverage_runner as runner
from transformer_lens.benchmarks.hook_registration import (
    benchmark_forward_hooks,
    benchmark_hook_functionality,
)
from transformer_lens.benchmarks.utils import BenchmarkSeverity
from transformer_lens.model_bridge.generalized_components import BlockBridge
from transformer_lens.model_bridge.sources import build_bridge_from_module

Fault = Optional[Callable[[Any], None]]
IMAGE_TOKEN = 127
TEXT_TOKENS = torch.tensor([[1, 17, 42, 99, 7, 63, 5, 80]])
IMAGE_TOKENS = torch.tensor([[1, IMAGE_TOKEN, IMAGE_TOKEN, IMAGE_TOKEN, IMAGE_TOKEN, 17, 42, 99]])


def _build(architecture: str, model_class: Any, config: Any, fault: Fault = None) -> Any:
    """A seeded tiny bridge and the pristine HF twin it is checked against."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        hf_model = model_class(copy.deepcopy(config)).eval()
    reference = copy.deepcopy(hf_model)
    bridge = build_bridge_from_module(
        hf_model,
        architecture,
        hf_config=copy.deepcopy(hf_model.config),
        device="cpu",
        post_adapter_hook=fault,
    ).eval()
    return bridge, reference


def _vit(fault: Fault = None) -> Any:
    config = ViTConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        image_size=28,
        patch_size=14,
        num_labels=5,
    )
    return _build("ViTForImageClassification", ViTForImageClassification, config, fault)


def _siglip_classifier() -> Any:
    vision = dict(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        image_size=28,
        patch_size=14,
    )
    config = SiglipConfig(vision_config=vision, num_labels=5)
    return _build("SiglipForImageClassification", SiglipForImageClassification, config)


def _hubert(fault: Fault = None) -> Any:
    config = HubertConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        conv_dim=(16, 16),
        conv_stride=(5, 4),
        conv_kernel=(10, 8),
        num_feat_extract_layers=2,
        num_conv_pos_embeddings=16,
        num_conv_pos_embedding_groups=4,
        vocab_size=32,
    )
    return _build("HubertModel", HubertModel, config, fault)


def _whisper() -> Any:
    config = WhisperConfig(
        vocab_size=128,
        d_model=32,
        encoder_layers=2,
        decoder_layers=2,
        encoder_attention_heads=4,
        decoder_attention_heads=4,
        encoder_ffn_dim=64,
        decoder_ffn_dim=64,
        num_mel_bins=16,
        max_source_positions=30,
        max_target_positions=32,
        decoder_start_token_id=3,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        suppress_tokens=None,
        begin_suppress_tokens=None,
    )
    return _build("WhisperForConditionalGeneration", WhisperForConditionalGeneration, config)


def _llava() -> Any:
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
    return _build("LlavaForConditionalGeneration", LlavaForConditionalGeneration, config)


def _image_prompt() -> Any:
    """What a processor would build: placeholder ids in the text and the image beside it."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1)
        pixels = torch.randn(1, 3, 28, 28)
    return coverage._Prompt(
        IMAGE_TOKENS,
        True,
        {"pixel_values": pixels},
        {"pixel_values": pixels},
        kind="image",
        placeholders={"image_token_index": IMAGE_TOKEN},
    )


def _shell_blocks(adapter: Any) -> None:
    """Map the blocks and nothing inside them."""
    blocks = adapter.component_mapping["blocks"]
    adapter.component_mapping["blocks"] = BlockBridge(name=blocks.name, config=adapter.cfg)


def _unmapped_mlp(adapter: Any) -> None:
    """Leave the block's MLP out of the mapping."""
    del adapter.component_mapping["blocks"].submodules["mlp"]


def _second_norm_at_the_first_norms_path(adapter: Any) -> None:
    """Point a post-norm block's second norm at the first norm's module."""
    submodules = adapter.component_mapping["blocks"].submodules
    submodules["ln2"].name = submodules["ln1"].name


def _on_the_rebuilt_mapping(fault: Callable[[Any], None]) -> Callable[[Any], None]:
    """Apply a fault to an adapter that rebuilds its mapping once it has seen the model."""

    def apply(adapter: Any) -> None:
        build = adapter._build_component_mapping

        def faulty(*args: Any, **kwargs: Any) -> Any:
            adapter.component_mapping = build(*args, **kwargs)
            fault(adapter)
            return adapter.component_mapping

        adapter._build_component_mapping = faulty

    return apply


def _parts(report: dict[str, Any]) -> dict[str, str]:
    return {
        entry["part"]: entry["status"]
        for check in report["checks"]
        for entry in check["details"].get("blocking", [])
    }


class TestModelsWithoutText:
    def test_a_vision_model_runs_every_check_on_pixels(self) -> None:
        bridge, reference = _vit()
        report = runner.run_coverage_checks(bridge, reference_model=reference)
        assert report["inputs"] == [{"kind": "image", "shapes": {"input": [1, 3, 28, 28]}}]
        assert report["passed"] is True, report["blocking_findings"]
        assert set(_parts(report)) == {
            "forward_hooks",
            "critical_forward_hooks",
            "gated_hooks_fire",
            "hook_functionality",
            "floor",
            "logit_parity",
            "residual_sum",
            "logit_readout",
            "interventions",
        }

    def test_a_classifier_head_is_read_at_the_position_it_pools(self) -> None:
        """Its logits are one row per image, where the unembedding gives one per patch."""
        bridge, reference = _vit()
        result = coverage.benchmark_hook_consistency(bridge, reference)
        assert result.details is not None
        assert result.details["logit_readout"]["status"] == "pass"
        assert result.details["logit_readout"]["read_at"] == "the first position"

    def test_a_classifier_whose_image_size_is_in_its_vision_config_runs_on_pixels(self) -> None:
        bridge, reference = _siglip_classifier()
        report = runner.run_coverage_checks(bridge, reference_model=reference)
        assert report["inputs"] == [{"kind": "image", "shapes": {"input": [1, 3, 28, 28]}}]
        assert report["passed"] is True, report["blocking_findings"]

    def test_an_audio_model_runs_every_check_on_a_waveform(self) -> None:
        bridge, reference = _hubert()
        report = runner.run_coverage_checks(bridge, reference_model=reference)
        assert [entry["kind"] for entry in report["inputs"]] == ["audio"]
        assert report["passed"] is True, report["blocking_findings"]
        assert {"floor", "logit_parity", "interventions"} <= set(_parts(report))

    def test_an_audio_encoder_decoder_gets_its_decoder_start_from_the_config(self) -> None:
        bridge, reference = _whisper()
        (prompt,), not_built = coverage.model_inputs(bridge)
        assert not_built == []
        # Two spectrogram frames per source position, and the decoder's own start token.
        assert prompt.tokens.shape == (1, 16, 60)
        assert prompt.bridge_kwargs["decoder_input"].tolist() == [[3]]
        report = runner.run_coverage_checks(bridge, reference_model=reference)
        assert report["passed"] is True, report["blocking_findings"]
        assert {"logit_parity", "interventions"} <= set(_parts(report))

    @pytest.mark.parametrize(
        "build, fault",
        [
            (_vit, _on_the_rebuilt_mapping(_shell_blocks)),
            (_vit, _on_the_rebuilt_mapping(_unmapped_mlp)),
            (_hubert, _unmapped_mlp),
            (_hubert, _second_norm_at_the_first_norms_path),
        ],
        ids=["vision-shell", "vision-unmapped-mlp", "audio-unmapped-mlp", "audio-wrong-path"],
    )
    def test_a_fault_the_text_checks_catch_is_caught_on_pixels_and_audio(
        self, build: Callable[..., Any], fault: Callable[[Any], None]
    ) -> None:
        bridge, reference = build(fault)
        report = runner.run_coverage_checks(bridge, reference_model=reference)
        assert report["passed"] is False
        assert "residual_floor" in {finding["check"] for finding in report["blocking_findings"]}

    def test_no_input_at_all_blocks(self) -> None:
        """A model the checks cannot feed has been certified on nothing."""
        bridge, reference = _llava()
        report = runner.run_coverage_checks(bridge, reference_model=reference)
        assert report["inputs"] == []
        assert report["passed"] is False
        assert [finding["check"] for finding in report["blocking_findings"]][0] == "inputs"


class TestReusedHookBenchmarks:
    def test_they_take_the_tensor_a_model_without_text_reads(self) -> None:
        bridge, _ = _vit()
        (prompt,), _ = coverage.model_inputs(bridge)
        fired = benchmark_forward_hooks(bridge, prompt.tokens)
        ablated = benchmark_hook_functionality(bridge, prompt.tokens)
        assert fired.severity != BenchmarkSeverity.ERROR, fired.message
        assert ablated.severity == BenchmarkSeverity.INFO, ablated.message
        assert ablated.details is not None and ablated.details["effect"] > 0

    def test_they_pass_extra_forward_arguments_through(self) -> None:
        bridge, _ = _whisper()
        (prompt,), _ = coverage.model_inputs(bridge)
        without = benchmark_forward_hooks(bridge, prompt.tokens)
        result = benchmark_forward_hooks(bridge, prompt.tokens, forward_kwargs=prompt.bridge_kwargs)
        assert without.severity == BenchmarkSeverity.ERROR
        assert result.severity != BenchmarkSeverity.ERROR, result.message


class TestModelsWithTextAndAnImage:
    def test_a_missing_processor_is_reported_and_does_not_block(self) -> None:
        bridge, reference = _llava()
        report = runner.run_coverage_checks(bridge, reference, test_input=TEXT_TOKENS)
        assert [entry["kind"] for entry in report["inputs"]] == ["text"]
        assert report["inputs_not_built"] == [
            {"input": "image", "reason": "the checkpoint ships no processor"}
        ]
        assert report["passed"] is True, report["blocking_findings"]
        assert {"kind": "input_not_built", "where": "image"} in [
            {"kind": gap["kind"], "where": gap["where"]} for gap in report["gaps"]
        ]

    def test_both_inputs_run_and_the_image_parts_say_so(self, monkeypatch: Any) -> None:
        bridge, reference = _llava()
        text_only = runner.run_coverage_checks(bridge, reference, test_input=TEXT_TOKENS)
        monkeypatch.setattr(coverage, "_with_features", lambda _bridge, _kind: _image_prompt())
        report = runner.run_coverage_checks(bridge, reference, test_input=TEXT_TOKENS)
        assert [entry["kind"] for entry in report["inputs"]] == ["text", "image"]
        assert report["passed"] is True, report["blocking_findings"]
        parts, text_parts = _parts(report), _parts(text_only)
        # The text run reports what it did before; the image run adds its own parts.
        assert {part for part in parts if not part.startswith("image: ")} == set(text_parts)
        assert {part for part in parts if part.startswith("image: ")} == {
            "image: floor",
            "image: logit_parity",
            "image: residual_sum",
            "image: logit_readout",
            "image: interventions",
        }
        assert report["n_blocking_parts"] == len(text_parts) + 5

    def test_a_tower_hook_is_silent_only_when_no_input_fires_it(self) -> None:
        bridge, _ = _llava()
        on_text = coverage.benchmark_expected_hooks(bridge, TEXT_TOKENS)
        on_both = coverage.benchmark_expected_hooks(bridge, TEXT_TOKENS, [_image_prompt()])
        assert on_text.details is not None and on_both.details is not None
        assert on_both.details["fired"] > on_text.details["fired"]
        tower_output = "vision_encoder.embeddings.hook_out"
        assert tower_output in on_text.details["other_silent_hooks"]
        assert tower_output not in on_both.details["other_silent_hooks"]

    def test_the_towers_come_from_the_config_not_the_processor(self, monkeypatch: Any) -> None:
        """Gemma 4's processor knows an audio token on checkpoints with no audio tower."""
        bridge, _ = _llava()
        asked: list[str] = []
        monkeypatch.setattr(
            coverage, "_with_features", lambda _bridge, kind: asked.append(kind) or "not built"
        )
        bridge.processor = type("Processor", (), {"audio_token": "<audio>"})()
        coverage.model_inputs(bridge, TEXT_TOKENS)
        assert asked == ["image"]


class TestBuildingAnImagePrompt:
    """What the checks ask of a checkpoint's processor, with the processor stubbed out."""

    @staticmethod
    def _capture(monkeypatch: Any) -> list[Any]:
        seen: list[Any] = []

        def build(_bridge: Any, processor_kwargs: Any = None) -> Any:
            seen.append(processor_kwargs)
            return IMAGE_TOKENS, {"pixel_values": torch.zeros(1, 3, 28, 28)}, "prompt"

        monkeypatch.setattr(coverage, "_prepare_test_inputs", build)
        return seen

    @pytest.mark.parametrize("splits, asked", [(True, {"do_image_splitting": False}), (False, {})])
    def test_a_tiling_processor_is_asked_for_one_tile(
        self, monkeypatch: Any, splits: bool, asked: dict[str, bool]
    ) -> None:
        """Idefics3 tiles a small image into a prompt of a thousand tokens otherwise."""
        bridge, _ = _llava()
        seen = self._capture(monkeypatch)
        image_processor = type("ImageProcessor", (), {"do_image_splitting": splits})()
        bridge.processor = type("Processor", (), {"image_processor": image_processor})()
        prompt = coverage._with_features(bridge, "image")
        assert seen == [asked]
        assert prompt.placeholders == {"image_token_index": IMAGE_TOKEN}

    def test_an_encoder_decoder_gets_the_same_decoder_start_on_both_sides(
        self, monkeypatch: Any
    ) -> None:
        """Florence-2 reads the image prompt in its encoder and needs a decoder input too."""
        bridge, _ = _llava()
        self._capture(monkeypatch)
        bridge.processor = object()
        bridge.original_model.config.is_encoder_decoder = True
        bridge.original_model.config.decoder_start_token_id = 5
        prompt = coverage._with_features(bridge, "image")
        assert prompt.bridge_kwargs["decoder_input"].tolist() == [[5]]
        assert prompt.reference_kwargs["decoder_input_ids"].tolist() == [[5]]
        assert "decoder_input_ids" not in prompt.bridge_kwargs

    def test_ids_outside_the_embedding_table_are_reported_not_fed(self, monkeypatch: Any) -> None:
        bridge, _ = _llava()
        monkeypatch.setattr(
            coverage,
            "_prepare_test_inputs",
            lambda _bridge, _kwargs=None: (torch.tensor([[1, 4000]]), {}, "prompt"),
        )
        bridge.processor = object()
        reason = coverage._with_features(bridge, "image")
        assert reason == "the processor's token ids fall outside the checkpoint's embedding table"


class TestRefittingAnInputToAVariant:
    def test_pixels_and_other_arguments_survive_and_decoder_ids_are_folded(self) -> None:
        _, reference = _llava()
        prompt = _image_prompt()
        prompt.bridge_kwargs["decoder_input"] = torch.tensor([[1, 300]])
        refit = coverage._refit(prompt, reference)
        assert refit.bridge_kwargs["pixel_values"] is prompt.bridge_kwargs["pixel_values"]
        assert refit.bridge_kwargs["decoder_input"].tolist() == [[1, 300 % 128]]

    def test_placeholders_move_to_the_variants_ids_and_nothing_else_lands_on_them(self) -> None:
        _, reference = _llava()
        variant = copy.deepcopy(reference)
        variant.config.image_token_index = 2
        tokens = torch.tensor([[1, IMAGE_TOKEN, IMAGE_TOKEN, 2, 130, 42]])
        prompt = coverage._Prompt(
            tokens, True, {}, {}, kind="image", placeholders={"image_token_index": IMAGE_TOKEN}
        )
        refit = coverage._refit(prompt, variant).tokens[0].tolist()
        assert refit[1:3] == [2, 2]
        # 2 and 130 (folded to 2) would both read as image placeholders in the variant.
        assert 2 not in refit[3:5]
        assert (refit[0], refit[5]) == (1, 42)

    def test_pixels_are_rebuilt_at_the_variants_image_size(self) -> None:
        bridge, reference = _vit()
        (prompt,), _ = coverage.model_inputs(bridge)
        variant = copy.deepcopy(reference)
        variant.config.image_size = 42
        assert coverage._refit(prompt, variant).tokens.shape == (1, 3, 42, 42)
        assert coverage._refit(prompt, reference).tokens is prompt.tokens


def test_merging_runs_keeps_the_first_inputs_part_names_and_prefixes_the_rest() -> None:
    text = coverage._outcome("check", "ok", {}, [coverage._blocking("floor", True)])
    image = coverage._outcome("check", "", {}, [coverage._blocking("floor", False, "off")])
    merged = coverage.merge_input_runs("check", [("text", text), ("image", image)])
    assert merged.details is not None
    assert [(e["part"], e["status"]) for e in merged.details["blocking"]] == [
        ("floor", "pass"),
        ("image: floor", "fail"),
    ]
    assert merged.passed is False
    assert coverage.merge_input_runs("check", [("text", text)]) is text
