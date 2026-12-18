"""Integration tests for the ViT / DeiT architecture adapter.

Modeled on tests/integration/model_bridge/test_mamba_adapter.py — verifies
wrap-don't-reimplement behavior against real HF checkpoints:
- Forward pass matches HF (bridge substitutes hooked submodules into the real
  HF model and calls its real forward — see bridge.py's `is_visual_model`
  branch, which does `output = self.original_model(**kwargs)`)
- Submodule hooks fire with expected shapes (embed, attn q/k/v/o, mlp in/out,
  ln_final, unembed/classifier)
- DeiT's distillation token is invisible to the adapter (sequence length
  differs from ViT's by one extra token, entirely inside VisionEmbeddingsBridge)
- Bare ViTModel (no classifier) return-value shape via return_type="logits"
- DeiTForImageClassificationWithTeacher: both heads hooked and matching HF, and
  fold_ln folding ln_final into both of them
- prepare_model() doesn't assume a `.encoder` wrapper exists on the HF model
  (transformers now puts blocks directly on `<prefix>.layers`)

Four checkpoints, matching the ones already sanity-checked manually (added
facebook/deit-small-patch16-224 as a real DeiTForImageClassification load —
previously declared as MODEL_DEIT_CLASSIFIER but never actually used):
- google/vit-base-patch16-224          (ViTForImageClassification, prefix "vit.")
- google/vit-base-patch16-224-in21k    (bare ViTModel, no prefix, no classifier)
- facebook/deit-small-patch16-224      (DeiTForImageClassification, prefix "deit.")
- facebook/deit-small-distilled-patch16-224 (bare DeiTModel, distillation token;
  and as DeiTForImageClassificationWithTeacher, the class its config names)

NOTE ON RUNNING THESE: they download real weights from HuggingFace (a few
hundred MB total) — same cost class as the existing Mamba/SmolLM3 integration
tests, no special marker needed, but expect the first run to be slow. The
newer TestDeiTWithTeacherBridge is marked slow, as tests/AGENTS.md asks for
non-cached checkpoints; TestDeiTWithTeacherTiny covers the same in CI.
"""

import copy
from types import SimpleNamespace

import pytest
import torch
from transformers import (
    DeiTConfig,
    DeiTForImageClassification,
    DeiTForImageClassificationWithTeacher,
    DeiTModel,
    ViTForImageClassification,
    ViTModel,
)

from transformer_lens.model_bridge.bridge import TransformerBridge
from transformer_lens.model_bridge.generalized_components.vision_classifier_head import (
    VisionClassifierHeadBridge,
)
from transformer_lens.model_bridge.sources import build_bridge_from_module

MODEL_VIT_CLASSIFIER = "google/vit-base-patch16-224"
MODEL_VIT_BARE = "google/vit-base-patch16-224-in21k"
MODEL_DEIT_CLASSIFIER = "facebook/deit-small-patch16-224"


def _pixel_values(batch: int = 1, image_size: int = 224) -> torch.Tensor:
    return torch.randn(batch, 3, image_size, image_size)


# ---------------------------------------------------------------------------
# ViTForImageClassification (the "normal" case)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def vit_bridge():
    # Explicitly load the classification model to bypass boot_transformers auto-loader logic
    hf_model = ViTForImageClassification.from_pretrained(MODEL_VIT_CLASSIFIER)
    return TransformerBridge.boot_transformers(
        MODEL_VIT_CLASSIFIER, hf_model=hf_model, device="cpu"
    )


class TestViTClassifierBridgeCreation:
    def test_block_count(self, vit_bridge):
        assert len(vit_bridge.blocks) == vit_bridge.original_model.config.num_hidden_layers

    def test_config_flags(self, vit_bridge):
        assert vit_bridge.cfg.normalization_type == "LN"
        assert vit_bridge.cfg.positional_embedding_type == "standard"
        assert vit_bridge.cfg.is_visual_model is True
        assert vit_bridge.cfg.gated_mlp is False
        assert vit_bridge.cfg.attn_only is False

    def test_has_core_components(self, vit_bridge):
        assert hasattr(vit_bridge, "embed")
        assert hasattr(vit_bridge, "blocks")
        assert hasattr(vit_bridge, "ln_final")
        assert hasattr(vit_bridge, "unembed")

    def test_unembed_is_vision_classifier_head(self, vit_bridge):
        assert isinstance(vit_bridge.unembed, VisionClassifierHeadBridge)

    def test_d_model_matches_hf_config(self, vit_bridge):
        assert vit_bridge.cfg.d_model == vit_bridge.original_model.config.hidden_size

    def test_n_heads_matches_hf_config(self, vit_bridge):
        assert vit_bridge.cfg.n_heads == vit_bridge.original_model.config.num_attention_heads

    def test_blocks_point_at_flat_layers_attribute(self, vit_bridge):
        """Current transformers has no ViTEncoder wrapper any more — blocks
        live directly on `vit.layers`, not `vit.encoder.layer`."""
        assert vit_bridge.adapter.component_mapping["blocks"].name == "vit.layers"

    def test_n_ctx_matches_real_patch_grid(self, vit_bridge):
        """Regression check for the previously-broken n_ctx propagation: for
        google/vit-base-patch16-224 (224px image, patch16 -> 14x14 patches),
        cfg.n_ctx should be patches + CLS token = 197, not the generic
        HF-config-fallback default of 2048."""
        assert vit_bridge.cfg.n_ctx == 197


class TestViTClassifierForwardPass:
    def test_forward_returns_correct_shape(self, vit_bridge):
        pixel_values = _pixel_values()
        with torch.no_grad():
            output = vit_bridge(pixel_values)
        num_labels = vit_bridge.original_model.config.num_labels
        assert output.shape == (1, num_labels)
        assert not torch.isnan(output).any()

    def test_forward_matches_hf(self, vit_bridge):
        """Wrap-don't-reimplement: bridge substitutes hooked submodules into the
        real HF model and calls its real forward, so this should match HF very
        tightly (mamba's equivalent test asserts bit-exact; using a tight atol
        here to be safe against BLAS/backend-dependent float noise across
        machines rather than assuming bit-exactness untested)."""
        pixel_values = _pixel_values()
        hf_model = vit_bridge.original_model
        with torch.no_grad():
            bridge_out = vit_bridge(pixel_values)
            hf_out = hf_model(pixel_values).logits
        max_diff = (bridge_out - hf_out).abs().max().item()
        assert max_diff < 1e-4, f"Bridge vs HF max diff = {max_diff}"

    def test_batch_of_images(self, vit_bridge):
        pixel_values = _pixel_values(batch=3)
        with torch.no_grad():
            output = vit_bridge(pixel_values)
        assert output.shape[0] == 3


class TestViTClassifierHookCoverage:
    @pytest.fixture(scope="class")
    def cache(self, vit_bridge):
        pixel_values = _pixel_values()
        with torch.no_grad():
            _, cache = vit_bridge.run_with_cache(pixel_values)
        return cache

    def test_embed_hooks_fire(self, cache, vit_bridge):
        assert "embed.hook_in" in cache
        assert "embed.hook_out" in cache
        assert cache["embed.hook_in"].shape == (1, 3, 224, 224)
        seq_len = cache["embed.hook_out"].shape[1]
        d_model = vit_bridge.cfg.d_model
        assert cache["embed.hook_out"].shape == (1, seq_len, d_model)
        # ViT: CLS + patches, no distillation token (contrast with DeiT below).
        assert seq_len == 1 + (224 // 16) ** 2

    def test_block_submodule_hooks_fire(self, cache, vit_bridge):
        n_layers = vit_bridge.cfg.n_layers
        for i in [0, n_layers - 1]:
            for submod in ("q", "k", "v", "o"):
                assert f"blocks.{i}.attn.{submod}.hook_in" in cache
                assert f"blocks.{i}.attn.{submod}.hook_out" in cache
            assert f"blocks.{i}.mlp.in.hook_out" in cache
            assert f"blocks.{i}.mlp.out.hook_out" in cache

    def test_mlp_hook_aliases_resolve(self, cache):
        """hook_mlp_in/out are redirected via hook_alias_overrides in vit.py."""
        assert torch.equal(cache["blocks.0.hook_mlp_in"], cache["blocks.0.mlp.in.hook_in"])
        assert torch.equal(cache["blocks.0.hook_mlp_out"], cache["blocks.0.mlp.out.hook_out"])

    def test_ln_final_hook_fires(self, cache):
        assert "ln_final.hook_normalized" in cache

    def test_unembed_hooks_fire_with_pooled_shape(self, cache, vit_bridge):
        """VisionClassifierHeadBridge only ever sees the pooled (batch, hidden)
        CLS-token tensor — HF's ViTForImageClassification.forward() does the
        `sequence_output[:, 0, :]` slicing itself before calling self.classifier,
        and that real forward path is what's running here."""
        d_model = vit_bridge.cfg.d_model
        num_labels = vit_bridge.original_model.config.num_labels
        assert cache["unembed.hook_in"].shape == (1, d_model)
        assert cache["unembed.hook_out"].shape == (1, num_labels)


# ---------------------------------------------------------------------------
# Bare ViTModel (no classifier) — google/vit-base-patch16-224-in21k
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def vit_bare_bridge():
    # Explicitly load the bare model
    hf_model = ViTModel.from_pretrained(MODEL_VIT_BARE)
    return TransformerBridge.boot_transformers(MODEL_VIT_BARE, hf_model=hf_model, device="cpu")


class TestViTBareModel:
    def test_no_unembed_component(self, vit_bare_bridge):
        assert "unembed" not in vit_bare_bridge.adapter.component_mapping

    def test_blocks_point_at_flat_layers_attribute_no_prefix(self, vit_bare_bridge):
        assert vit_bare_bridge.adapter.component_mapping["blocks"].name == "layers"

    def test_forward_does_not_crash(self, vit_bare_bridge):
        pixel_values = _pixel_values()
        with torch.no_grad():
            vit_bare_bridge(pixel_values)  # must not raise

    def test_forward_returns_last_hidden_state_tensor(self, vit_bare_bridge):
        """
        For a bare ViTModel, HF's own forward returns BaseModelOutputWithPooling,
        which has no `.logits` and is not a tuple subclass. bridge.py's forward()
        now falls back to `output.last_hidden_state` in that case, so
        return_type="logits" (the default) returns a plain tensor instead of the
        raw HF output object. This mirrors the choice made for bare text encoders
        that hit the same code path.
        """
        pixel_values = _pixel_values()
        hf_model = vit_bare_bridge.original_model
        with torch.no_grad():
            output = vit_bare_bridge(pixel_values)
            hf_out = hf_model(pixel_values).last_hidden_state
        assert isinstance(output, torch.Tensor)
        assert output.shape == hf_out.shape
        assert torch.allclose(output, hf_out, atol=1e-4)


# ---------------------------------------------------------------------------
# DeiTForImageClassification — distillation token must stay invisible
# Previously MODEL_DEIT_CLASSIFIER was declared but never used, and the only
# DeiT fixture (deit_bridge, below) loaded a bare DeiTModel — so the
# "deit."-prefix + real classifier-head path had no coverage. This fixture
# and test class close that gap with a real DeiTForImageClassification load.
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def deit_classifier_bridge():
    hf_model = DeiTForImageClassification.from_pretrained(MODEL_DEIT_CLASSIFIER)
    return TransformerBridge.boot_transformers(
        MODEL_DEIT_CLASSIFIER, hf_model=hf_model, device="cpu"
    )


class TestDeiTClassifierBridge:
    def test_prefix_is_deit_for_classifier_model(self, deit_classifier_bridge):
        assert deit_classifier_bridge.adapter.component_mapping["blocks"].name == "deit.layers"

    def test_unembed_is_vision_classifier_head(self, deit_classifier_bridge):
        assert isinstance(deit_classifier_bridge.unembed, VisionClassifierHeadBridge)

    def test_n_ctx_matches_real_patch_grid(self, deit_classifier_bridge):
        assert deit_classifier_bridge.cfg.n_ctx == 197

    def test_forward_matches_hf(self, deit_classifier_bridge):
        pixel_values = _pixel_values()
        hf_model = deit_classifier_bridge.original_model
        with torch.no_grad():
            bridge_out = deit_classifier_bridge(pixel_values)
            hf_out = hf_model(pixel_values).logits
        max_diff = (bridge_out - hf_out).abs().max().item()
        assert max_diff < 1e-4, f"Bridge vs HF max diff = {max_diff}"

    def test_forward_returns_correct_shape(self, deit_classifier_bridge):
        pixel_values = _pixel_values()
        with torch.no_grad():
            output = deit_classifier_bridge(pixel_values)
        num_labels = deit_classifier_bridge.original_model.config.num_labels
        assert output.shape == (1, num_labels)


# ---------------------------------------------------------------------------
# DeiT (bare model) — distillation token must stay invisible
# ---------------------------------------------------------------------------
# 1. Use the distilled checkpoint to actually test distillation token logic
MODEL_DEIT_DISTILLED = "facebook/deit-small-distilled-patch16-224"


@pytest.fixture(scope="module")
def deit_bridge():
    # 2. Load the bare Hugging Face model manually: the checkpoint's config names
    # DeiTForImageClassificationWithTeacher, which is tested below.
    hf_model = DeiTModel.from_pretrained(MODEL_DEIT_DISTILLED)
    hf_model.config.architectures = ["DeiTModel"]

    # 3. Pass the instantiated HF model to boot_transformers.
    # boot_transformers accepts an already-instantiated hf_model.
    return TransformerBridge.boot_transformers(
        MODEL_DEIT_DISTILLED, hf_model=hf_model, device="cpu"
    )


class TestDeiTBridge:
    def test_prefix_is_empty_for_bare_model(self, deit_bridge):
        # Because we loaded a bare DeiTModel, the components are at the root.
        # Your prepare_model should assign prefix="" (not "deit.")
        assert deit_bridge.adapter.component_mapping["embed"].name == "embeddings"

    def test_forward_matches_hf(self, deit_bridge):
        pixel_values = _pixel_values()
        hf_model = deit_bridge.original_model

        with torch.no_grad():
            bridge_out = deit_bridge(pixel_values)
            # Bare models return a BaseModelOutput object with last_hidden_state
            hf_out = hf_model(pixel_values).last_hidden_state

        # Account for your adapter returning the raw HF object for bare models
        # (as you documented in TestViTBareModel)
        if not isinstance(bridge_out, torch.Tensor):
            bridge_out = bridge_out.last_hidden_state

        max_diff = (bridge_out - hf_out).abs().max().item()
        assert max_diff < 1e-4, f"Bridge vs HF max diff = {max_diff}"

    def test_sequence_length_includes_distillation_token(self, deit_bridge):
        """DeiT embeddings prepend CLS *and* distillation tokens (vs. ViT's CLS
        only) — invisible to the adapter per vision_embeddings.py's docstring,
        but it should still show up in the actual hidden-state shape, one token
        longer than the equivalent ViT sequence length."""
        pixel_values = _pixel_values()
        with torch.no_grad():
            _, cache = deit_bridge.run_with_cache(pixel_values)

        seq_len = cache["embed.hook_out"].shape[1]
        num_patches = (224 // 16) ** 2

        assert seq_len == num_patches + 2  # CLS + distillation + patches


# ---------------------------------------------------------------------------
# DeiTForImageClassificationWithTeacher — CLS-token and distillation-token heads,
# averaged by HF's forward
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def deit_teacher_bridge():
    return TransformerBridge.boot_transformers(MODEL_DEIT_DISTILLED, device="cpu")


@pytest.mark.slow
class TestDeiTWithTeacherBridge:
    def test_boot_from_the_checkpoint_name_maps_both_heads(self, deit_teacher_bridge):
        mapping = deit_teacher_bridge.adapter.component_mapping
        assert mapping["blocks"].name == "deit.layers"
        assert mapping["unembed"].name == "cls_classifier"
        assert mapping["distillation_unembed"].name == "distillation_classifier"

    def test_forward_matches_hf(self, deit_teacher_bridge):
        pixel_values = _pixel_values(batch=2)
        hf_model = deit_teacher_bridge.original_model
        with torch.no_grad():
            bridge_out = deit_teacher_bridge(pixel_values)
            hf_out = hf_model(pixel_values).logits
        max_diff = (bridge_out - hf_out).abs().max().item()
        assert max_diff < 1e-4, f"Bridge vs HF max diff = {max_diff}"

    def test_head_hooks_hold_each_head(self, deit_teacher_bridge):
        pixel_values = _pixel_values(batch=2)
        with torch.no_grad():
            hf_out = deit_teacher_bridge.original_model(pixel_values)
            _, cache = deit_teacher_bridge.run_with_cache(pixel_values)
        final = cache["ln_final.hook_out"]
        torch.testing.assert_close(cache["unembed.hook_in"], final[:, 0])
        torch.testing.assert_close(cache["distillation_unembed.hook_in"], final[:, 1])
        torch.testing.assert_close(cache["unembed.hook_out"], hf_out.cls_logits)
        torch.testing.assert_close(
            cache["distillation_unembed.hook_out"], hf_out.distillation_logits
        )


def _tiny_deit_with_teacher() -> DeiTForImageClassificationWithTeacher:
    torch.manual_seed(0)
    config = DeiTConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=48,
        image_size=32,
        patch_size=8,
        num_labels=5,
    )
    model = DeiTForImageClassificationWithTeacher(config)
    model.config._attn_implementation = "eager"
    # HF initializes norm weights to one and biases to zero, which would hide a missed fold.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "layernorm" in name and name.endswith("weight"):
                param.uniform_(0.5, 1.5)
            elif name.endswith("bias"):
                param.uniform_(-0.5, 0.5)
    return model.eval()


def _tiny_bridge(model: DeiTForImageClassificationWithTeacher) -> TransformerBridge:
    return build_bridge_from_module(
        copy.deepcopy(model),
        "DeiTForImageClassificationWithTeacher",
        hf_config=copy.deepcopy(model.config),
        tokenizer=None,
        dtype=torch.float32,
        device="cpu",
    )


class TestDeiTWithTeacherTiny:
    """Random-weight from_config model: no download, so it runs in CI."""

    @pytest.mark.parametrize(
        "size,kwargs",
        [((32, 32), {}), ((40, 48), {"interpolate_pos_encoding": True})],
        ids=["native", "interpolated"],
    )
    def test_logits_and_heads_match_hf(self, size, kwargs):
        model = _tiny_deit_with_teacher()
        pixel_values = torch.randn(2, 3, *size, generator=torch.Generator().manual_seed(1))
        with torch.no_grad():
            hf_out = model(pixel_values, **kwargs)
            logits, cache = _tiny_bridge(model).run_with_cache(pixel_values, **kwargs)
        torch.testing.assert_close(logits, hf_out.logits)
        torch.testing.assert_close(cache["unembed.hook_out"], hf_out.cls_logits)
        torch.testing.assert_close(
            cache["distillation_unembed.hook_out"], hf_out.distillation_logits
        )
        torch.testing.assert_close(cache["unembed.hook_in"], cache["ln_final.hook_out"][:, 0])
        torch.testing.assert_close(
            cache["distillation_unembed.hook_in"], cache["ln_final.hook_out"][:, 1]
        )

    def test_fold_ln_reaches_both_heads(self):
        """center_writing_weights stays off: vision embeddings have no embed.weight (#2122)."""
        model = _tiny_deit_with_teacher()
        bridge = _tiny_bridge(model)
        bridge.process_weights(center_writing_weights=False)
        pixel_values = torch.randn(2, 3, 32, 32, generator=torch.Generator().manual_seed(1))
        with torch.no_grad():
            hf_out = model(pixel_values)
            logits, cache = bridge.run_with_cache(pixel_values)

        def centered(t: torch.Tensor) -> torch.Tensor:
            return t - t.mean(dim=-1, keepdim=True)

        # center_unembed shifts each head's logits, and so their average, by a per-row constant.
        torch.testing.assert_close(centered(logits), centered(hf_out.logits))
        torch.testing.assert_close(centered(cache["unembed.hook_out"]), centered(hf_out.cls_logits))
        torch.testing.assert_close(
            centered(cache["distillation_unembed.hook_out"]), centered(hf_out.distillation_logits)
        )

    def test_center_unembed_centers_both_heads(self):
        model = _tiny_deit_with_teacher()
        bridge = _tiny_bridge(model)
        bridge.process_weights(center_writing_weights=False)
        pixel_values = torch.randn(2, 3, 32, 32, generator=torch.Generator().manual_seed(1))
        with torch.no_grad():
            hf_logits = model(pixel_values).logits
            logits, cache = bridge.run_with_cache(pixel_values)
        for name in ("unembed.hook_out", "distillation_unembed.hook_out"):
            assert cache[name].mean(dim=-1).abs().max() < 1e-6, name
        assert logits.mean(dim=-1).abs().max() < 1e-6
        torch.testing.assert_close(logits.softmax(dim=-1), hf_logits.softmax(dim=-1))


# ---------------------------------------------------------------------------
# Regression test: prepare_model() must not assume `.encoder` exists.
# ---------------------------------------------------------------------------


class TestPrepareModelDoesNotAssumeEncoderWrapper:
    def test_minimal_bare_model_stub_does_not_crash(self):
        """Reproduces the AttributeError seen after upgrading transformers:
        'types.SimpleNamespace' object has no attribute 'encoder'.

        A stub with none of vit/deit/classifier/cls_classifier/
        distillation_classifier set should be treated like a bare, no-prefix
        model — prepare_model() must not reach for `hf_model.encoder.layer`
        (that wrapper module no longer exists in current transformers; blocks
        live directly on `<prefix>.layers`).
        """
        from transformer_lens.model_bridge.supported_architectures.vit import (
            ViTArchitectureAdapter,
        )

        hf_model = SimpleNamespace()

        adapter = ViTArchitectureAdapter.__new__(ViTArchitectureAdapter)
        adapter.cfg = None

        ViTArchitectureAdapter.prepare_model(adapter, hf_model)  # must not raise

        assert adapter.component_mapping["blocks"].name == "layers"
        assert "unembed" not in adapter.component_mapping
