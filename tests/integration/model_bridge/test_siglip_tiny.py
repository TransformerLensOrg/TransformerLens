"""Tiny from_config SigLIP tests: CI stand-in for the slow real-weights parity file."""

import copy
from functools import partial
from typing import Any

import pytest
import torch
from transformers import (
    AutoModel,
    AutoModelForImageClassification,
    SiglipConfig,
    SiglipVisionConfig,
)

from transformer_lens.model_bridge.sources import build_bridge_from_module

N_LAYERS = 2
N_HEADS = 4
VISION = dict(
    hidden_size=32,
    num_hidden_layers=N_LAYERS,
    num_attention_heads=N_HEADS,
    intermediate_size=48,
    image_size=28,
    patch_size=7,
)
NUM_PATCHES = (VISION["image_size"] // VISION["patch_size"]) ** 2


def _reference(variant: str) -> Any:
    torch.manual_seed(0)
    if variant == "classifier":
        # A text tower shaped unlike the vision tower shows a config read from the wrong one.
        text = dict(
            hidden_size=24, num_hidden_layers=3, num_attention_heads=2, intermediate_size=40
        )
        config = SiglipConfig(vision_config=VISION, text_config=text, num_labels=3)
        model = AutoModelForImageClassification.from_config(config, attn_implementation="eager")
    else:
        config = SiglipVisionConfig(vision_use_head=variant == "tower", **VISION)
        model = AutoModel.from_config(config, attn_implementation="eager")
    # HF initializes biases to zero and norm weights to one, which would hide a misplaced hook.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("bias"):
                param.uniform_(-0.5, 0.5)
            elif "norm" in name:
                param.uniform_(0.5, 1.5)
    return model.eval()


def _bridge(reference: Any) -> Any:
    return build_bridge_from_module(
        copy.deepcopy(reference),
        type(reference).__name__,
        hf_config=copy.deepcopy(reference.config),
        tokenizer=None,
        dtype=torch.float32,
        device="cpu",
    )


@pytest.fixture(scope="module", params=["classifier", "tower", "tower_without_head"])
def reference(request):
    return _reference(request.param)


@pytest.fixture(scope="module", params=["native", "interpolated"])
def inputs(request):
    if request.param == "native":
        return {
            "pixel_values": torch.randn(2, 3, 28, 28, generator=torch.Generator().manual_seed(1))
        }
    # 35x42 is off the 28x28 grid the position table was trained for.
    pixel_values = torch.randn(2, 3, 35, 42, generator=torch.Generator().manual_seed(2))
    return {"pixel_values": pixel_values, "interpolate_pos_encoding": True}


@pytest.fixture(scope="module")
def run(reference, inputs):
    pixel_values, kwargs = inputs["pixel_values"], dict(inputs)
    del kwargs["pixel_values"]
    with torch.no_grad():
        return _bridge(reference).run_with_cache(pixel_values, **kwargs)


def _record(seen: dict, name: str, _module: Any, args: tuple, kwargs: dict, output: Any) -> None:
    seen[name] = (args[0] if args else kwargs["hidden_states"], output)


def _hf_tensors(reference: Any, inputs: dict) -> dict[str, torch.Tensor]:
    """What each bridge hook should hold, read from forward hooks on the HF modules."""
    tower = getattr(reference, "vision_model", reference)
    modules = {"embed": tower.embeddings, "ln_final": tower.post_layernorm}
    if hasattr(reference, "classifier"):
        modules["unembed"] = reference.classifier
    elif getattr(tower, "head", None) is not None:
        modules["pooler"] = tower.head
    for i, layer in enumerate(tower.encoder.layers):
        attn, mlp = layer.self_attn, layer.mlp
        modules.update(
            {
                f"blocks.{i}": layer,
                f"blocks.{i}.ln1": layer.layer_norm1,
                f"blocks.{i}.attn": attn,
                f"blocks.{i}.attn.q": attn.q_proj,
                f"blocks.{i}.attn.k": attn.k_proj,
                f"blocks.{i}.attn.v": attn.v_proj,
                f"blocks.{i}.attn.o": attn.out_proj,
                f"blocks.{i}.ln2": layer.layer_norm2,
                f"blocks.{i}.mlp": mlp,
                f"blocks.{i}.mlp.in": mlp.fc1,
                f"blocks.{i}.mlp.out": mlp.fc2,
            }
        )
    seen: dict = {}
    handles = [
        module.register_forward_hook(partial(_record, seen, name), with_kwargs=True)
        for name, module in modules.items()
    ]
    with torch.no_grad():
        reference(**inputs)
    for handle in handles:
        handle.remove()

    expected = {}
    for name, (hook_in, output) in seen.items():
        expected[f"{name}.hook_in"] = hook_in
        expected[f"{name}.hook_out"] = output[0] if isinstance(output, tuple) else output
    for name, module in modules.items():
        if isinstance(module, torch.nn.LayerNorm):
            x, out = seen[name][0], expected[f"{name}.hook_out"]
            expected[f"{name}.hook_normalized"] = (out - module.bias) / module.weight
            var = x.var(-1, unbiased=False, keepdim=True)
            expected[f"{name}.hook_scale"] = (var + module.eps).sqrt()

    n_heads = tower.encoder.layers[0].self_attn.num_heads

    def heads(t: torch.Tensor) -> torch.Tensor:
        return t.reshape(*t.shape[:-1], n_heads, -1)

    for i in range(len(tower.encoder.layers)):
        b = f"blocks.{i}"
        for p in "qkv":
            expected[f"{b}.attn.{p}.hook_out"] = heads(expected[f"{b}.attn.{p}.hook_out"])
            expected[f"{b}.attn.hook_{p}"] = expected[f"{b}.attn.{p}.hook_out"]
        expected[f"{b}.attn.o.hook_in"] = heads(expected[f"{b}.attn.o.hook_in"])
        expected[f"{b}.attn.hook_z"] = expected[f"{b}.attn.o.hook_in"]
        expected[f"{b}.attn.hook_pattern"] = seen[f"{b}.attn"][1][1]
        q, k = expected[f"{b}.attn.hook_q"], expected[f"{b}.attn.hook_k"]
        scores = torch.einsum("bqhd,bkhd->bhqk", q, k) * q.shape[-1] ** -0.5
        expected[f"{b}.attn.hook_attn_scores"] = scores
        expected[f"{b}.hook_resid_pre"] = expected[f"{b}.hook_in"]
        expected[f"{b}.hook_resid_mid"] = expected[f"{b}.ln2.hook_in"]
        expected[f"{b}.hook_resid_post"] = expected[f"{b}.hook_out"]
        expected[f"{b}.hook_attn_out"] = expected[f"{b}.attn.hook_out"]
        expected[f"{b}.hook_mlp_out"] = expected[f"{b}.mlp.hook_out"]
        expected[f"{b}.mlp.hook_pre"] = expected[f"{b}.mlp.in.hook_out"]
        expected[f"{b}.mlp.hook_post"] = expected[f"{b}.mlp.out.hook_in"]
    expected["hook_embed"] = expected["embed.hook_out"]
    if "unembed.hook_out" in expected:
        expected["hook_unembed"] = expected["unembed.hook_out"]
    return expected


@pytest.fixture(scope="module")
def classifier():
    return _bridge(_reference("classifier"))


class TestSiglipTinyBridgeCreation:
    def test_classifier_config_describes_the_vision_tower(self, classifier):
        cfg = classifier.cfg
        assert (cfg.d_model, cfg.n_heads, cfg.d_head, cfg.n_layers, cfg.d_mlp) == (32, 4, 8, 2, 48)
        assert (cfg.n_ctx, cfg.d_vocab) == (NUM_PATCHES, -1)


class TestSiglipTinyForwardEquivalence:
    def test_forward_matches_hf(self, reference, inputs, run):
        out, _ = run
        with torch.no_grad():
            hf_out = reference(**inputs)
        expected = hf_out.logits if hasattr(reference, "classifier") else hf_out.last_hidden_state
        torch.testing.assert_close(out, expected)


class TestSiglipTinyHFDelegation:
    def test_bridges_are_installed_in_the_hf_modules(self, classifier):
        tower = classifier.original_model.vision_model
        assert classifier.embed is tower.embeddings
        assert classifier.blocks[0].attn.o is tower.encoder.layers[0].self_attn.out_proj
        assert classifier.ln_final is tower.post_layernorm


class TestSiglipTinyHookShapes:
    def test_every_hook_holds_the_tensor_of_the_hf_module_it_names(self, reference, inputs, run):
        _, cache = run
        expected = _hf_tensors(reference, inputs)
        assert set(cache) == set(expected)
        for name in sorted(expected):
            torch.testing.assert_close(cache[name], expected[name], msg=name)


class TestSiglipTinyMeanPooling:
    def test_classifier_reads_the_mean_of_the_final_residual(self, classifier):
        pixel_values = torch.randn(2, 3, 35, 42, generator=torch.Generator().manual_seed(3))
        with torch.no_grad():
            _, cache = classifier.run_with_cache(pixel_values, interpolate_pos_encoding=True)
        torch.testing.assert_close(cache["unembed.hook_in"], cache["ln_final.hook_out"].mean(dim=1))
