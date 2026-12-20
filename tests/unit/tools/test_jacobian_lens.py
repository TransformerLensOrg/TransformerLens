"""Unit tests for the TransformerBridge-only Jacobian lens implementation."""

import gc
import re
from dataclasses import FrozenInstanceError
from enum import IntEnum
from inspect import Parameter, signature
from types import SimpleNamespace
from typing import Any, Optional, Sequence
from weakref import ref

import numpy as np
import pytest
import torch
import torch.nn as nn

import transformer_lens.tools.analysis.jacobian_lens as jacobian_lens_module
from tests.unit.tools.conftest import (
    CORPUS,
    D_MODEL,
    D_VOCAB,
    N_LAYERS,
    SEQ_LEN,
    SKIP_FIRST,
    _lens,
    _NotABridge,
    _ToyBlock,
    _ToyBridge,
)
from transformer_lens.ActivationCache import ActivationCache
from transformer_lens.model_bridge import TransformerBridge
from transformer_lens.model_bridge.generalized_components import AltUpBlockBridge
from transformer_lens.model_bridge.supported_architectures.deepseek_v4 import (
    DeepseekV4BlockBridge,
)
from transformer_lens.tools.analysis import (
    JacobianLens,
    JSpaceDecomposition,
    get_sparse_decomposition,
    solve_coordinate_patch,
)
from transformer_lens.tools.analysis.jacobian_lens_coordinate_patch import (
    CoordinatePatch,
)
from transformer_lens.tools.analysis.jacobian_lens_decomposition import (
    JSpaceOccupancy,
    JSpaceVarianceProfile,
)
from transformer_lens.tools.analysis.logit_lens import _READOUT_TRANSFORM_COMPONENTS
from transformer_lens.utilities.activation_functions import apply_softcap
from transformer_lens.utilities.parameter_swap import temporarily_swap_parameter


class _UnsafeMetadataEnum(IntEnum):
    VALUE = 7


class _UnsafeMetadataKey(str):
    pass


def _closed_form_jacobian(model: _ToyBridge, layer: int) -> torch.Tensor:
    """Exact d h_final / d h_layer for the position-wise linear toy."""
    jacobian = torch.eye(D_MODEL)
    for index in range(layer + 1, N_LAYERS):
        block = model.blocks[index]
        assert isinstance(block, _ToyBlock)
        jacobian = (torch.eye(D_MODEL) + block.linear.weight) @ jacobian
    return jacobian


@pytest.fixture(scope="module")
def fitted_lens(toy_model: _ToyBridge) -> JacobianLens:
    return JacobianLens.fit(
        toy_model,
        ["a toy prompt", "another toy prompt"],
        corpus=CORPUS,
        dim_batch=4,
        skip_first_positions=SKIP_FIRST,
        show_progress=False,
        metadata={"run": {"seed": 0, "tags": ["unit", "bridge"]}},
    )


def test_toy_model_satisfies_raw_bridge_contract(toy_model: _ToyBridge) -> None:
    assert isinstance(toy_model, TransformerBridge)
    assert toy_model.compatibility_mode is False
    assert toy_model._weights_processed is False
    assert set(toy_model.hook_dict) == {f"blocks.{layer}.hook_out" for layer in range(N_LAYERS)}


def test_fit_rejects_model_in_training_mode() -> None:
    model = _ToyBridge()
    model.train()

    with pytest.raises(ValueError, match=r"model\.eval\(\)"):
        JacobianLens.fit(
            model,
            ["a toy prompt"],
            corpus=CORPUS,
            skip_first_positions=SKIP_FIRST,
            show_progress=False,
        )
    assert model.training is True


def test_fit_rejects_nested_submodule_in_training_mode() -> None:
    model = _ToyBridge()
    model.blocks[1].train()
    assert model.training is False

    with pytest.raises(ValueError, match=r"model\.eval\(\)"):
        JacobianLens.fit(
            model,
            ["a toy prompt"],
            corpus=CORPUS,
            skip_first_positions=SKIP_FIRST,
            show_progress=False,
        )
    assert model.training is False
    assert model.blocks[1].training is True


def test_fit_rejects_hidden_original_model_submodule_in_training_mode() -> None:
    model = _ToyBridge()
    original_model = nn.Sequential(nn.Linear(D_MODEL, D_MODEL))
    original_model.eval()
    original_model[0].train()
    model.original_model = original_model

    with pytest.raises(ValueError, match="original_model"):
        JacobianLens.fit(
            model,
            ["a toy prompt"],
            corpus=CORPUS,
            skip_first_positions=SKIP_FIRST,
            show_progress=False,
        )
    assert original_model.training is False
    assert original_model[0].training is True


def _forbid_forward(model: _ToyBridge) -> None:
    def refuse(module: nn.Module, args: Any) -> None:
        raise AssertionError("training mode must be refused before any forward pass")

    model.register_forward_pre_hook(refuse)


_PROMPT_CALLS = {
    "readout": lambda lens, model: lens.readout(model, "a toy prompt"),
    "decompose": lambda lens, model: lens.decompose(model, "a toy prompt", 0, position=-1, k=3),
    "coordinate_patch": lambda lens, model: lens.coordinate_patch(
        model, "a toy prompt", 0, 3, 5, position=-1, k=1
    ),
    "occupancy": lambda lens, model: lens.occupancy(
        model, "a toy prompt", 0, position=-1, max_atoms=3
    ),
    "fraction_of_variance": lambda lens, model: lens.fraction_of_variance(
        model, ["a toy prompt", "another toy prompt"], k=3, skip_first=0
    ),
}


@pytest.mark.parametrize("method", list(_PROMPT_CALLS))
def test_forward_running_methods_refuse_training_mode_before_any_forward(method: str) -> None:
    model = _ToyBridge()
    model.train()
    _forbid_forward(model)

    with pytest.raises(ValueError, match=r"model\.eval\(\)") as excinfo:
        _PROMPT_CALLS[method](_lens(), model)
    assert f"JacobianLens.{method}()" in str(excinfo.value)
    assert model.training is True


def test_readout_refuses_nested_submodule_in_training_mode() -> None:
    model = _ToyBridge()
    model.blocks[2].train()
    _forbid_forward(model)

    with pytest.raises(ValueError, match=r"found training mode at blocks\.2"):
        _lens().readout(model, "a toy prompt")
    assert model.training is False


_RAW_ACTIVATION_CALLS = {
    "decompose": lambda lens, model, activation: lens.decompose(model, activation, 0, k=1).support,
    "coordinate_patch": lambda lens, model, activation: lens.coordinate_patch(
        model, activation, 0, 3, 5, k=1
    ).patched,
    "occupancy": lambda lens, model, activation: lens.occupancy(
        model, activation, 0, max_atoms=3
    ).marginal_captured_variance,
}


@pytest.mark.parametrize("method", list(_RAW_ACTIVATION_CALLS))
def test_raw_activation_runs_no_forward_so_training_mode_is_accepted(method: str) -> None:
    model = _ToyBridge()
    lens = _lens()
    activation = 2.0 * lens.lens_vector_dictionary(model, 0)[3]
    expected = _RAW_ACTIVATION_CALLS[method](lens, model, activation)
    model.train()
    _forbid_forward(model)

    assert torch.equal(_RAW_ACTIVATION_CALLS[method](lens, model, activation), expected)


def test_fit_recovers_closed_form_jacobians(
    toy_model: _ToyBridge, fitted_lens: JacobianLens
) -> None:
    assert fitted_lens.source_layers == [0, 1, 2]
    assert fitted_lens.n_prompts == 2
    for layer in fitted_lens.source_layers:
        torch.testing.assert_close(
            fitted_lens.jacobians[layer],
            _closed_form_jacobian(toy_model, layer),
            atol=1e-5,
            rtol=1e-4,
        )


def test_fit_sums_only_causal_target_positions() -> None:
    model = _ToyBridge(causal_final_block=True)
    lens = JacobianLens.fit(
        model,
        ["causal mixing"],
        corpus=CORPUS,
        source_layers=[N_LAYERS - 2],
        dim_batch=4,
        skip_first_positions=SKIP_FIRST,
        show_progress=False,
    )
    n_valid_positions = SEQ_LEN - SKIP_FIRST - 1
    expected_scale = (n_valid_positions + 1) / 2
    torch.testing.assert_close(
        lens.jacobians[N_LAYERS - 2],
        expected_scale * torch.eye(D_MODEL),
        atol=1e-6,
        rtol=1e-6,
    )


def test_transport_orientation(toy_model: _ToyBridge, fitted_lens: JacobianLens) -> None:
    residual = torch.randn(3, D_MODEL)
    expected = residual @ _closed_form_jacobian(toy_model, 2).T
    torch.testing.assert_close(fitted_lens.transport(residual, 2), expected)


def test_device_jacobian_cache_is_reused_by_public_operations(
    toy_model: _ToyBridge,
) -> None:
    lens = _lens()
    assert lens._device_jacobians == {}
    lens.transport(torch.randn(2, D_MODEL), 0)
    cached = lens._device_jacobians[(0, torch.device("cpu"))]
    lens.lens_vectors(toy_model, 3, 0)
    assert lens._device_jacobians[(0, torch.device("cpu"))] is cached
    assert len(lens._device_jacobians) == 1
    lens.clear_device_cache()
    assert lens._device_jacobians == {}


def test_readout_defaults_to_topk_only(toy_model: _ToyBridge, fitted_lens: JacobianLens) -> None:
    result = fitted_lens.readout(toy_model, "a toy prompt", layers=[0, 3], top_k=3)
    assert result.lens_logits is None
    assert result.model_logits is None
    assert set(result.lens_topk_values) == {0, 3}
    assert result.lens_topk_values[0].shape == (SEQ_LEN, 3)
    assert result.lens_topk_indices[0].shape == (SEQ_LEN, 3)
    assert result.model_topk_values.shape == (SEQ_LEN, 3)
    assert result.model_topk_indices.shape == (SEQ_LEN, 3)


def test_readout_full_logits_are_opt_in_and_back_topk(
    toy_model: _ToyBridge, fitted_lens: JacobianLens
) -> None:
    result = fitted_lens.readout(
        toy_model,
        "a toy prompt",
        layers=[0, 2, N_LAYERS - 1],
        top_k=4,
        return_full_logits=True,
    )
    assert result.lens_logits is not None
    assert result.model_logits is not None
    for layer, logits in result.lens_logits.items():
        expected = logits.topk(4, dim=-1)
        torch.testing.assert_close(result.lens_topk_values[layer], expected.values)
        assert torch.equal(result.lens_topk_indices[layer], expected.indices)
    expected_model = result.model_logits.topk(4, dim=-1)
    torch.testing.assert_close(result.model_topk_values, expected_model.values)
    assert torch.equal(result.model_topk_indices, expected_model.indices)


def test_readout_final_layer_reuses_model_outputs(
    toy_model: _ToyBridge, fitted_lens: JacobianLens
) -> None:
    final_layer = N_LAYERS - 1
    result = fitted_lens.readout(
        toy_model,
        "a toy prompt",
        layers=[final_layer],
        return_full_logits=True,
    )
    assert result.lens_logits is not None
    assert result.model_logits is not None
    torch.testing.assert_close(result.lens_logits[final_layer], result.model_logits)
    torch.testing.assert_close(result.lens_topk_values[final_layer], result.model_topk_values)
    assert torch.equal(result.lens_topk_indices[final_layer], result.model_topk_indices)


def _identity_readout_logits(model: _ToyBridge) -> tuple[torch.Tensor, torch.Tensor]:
    """Identity-lens layer-0 readout logits and the raw logits of the residual they read."""
    prompt = "a toy prompt"
    result = _lens().readout(model, prompt, layers=[0], return_full_logits=True)
    assert result.lens_logits is not None
    _, cache = model.run_with_cache(model.to_tokens(prompt))
    residual = cache["blocks.0.hook_out"][0]
    return result.lens_logits[0], model.ln_final(residual) @ model.W_U + model.b_U


def test_readout_applies_softcap_before_fp32_conversion() -> None:
    model = _ToyBridge(dtype=torch.bfloat16)
    model.cfg.output_logits_soft_cap = 0.75

    actual, raw_logits = _identity_readout_logits(model)
    assert raw_logits.dtype == torch.bfloat16
    expected = (
        model.cfg.output_logits_soft_cap * torch.tanh(raw_logits / model.cfg.output_logits_soft_cap)
    ).float()
    fp32_first = model.cfg.output_logits_soft_cap * torch.tanh(
        raw_logits.float() / model.cfg.output_logits_soft_cap
    )

    torch.testing.assert_close(actual, expected)
    assert not torch.equal(actual, fp32_first)


def test_readout_applies_architecture_logit_scale_before_softcap() -> None:
    model = _ToyBridge()
    model.cfg.logit_scale = 0.125
    model.cfg.output_logits_soft_cap = 0.75
    model.adapter.apply_output_logits_transform = lambda logits: apply_softcap(
        logits * model.cfg.logit_scale, model.cfg.output_logits_soft_cap
    )

    actual, raw_logits = _identity_readout_logits(model)
    scaled_logits = raw_logits * model.cfg.logit_scale
    expected = model.cfg.output_logits_soft_cap * torch.tanh(
        scaled_logits / model.cfg.output_logits_soft_cap
    )
    wrong_order = (
        model.cfg.logit_scale
        * model.cfg.output_logits_soft_cap
        * torch.tanh(raw_logits / model.cfg.output_logits_soft_cap)
    )

    torch.testing.assert_close(actual, expected)
    assert not torch.allclose(actual, wrong_order)


def test_readout_ignores_unowned_logit_scale_config() -> None:
    model = _ToyBridge()
    model.cfg.logit_scale = "inv_sqrt_d_model"

    actual, raw_logits = _identity_readout_logits(model)

    torch.testing.assert_close(actual, raw_logits)


def test_transported_readout_matches_linear_model(
    toy_model: _ToyBridge, fitted_lens: JacobianLens
) -> None:
    result = fitted_lens.readout(
        toy_model,
        "a toy prompt",
        layers=[0, 2],
        return_full_logits=True,
    )
    assert result.lens_logits is not None
    assert result.model_logits is not None
    for layer in (0, 2):
        torch.testing.assert_close(
            result.lens_logits[layer], result.model_logits, atol=1e-3, rtol=1e-3
        )


def test_save_load_roundtrip_preserves_safe_provenance(
    tmp_path: Any, fitted_lens: JacobianLens
) -> None:
    path = str(tmp_path / "lens.pt")
    fitted_lens.save(path)
    loaded = JacobianLens.load(path)
    assert loaded.source_layers == fitted_lens.source_layers
    assert loaded.n_prompts == fitted_lens.n_prompts
    assert loaded.d_model == fitted_lens.d_model
    assert loaded.metadata == fitted_lens.metadata
    for layer in loaded.source_layers:
        torch.testing.assert_close(
            loaded.jacobians[layer], fitted_lens.jacobians[layer], atol=2e-3, rtol=2e-3
        )
        assert loaded.jacobians[layer].dtype == torch.float32


@pytest.mark.parametrize(
    "metadata",
    [
        {"numpy_scalar": np.int64(7)},
        {"enum_scalar": _UnsafeMetadataEnum.VALUE},
        {_UnsafeMetadataKey("custom_key"): 7},
        {"nested": {"values": ["safe", object()]}},
    ],
)
def test_save_rejects_metadata_that_weights_only_cannot_load(
    tmp_path: Any, metadata: dict[str, Any]
) -> None:
    lens = _lens(metadata=metadata)
    with pytest.raises((TypeError, ValueError), match="metadata"):
        lens.save(str(tmp_path / "unsafe.pt"))


def test_load_official_format_without_metadata(tmp_path: Any) -> None:
    path = str(tmp_path / "official.pt")
    torch.save(
        {
            "J": {0: torch.eye(D_MODEL, dtype=torch.float16)},
            "n_prompts": 7,
            "source_layers": [0],
            "d_model": D_MODEL,
        },
        path,
    )
    lens = JacobianLens.load(path)
    assert lens.n_prompts == 7
    assert lens.metadata == {}
    assert lens.jacobians[0].dtype == torch.float32


def test_load_checkpoint_with_zero_n_done_raises(tmp_path: Any) -> None:
    """A checkpoint with n_done=0 cannot reconstruct the Jacobian mean."""
    path = str(tmp_path / "ckpt.pt")
    torch.save(
        {
            "jacobian_sum": {0: torch.zeros(D_MODEL, D_MODEL)},
            "n_done": 0,
            "next_idx": 0,
            "source_layers": [0],
            "target_layer": N_LAYERS - 1,
            "skip_first": 0,
        },
        path,
    )
    with pytest.raises(ValueError, match="n_prompts=0"):
        JacobianLens.load(path)


def test_load_checkpoint_with_empty_jacobian_sum_raises(tmp_path: Any) -> None:
    """A checkpoint with an empty jacobian_sum cannot derive d_model."""
    path = str(tmp_path / "ckpt.pt")
    torch.save(
        {
            "jacobian_sum": {},
            "n_done": 3,
            "next_idx": 3,
            "source_layers": [],
            "target_layer": N_LAYERS - 1,
            "skip_first": 0,
        },
        path,
    )
    with pytest.raises(ValueError, match="empty jacobian_sum"):
        JacobianLens.load(path)


def test_load_checkpoint_mirrors_fit_payload_schema(tmp_path: Any) -> None:
    """Fixture uses the verbatim 6-key schema that write_checkpoint() produces.

    The reference implementation (anthropics/jacobian-lens) writes exactly:
    jacobian_sum, n_done, next_idx, source_layers, target_layer, skip_first —
    no ``d_model`` key, no nested ``metadata`` dict.

    After load():
    - n_done drives the prompt count
    - d_model is inferred from the first jacobian_sum matrix's shape
    - target_layer is harvested from the top-level payload into metadata
    - converted_from sentinel is set so merge() refuses to mix with fitted lenses
    """
    path = str(tmp_path / "fit_checkpoint.pt")
    torch.save(
        {
            "jacobian_sum": {0: torch.ones(D_MODEL, D_MODEL) * 5.0},
            "n_done": 5,
            "next_idx": 5,
            "source_layers": [0],
            "target_layer": N_LAYERS - 1,
            "skip_first": 0,
        },
        path,
    )
    lens = JacobianLens.load(path)

    # jacobian_sum / n_done = ones*5 / 5 = ones
    assert torch.allclose(lens.jacobians[0], torch.ones(D_MODEL, D_MODEL))
    assert lens.n_prompts == 5
    # d_model derived from matrix shape, not a payload key
    assert lens.d_model == D_MODEL

    # target_layer harvested from top-level payload into metadata
    assert lens.metadata["target_layer"] == N_LAYERS - 1

    # converted_from sentinel must be set so merge() refuses to mix with fitted lenses
    assert lens.metadata["converted_from"] == "jacobian_lens_checkpoint"


def test_load_checkpoint_harvests_flat_provenance_and_strips_fit_keys(
    tmp_path: Any,
) -> None:
    """Flat provenance and nested fit-reserved keys are handled correctly.

    Some checkpoint writers (e.g. alternative TL-based fitters) may include flat
    provenance keys (model_name, corpus, model_revision) at the top level and/or
    a nested metadata dict with fit-reserved fields. Verify the loader strips
    fit-reserved keys and harvests safe provenance regardless of nesting.
    """
    path = str(tmp_path / "tl_checkpoint.pt")
    torch.save(
        {
            "jacobian_sum": {0: torch.ones(D_MODEL, D_MODEL) * 5.0},
            "n_done": 5,
            "next_idx": 5,
            "source_layers": [0],
            "target_layer": N_LAYERS - 1,
            "skip_first": 0,
            # flat provenance at top level
            "model_name": "toy-bridge",
            "model_revision": "abc123def456",
            "corpus": CORPUS,
            # nested metadata with fit-reserved fields as an alternative writer might add
            "metadata": {
                "transformer_lens_fit": True,
                "transformer_lens_version": "3.7.0",
                "hook_convention": "blocks.{layer}.hook_out",
                "fit_dtype": "float32",
                "dim_batch": 8,
                "max_seq_len": 128,
                "skip_first_positions": 16,
            },
        },
        path,
    )
    lens = JacobianLens.load(path)

    # flat provenance harvested into metadata
    assert lens.metadata["model_name"] == "toy-bridge"
    assert lens.metadata["corpus"] == CORPUS

    # fit-reserved internal keys must be stripped
    assert "transformer_lens_fit" not in lens.metadata
    assert "transformer_lens_version" not in lens.metadata
    assert "hook_convention" not in lens.metadata
    assert "fit_dtype" not in lens.metadata

    # target_layer must be preserved (NOT stripped) so validate_model can check it
    assert lens.metadata["target_layer"] == N_LAYERS - 1

    # converted_from sentinel must be set
    assert lens.metadata["converted_from"] == "jacobian_lens_checkpoint"


def test_from_pretrained_uses_retry_and_forwards_hub_arguments(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    import huggingface_hub

    path = tmp_path / "lens.pt"
    _lens().save(str(path))
    calls: dict[str, Any] = {}

    def fake_download(**kwargs: Any) -> str:
        raise AssertionError(f"download must be called through retry: {kwargs}")

    def fake_retry(function: Any, **kwargs: Any) -> str:
        calls["function"] = function
        calls["kwargs"] = kwargs
        return str(path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    monkeypatch.setattr(jacobian_lens_module, "call_hf_with_retry", fake_retry)

    loaded = JacobianLens.from_pretrained(
        "example/lenses",
        filename="model/lens.pt",
        revision="0123456789abcdef",
    )

    assert calls == {
        "function": fake_download,
        "kwargs": {
            "repo_id": "example/lenses",
            "filename": "model/lens.pt",
            "revision": "0123456789abcdef",
        },
    }
    assert loaded.source_layers == _lens().source_layers


def test_merge_is_n_prompts_weighted() -> None:
    lens_a = JacobianLens({0: torch.ones(D_MODEL, D_MODEL)}, n_prompts=2, d_model=D_MODEL)
    lens_b = JacobianLens({0: 4 * torch.ones(D_MODEL, D_MODEL)}, n_prompts=6, d_model=D_MODEL)
    merged = JacobianLens.merge([lens_a, lens_b])
    assert merged.n_prompts == 8
    torch.testing.assert_close(merged.jacobians[0], torch.full((D_MODEL, D_MODEL), 3.25))


@pytest.mark.parametrize("invalid_n_prompts", [0, -1])
def test_merge_rejects_each_nonpositive_shard(invalid_n_prompts: int) -> None:
    valid = _lens(n_prompts=2)
    invalid = _lens(n_prompts=invalid_n_prompts)
    with pytest.raises(ValueError, match="positive n_prompts"):
        JacobianLens.merge([valid, invalid])


def test_merge_rejects_mismatched_or_empty_lenses() -> None:
    lens_a = _lens()
    lens_b = JacobianLens({1: torch.ones(D_MODEL, D_MODEL)}, n_prompts=1, d_model=D_MODEL)
    with pytest.raises(ValueError, match="must share"):
        JacobianLens.merge([lens_a, lens_b])
    with pytest.raises(ValueError, match="empty sequence"):
        JacobianLens.merge([])


def test_merge_rejects_mismatched_provenance() -> None:
    lens_a = _lens(metadata={"model_name": "model-a", "n_prompts": 1})
    lens_b = _lens(metadata={"model_name": "model-b", "n_prompts": 2})
    with pytest.raises(ValueError, match="provenance metadata"):
        JacobianLens.merge([lens_a, lens_b])

    matching = _lens(metadata={"model_name": "model-a", "n_prompts": 3})
    merged = JacobianLens.merge([lens_a, matching])
    assert merged.metadata == {"model_name": "model-a", "n_prompts": 2}


def test_validate_model_requires_raw_bridge(toy_model: _ToyBridge) -> None:
    assert _lens().validate_model(toy_model) is not None
    with pytest.raises(TypeError, match="TransformerBridge"):
        _lens().validate_model(_NotABridge())

    compatibility_model = _ToyBridge()
    compatibility_model.compatibility_mode = True
    with pytest.raises(ValueError, match="compatibility mode"):
        _lens().validate_model(compatibility_model)

    processed_model = _ToyBridge()
    processed_model._weights_processed = True
    with pytest.raises(ValueError, match="process_weights"):
        _lens().validate_model(processed_model)


def test_validate_model_rejects_noncausal_attention() -> None:
    model = _ToyBridge()
    model.cfg.attention_dir = "bidirectional"

    with pytest.raises(ValueError, match="requires causal attention"):
        _lens().validate_model(model)
    with pytest.raises(ValueError, match="requires causal attention"):
        JacobianLens.fit(model, ["long enough"], corpus="toy", show_progress=False)


def test_validate_model_rejects_looped_depth_hooks() -> None:
    model = _ToyBridge()
    model.cfg.total_ut_steps = 4

    with pytest.raises(ValueError, match="total_ut_steps=4"):
        _lens().validate_model(model)


def test_validate_model_rejects_non_generation_adapter() -> None:
    model = _ToyBridge()
    model.adapter.supports_generation = False

    with pytest.raises(ValueError, match="causal decoder-only"):
        _lens().validate_model(model)


def test_validate_model_rejects_unsupported_final_output_paths() -> None:
    missing_norm = _ToyBridge()
    del missing_norm.ln_final
    with pytest.raises(ValueError, match="missing.*ln_final"):
        _lens().validate_model(missing_norm)

    projected_unembed = _ToyBridge()
    projected_unembed.unembed = nn.Linear(D_MODEL - 1, D_VOCAB, bias=False)
    with pytest.raises(ValueError, match="final output projection"):
        _lens().validate_model(projected_unembed)

    projected_output = _ToyBridge()
    projected_output.add_module("project_out", nn.Identity())
    with pytest.raises(ValueError, match=r"mounts \['project_out'\]"):
        _lens().validate_model(projected_output)

    altup_model = _ToyBridge()
    altup_model.blocks[0] = AltUpBlockBridge(name="blocks.0")
    with pytest.raises(ValueError, match=r"single-stream.*blocks\.0 \(AltUpBlockBridge\)"):
        _lens().validate_model(altup_model)

    mhc_model = _ToyBridge()
    mhc_model.blocks[0] = DeepseekV4BlockBridge(name="blocks.0")
    with pytest.raises(ValueError, match=r"single-stream.*blocks\.0 \(DeepseekV4BlockBridge\)"):
        _lens().validate_model(mhc_model)


@pytest.mark.parametrize("component", _READOUT_TRANSFORM_COMPONENTS)
def test_mounted_readout_transform_is_rejected_before_fit(component: str) -> None:
    model = _ToyBridge()
    model.add_module(component, nn.Identity().eval())
    match = rf"JacobianLens .* mounts \['{component}'\]"

    with pytest.raises(ValueError, match=match):
        _lens().validate_model(model)
    with pytest.raises(ValueError, match=match):
        JacobianLens.fit(
            model,
            ["a toy prompt"],
            corpus=CORPUS,
            skip_first_positions=SKIP_FIRST,
            show_progress=False,
        )


def test_residual_runtime_shape_guard() -> None:
    with pytest.raises(ValueError, match=r"blocks.0.hook_out.*\(2, 1, 3, 6\)"):
        jacobian_lens_module._validate_residual_activation(
            torch.zeros(2, 1, 3, D_MODEL),
            d_model=D_MODEL,
            hook_name="blocks.0.hook_out",
        )
    with pytest.raises(ValueError, match=r"blocks.0.hook_out.*\(1, 3, 5\)"):
        jacobian_lens_module._validate_residual_activation(
            torch.zeros(1, 3, D_MODEL - 1),
            d_model=D_MODEL,
            hook_name="blocks.0.hook_out",
        )


def test_validate_model_rejects_wrong_shape_and_layers(toy_model: _ToyBridge) -> None:
    wrong_width = JacobianLens({0: torch.ones(3, 3)}, n_prompts=1, d_model=3)
    with pytest.raises(ValueError, match="d_model"):
        wrong_width.validate_model(toy_model)

    wrong_layer = JacobianLens(
        {N_LAYERS + 5: torch.ones(D_MODEL, D_MODEL)},
        n_prompts=1,
        d_model=D_MODEL,
    )
    with pytest.raises(ValueError, match="different model"):
        wrong_layer.validate_model(toy_model)


def test_validate_model_enforces_recorded_model_provenance() -> None:
    model = _ToyBridge()
    original_model = nn.Module()
    setattr(original_model, "config", SimpleNamespace(_commit_hash="revision-b"))
    model.__dict__["original_model"] = original_model

    with pytest.raises(ValueError, match="model 'different-model'"):
        _lens(metadata={"model_name": "different-model"}).validate_model(model)
    with pytest.raises(ValueError, match="model revision 'revision-a'"):
        _lens(metadata={"model_name": "toy-bridge", "model_revision": "revision-a"}).validate_model(
            model
        )

    matching = _lens(metadata={"model_name": "toy-bridge", "model_revision": "revision-b"})
    assert matching.validate_model(model) is matching


def test_validate_model_rejects_nonfinal_target_metadata(toy_model: _ToyBridge) -> None:
    lens = _lens(metadata={"target_layer": N_LAYERS - 2})
    with pytest.raises(ValueError, match=r"final.?layer"):
        lens.validate_model(toy_model)


def test_readout_bounds_checks(toy_model: _ToyBridge, fitted_lens: JacobianLens) -> None:
    with pytest.raises(ValueError, match="out of range"):
        fitted_lens.readout(toy_model, "a toy prompt", layers=[99], use_jacobian=False)
    with pytest.raises(ValueError, match="out of range"):
        fitted_lens.readout(toy_model, "a toy prompt", positions=[-2 * SEQ_LEN])


def test_fit_skips_short_prompts(toy_model: _ToyBridge) -> None:
    with pytest.raises(ValueError, match="too short to contribute"):
        with pytest.warns(UserWarning, match="skipping prompt"):
            JacobianLens.fit(
                toy_model,
                ["a toy prompt"],
                corpus=CORPUS,
                dim_batch=6,
                skip_first_positions=SEQ_LEN,
                show_progress=False,
            )


def test_fit_rejects_negative_skip_first_positions(toy_model: _ToyBridge) -> None:
    with pytest.raises(ValueError, match="skip_first_positions must be >= 0"):
        JacobianLens.fit(
            toy_model,
            ["a toy prompt"],
            corpus=CORPUS,
            skip_first_positions=-1,
            show_progress=False,
        )


def _forbid_fit_work(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("invalid fit options reached the transport-matrix fit")


@pytest.mark.parametrize(
    "options, message",
    [
        ({"corpus": ""}, "corpus"),
        ({"corpus": " "}, "corpus"),
        ({"source_layers": []}, "source_layers"),
        ({"source_layers": [N_LAYERS - 1]}, "target_layer"),
        ({"source_layers": [N_LAYERS]}, "out of range"),
        ({"dim_batch": 0}, "dim_batch"),
        ({"skip_first_positions": -1}, "skip_first_positions"),
    ],
)
def test_fit_rejects_invalid_options_before_fit_work(
    options: dict[str, Any], message: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(jacobian_lens_module, "_fit_transport_matrices", _forbid_fit_work)
    with pytest.raises(ValueError, match=message):
        JacobianLens.fit(_ToyBridge(), ["a toy prompt"], **{"corpus": CORPUS, **options})


@pytest.mark.parametrize(
    "state, message",
    [("compatibility", "compatibility mode"), ("processed", "process_weights")],
)
def test_fit_rejects_compatibility_or_processed_bridge(state: str, message: str) -> None:
    model = _ToyBridge()
    if state == "compatibility":
        model.compatibility_mode = True
    else:
        model._weights_processed = True
    with pytest.raises(ValueError, match=message):
        JacobianLens.fit(model, ["a toy prompt"], corpus=CORPUS, show_progress=False)


def test_fit_rejects_non_bridge() -> None:
    with pytest.raises(TypeError, match="TransformerBridge"):
        JacobianLens.fit(object(), ["a toy prompt"], corpus=CORPUS)


@pytest.mark.parametrize(
    "key",
    [
        "model_name",
        "model_revision",
        "transformer_lens_version",
        "model_system",
        "estimator",
        "processing",
        "hook_convention",
        "corpus",
        "n_prompts",
        "fit_dtype",
        "target_layer",
        "dim_batch",
        "max_seq_len",
        "skip_first_positions",
        "transformer_lens_fit",
    ],
)
def test_fit_reserves_provenance_keys_before_fit_work(
    key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(jacobian_lens_module, "_fit_transport_matrices", _forbid_fit_work)
    with pytest.raises(ValueError, match="cannot override fit provenance"):
        JacobianLens.fit(_ToyBridge(), ["a toy prompt"], corpus=CORPUS, metadata={key: None})


@pytest.mark.parametrize("value", [torch.tensor(1), {"unsafe"}, object()])
def test_fit_rejects_unsafe_user_metadata_before_fit_work(
    value: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(jacobian_lens_module, "_fit_transport_matrices", _forbid_fit_work)
    with pytest.raises(ValueError, match="metadata"):
        JacobianLens.fit(_ToyBridge(), ["a toy prompt"], corpus=CORPUS, metadata={"run": value})


def test_fit_preserves_custom_metadata_without_mutating_it() -> None:
    metadata = {"run": {"seed": 0, "tags": ["offline", "fit"]}}
    lens = JacobianLens.fit(
        _ToyBridge(),
        ["a toy prompt"],
        corpus=CORPUS,
        skip_first_positions=SKIP_FIRST,
        show_progress=False,
        metadata=metadata,
    )
    assert lens.metadata["run"] == metadata["run"]
    assert set(metadata) == {"run"}
    assert lens.metadata["n_prompts"] == lens.n_prompts == 1


def test_artifact_without_estimator_provenance_loads_as_jacobian_lens(tmp_path: Any) -> None:
    path = tmp_path / "legacy.pt"
    JacobianLens({0: torch.eye(D_MODEL)}, n_prompts=1, d_model=D_MODEL).save(str(path))

    loaded = JacobianLens.load(str(path))
    assert loaded.estimator == "jacobian_lens"
    assert loaded.metadata == {}


def _prepare_toy_fit(dtype: torch.dtype = torch.float32) -> Any:
    return jacobian_lens_module._prepare_fit(
        _ToyBridge(dtype=dtype),
        operation="JacobianLens",
        estimator="jacobian_lens",
        corpus=CORPUS,
        source_layers=[-2, -3, -2],
        dim_batch=4,
        max_seq_len=64,
        skip_first_positions=SKIP_FIRST,
        metadata=None,
    )


def test_shared_fit_preparation_resolves_immutable_options() -> None:
    options = _prepare_toy_fit()
    assert options.source_layers == (N_LAYERS - 3, N_LAYERS - 2)
    assert options.target_layer == N_LAYERS - 1
    assert options.d_model == D_MODEL
    assert options.fit_dtype == torch.float32
    assert options.corpus == CORPUS
    assert options.dim_batch == 4
    assert options.max_seq_len == 64
    assert options.skip_first_positions == SKIP_FIRST
    with pytest.raises(FrozenInstanceError):
        setattr(options, "target_layer", 0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_shared_fit_preparation_warns_without_running_half_precision_fit(
    dtype: torch.dtype,
) -> None:
    with pytest.warns(UserWarning, match="transport gradients at reduced precision") as record:
        options = _prepare_toy_fit(dtype)
    assert options.fit_dtype == dtype
    # Ignore unrelated warnings the fit preparation may emit.
    precision_warnings = [
        w for w in record if "transport gradients at reduced precision" in str(w.message)
    ]
    assert len(precision_warnings) == 1
    assert "float32 TransformerBridge" in str(precision_warnings[0].message)


def test_shared_dtype_warning_accounts_for_the_preparation_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def warn(message: str, category: Any, *, stacklevel: int) -> None:
        calls.append((message, category, stacklevel))

    monkeypatch.setattr(jacobian_lens_module.warnings, "warn", warn)
    _prepare_toy_fit(torch.bfloat16)
    assert len(calls) == 1
    assert calls[0][1:] == (UserWarning, 3)


def test_fit_signature_requires_corpus_and_has_no_target_layer() -> None:
    parameters = signature(JacobianLens.fit).parameters
    assert parameters["corpus"].default is Parameter.empty
    assert "target_layer" not in parameters


def test_fit_records_complete_provenance(fitted_lens: JacobianLens) -> None:
    metadata = fitted_lens.metadata
    assert metadata["model_name"] == "toy-bridge"
    assert metadata["model_revision"] is None
    assert metadata["corpus"] == CORPUS
    assert metadata["n_prompts"] == fitted_lens.n_prompts
    assert metadata["hook_convention"] == "blocks.{layer}.hook_out"
    assert metadata["processing"] == {
        "compatibility_mode": False,
        "weight_basis": "raw_huggingface",
    }
    assert metadata["fit_dtype"].endswith("float32")
    assert isinstance(metadata["transformer_lens_version"], str)
    assert metadata["transformer_lens_version"]


def test_fit_warns_for_low_precision_model() -> None:
    model = _ToyBridge(dtype=torch.bfloat16)
    with pytest.warns(UserWarning, match="float32"):
        lens = JacobianLens.fit(
            model,
            ["low precision"],
            corpus=CORPUS,
            source_layers=[N_LAYERS - 2],
            dim_batch=3,
            skip_first_positions=SKIP_FIRST,
            show_progress=False,
        )
    assert lens.metadata["fit_dtype"].endswith("bfloat16")


def test_lens_vectors_validates_model() -> None:
    compatibility_model = _ToyBridge()
    compatibility_model.compatibility_mode = True
    with pytest.raises(ValueError, match="compatibility mode"):
        _lens().lens_vectors(compatibility_model, 3, 0)


@pytest.mark.parametrize("tokens", [[], [-1], [D_VOCAB]])
def test_lens_vectors_rejects_empty_or_out_of_range_tokens(tokens: list[int]) -> None:
    model = _ToyBridge()
    match = "at least one token" if not tokens else "out of range"
    with pytest.raises(ValueError, match=match):
        _lens().lens_vectors(model, tokens, 0)


@pytest.mark.parametrize("token", [True, False])
def test_lens_vectors_rejects_bool_token(token: bool) -> None:
    """A bool token must not silently coerce to id 1/0 via int(token)."""
    model = _ToyBridge()
    with pytest.raises(ValueError, match="bool"):
        _lens().lens_vectors(model, [token], 0)


def _intervention_hooks(
    name: str,
    lens: JacobianLens,
    model: _ToyBridge,
    positions: list[int] | None,
) -> list[tuple[str, Any]]:
    if name == "steering":
        return lens.steering_hooks(model, 3, layers=[0], positions=positions)
    if name == "ablation":
        return lens.ablation_hooks(model, 3, layers=[0], positions=positions)
    assert name == "swap"
    return lens.swap_hooks(model, 3, 5, layers=[0], positions=positions)


def test_intervention_hooks_use_bridge_names_and_run(
    toy_model: _ToyBridge, fitted_lens: JacobianLens
) -> None:
    swap_hooks = fitted_lens.swap_hooks(toy_model, 3, 5, layers=[1, 2])
    steer_hooks = fitted_lens.steering_hooks(toy_model, 3, layers=[1], alpha=2.0)
    ablate_hooks = fitted_lens.ablation_hooks(toy_model, [3, 5], layers=[2])
    assert [name for name, _ in swap_hooks] == [
        "blocks.1.hook_out",
        "blocks.2.hook_out",
    ]
    tokens = toy_model.to_tokens("a toy prompt")
    baseline = toy_model(tokens)
    assert baseline is not None
    for hooks in (swap_hooks, steer_hooks, ablate_hooks):
        with toy_model.hooks(fwd_hooks=hooks):
            intervened = toy_model(tokens)
        assert intervened is not None
        assert intervened.shape == baseline.shape
        assert torch.isfinite(intervened).all()
        assert not torch.allclose(intervened, baseline)


def test_steering_scale_is_per_sequence_not_pooled_over_the_batch(
    toy_model: _ToyBridge, fitted_lens: JacobianLens
) -> None:
    """A prompt's steering must not depend on which other prompts share its batch."""
    layer = 1
    [(_, hook)] = fitted_lens.steering_hooks(toy_model, 3, layers=[layer], alpha=1.0)
    info = SimpleNamespace(name=f"blocks.{layer}.hook_out")
    generator = torch.Generator().manual_seed(0)
    small = torch.randn(1, SEQ_LEN, D_MODEL, generator=generator)
    large = 100 * torch.randn(1, SEQ_LEN, D_MODEL, generator=generator)

    alone = hook(small.clone(), info)
    batched = hook(torch.cat([small, large]).clone(), info)[:1]

    torch.testing.assert_close(batched, alone)


def test_steering_scale_leaves_masked_padding_out_of_the_median(
    toy_model: _ToyBridge, fitted_lens: JacobianLens
) -> None:
    """With the attention mask, a left-padded row is steered as if it ran alone."""
    layer, n_pad = 1, 4
    generator = torch.Generator().manual_seed(0)
    prompt = torch.randn(1, SEQ_LEN, D_MODEL, generator=generator)
    pads = 100 * torch.randn(1, n_pad, D_MODEL, generator=generator)
    padded = torch.cat([pads, prompt], dim=1)
    mask = torch.cat([torch.zeros(1, n_pad), torch.ones(1, SEQ_LEN)], dim=1).long()
    info = SimpleNamespace(name=f"blocks.{layer}.hook_out")

    [(_, alone_hook)] = fitted_lens.steering_hooks(toy_model, 3, layers=[layer])
    [(_, hook)] = fitted_lens.steering_hooks(toy_model, 3, layers=[layer], attention_mask=mask)
    alone = alone_hook(prompt.clone(), info)

    torch.testing.assert_close(hook(padded.clone(), info)[:, n_pad:], alone)
    assert not torch.allclose(alone_hook(padded.clone(), info)[:, n_pad:], alone)
    # Without a KV cache, generation re-runs the prompt plus the generated tokens.
    generated = torch.randn(1, 2, D_MODEL, generator=generator)
    longer = torch.cat([prompt, generated], dim=1)
    torch.testing.assert_close(
        hook(torch.cat([padded, generated], dim=1), info)[:, n_pad:],
        alone_hook(longer.clone(), info),
    )
    # A KV-cached step holds only generated tokens, none of them padding.
    torch.testing.assert_close(hook(generated.clone(), info), alone_hook(generated.clone(), info))


def test_steering_with_attention_mask_skips_rows_whose_steered_positions_are_padding(
    toy_model: _ToyBridge, fitted_lens: JacobianLens
) -> None:
    layer = 1
    mask = torch.ones(2, SEQ_LEN, dtype=torch.long)
    mask[0, :2] = 0
    [(_, hook)] = fitted_lens.steering_hooks(
        toy_model, 3, layers=[layer], positions=[0, 1], attention_mask=mask
    )
    activation = torch.randn(2, SEQ_LEN, D_MODEL)

    steered = hook(activation.clone(), SimpleNamespace(name=f"blocks.{layer}.hook_out"))

    torch.testing.assert_close(steered[0], activation[0])
    assert not torch.allclose(steered[1], activation[1])


def test_steering_rejects_an_attention_mask_for_another_batch_size(
    toy_model: _ToyBridge, fitted_lens: JacobianLens
) -> None:
    layer = 1
    mask = torch.ones(3, SEQ_LEN, dtype=torch.long)
    [(_, hook)] = fitted_lens.steering_hooks(toy_model, 3, layers=[layer], attention_mask=mask)
    with pytest.raises(ValueError, match="3 rows"):
        hook(torch.randn(2, SEQ_LEN, D_MODEL), SimpleNamespace(name=f"blocks.{layer}.hook_out"))


# Repeated tokens make the vectors rank-deficient; the basis must not gain an unrelated direction.
@pytest.mark.parametrize("tokens", [[3, 5, 7], [3, 3, 5], [3, 5, 7, 3]])
def test_ablation_hooks_remove_every_direction_of_non_orthogonal_tokens(
    toy_model: _ToyBridge, fitted_lens: JacobianLens, tokens: list[int]
) -> None:
    layer = 1
    vectors = fitted_lens.lens_vectors(toy_model, tokens, layer)
    units = vectors / vectors.norm(dim=-1, keepdim=True)
    off_diagonal = (units @ units.T)[~torch.eye(len(tokens), dtype=torch.bool)]
    assert off_diagonal.abs().max() > 0.1  # one-at-a-time removal would leave a component

    [(_, hook)] = fitted_lens.ablation_hooks(toy_model, tokens, layers=[layer])
    activation = torch.randn(2, SEQ_LEN, D_MODEL, generator=torch.Generator().manual_seed(0))
    ablated = hook(activation.clone(), SimpleNamespace(name=f"blocks.{layer}.hook_out"))

    torch.testing.assert_close(
        ablated @ vectors.T, torch.zeros(2, SEQ_LEN, len(tokens)), atol=1e-4, rtol=0
    )
    # Only the span of the vectors changes
    projector = vectors.T @ torch.linalg.pinv(vectors.T)
    torch.testing.assert_close(ablated, activation - activation @ projector, atol=1e-5, rtol=0)


@pytest.mark.parametrize("intervention", ["steering", "ablation", "swap"])
def test_intervention_negative_position_is_normalized(
    intervention: str, toy_model: _ToyBridge
) -> None:
    lens = _lens()
    tokens = toy_model.to_tokens("a toy prompt")
    _, baseline = toy_model.run_with_cache(tokens)
    hooks = _intervention_hooks(intervention, lens, toy_model, [-1])
    with toy_model.hooks(fwd_hooks=hooks):
        _, intervened = toy_model.run_with_cache(tokens)
    delta = intervened["blocks.0.hook_out"] - baseline["blocks.0.hook_out"]
    torch.testing.assert_close(delta[:, :-1], torch.zeros_like(delta[:, :-1]))
    assert delta[:, -1].abs().max() > 0


@pytest.mark.parametrize("intervention", ["steering", "ablation", "swap"])
def test_intervention_positions_are_checked_on_each_hook_call(
    intervention: str, toy_model: _ToyBridge
) -> None:
    lens = _lens()
    hooks = _intervention_hooks(intervention, lens, toy_model, [SEQ_LEN - 1])
    full_tokens = toy_model.to_tokens("a toy prompt")
    with toy_model.hooks(fwd_hooks=hooks):
        assert toy_model(full_tokens) is not None
    with pytest.raises(ValueError, match="out of range"):
        with toy_model.hooks(fwd_hooks=hooks):
            toy_model(full_tokens[:, :-1])


@pytest.mark.parametrize(
    ("intervention", "expected_transfers"),
    [("steering", 1), ("ablation", 1), ("swap", 2)],
)
def test_intervention_tensors_follow_each_activation_device(
    intervention: str,
    expected_transfers: int,
    toy_model: _ToyBridge,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[torch.device] = []
    original = jacobian_lens_module._cached_on_device

    def record_device(
        tensor: torch.Tensor,
        cache: dict[torch.device, torch.Tensor],
        device: str | torch.device,
    ) -> torch.Tensor:
        calls.append(torch.device(device))
        return original(tensor, cache, device)

    monkeypatch.setattr(jacobian_lens_module, "_cached_on_device", record_device)
    hook = _intervention_hooks(intervention, _lens(), toy_model, [-1])[0][1]
    activation = torch.randn(1, SEQ_LEN, D_MODEL)

    output = hook(activation, None)

    assert output.device == activation.device
    assert calls == [activation.device] * expected_transfers


# The toy tokenizer maps a string to its length, so " ab" spells id 3.
_SAME_ID_SPELLINGS = pytest.mark.parametrize("source", [3, " ab"], ids=["id", "string"])


@_SAME_ID_SPELLINGS
def test_swap_rejects_identical_tokens(toy_model: _ToyBridge, source: Any) -> None:
    with pytest.raises(ValueError, match="same token id; a coordinate swap would be"):
        _lens().swap_hooks(toy_model, source, 3, layers=[0])


def test_swap_warns_for_near_parallel_vectors() -> None:
    model = _ToyBridge()
    with torch.no_grad():
        source = model.unembed.weight[3]
        noise = torch.randn_like(source)
        noise -= noise.dot(source) / source.square().sum() * source
        # cosine ~= 0.99875: near enough to warn, below the hard rejection
        # threshold reserved for effectively rank-one bases.
        noise *= 0.05 * source.norm() / noise.norm()
        model.unembed.weight[5].copy_(source + noise)
    with pytest.warns(UserWarning, match="parallel|ill-conditioned|poorly conditioned"):
        hooks = _lens().swap_hooks(model, 3, 5, layers=[0])
    assert hooks[0][0] == "blocks.0.hook_out"


def test_swap_rejects_effectively_rank_one_vectors() -> None:
    model = _ToyBridge()
    with torch.no_grad():
        model.unembed.weight[5].copy_(2 * model.unembed.weight[3])

    with pytest.raises(ValueError, match="near-parallel"):
        _lens().swap_hooks(model, 3, 5, layers=[0])


def test_swap_leaves_orthogonal_complement_unchanged(
    toy_model: _ToyBridge, fitted_lens: JacobianLens
) -> None:
    layer = 2
    vectors = fitted_lens.lens_vectors(toy_model, [3, 5], layer)
    hooks = fitted_lens.swap_hooks(toy_model, 3, 5, layers=[layer])
    tokens = toy_model.to_tokens("a toy prompt")
    _, base_cache = toy_model.run_with_cache(tokens)
    with toy_model.hooks(fwd_hooks=hooks):
        _, swap_cache = toy_model.run_with_cache(tokens)
    name = f"blocks.{layer}.hook_out"
    delta = (swap_cache[name] - base_cache[name]).reshape(-1, D_MODEL)
    basis, _ = torch.linalg.qr(vectors.T)
    orthogonal_part = delta - (delta @ basis) @ basis.T
    assert orthogonal_part.abs().max().item() < 1e-4


def test_swap_clamp_holds_each_layer_at_exchanged_clean_coordinates(
    toy_model: _ToyBridge, fitted_lens: JacobianLens
) -> None:
    layers = [1, 2]
    tokens = toy_model.to_tokens("a toy prompt")
    _, clean_cache_dict = toy_model.run_with_cache(tokens)
    clean_cache = ActivationCache(clean_cache_dict, toy_model)
    hooks = fitted_lens.swap_hooks(toy_model, 3, 5, layers, clamp_to=clean_cache)

    with toy_model.hooks(fwd_hooks=hooks):
        _, clamped_cache = toy_model.run_with_cache(tokens)

    for layer in layers:
        name = f"blocks.{layer}.hook_out"
        vectors = fitted_lens.lens_vectors(toy_model, [3, 5], layer)
        pinv = torch.linalg.pinv(vectors.T)
        clean_coords = clean_cache[name].float() @ pinv.T
        clamped_coords = clamped_cache[name].float() @ pinv.T
        torch.testing.assert_close(clamped_coords, clean_coords[..., [1, 0]], atol=1e-5, rtol=1e-5)


def test_swap_clamp_accepts_plain_cache_dict(
    toy_model: _ToyBridge, fitted_lens: JacobianLens
) -> None:
    layer = 1
    tokens = toy_model.to_tokens("a toy prompt")
    _, clean_cache_dict = toy_model.run_with_cache(tokens, return_cache_object=False)
    assert isinstance(clean_cache_dict, dict)
    hooks = fitted_lens.swap_hooks(toy_model, 3, 5, [layer], clamp_to=clean_cache_dict)

    with toy_model.hooks(fwd_hooks=hooks):
        _, clamped_cache = toy_model.run_with_cache(tokens)

    name = f"blocks.{layer}.hook_out"
    vectors = fitted_lens.lens_vectors(toy_model, [3, 5], layer)
    pinv = torch.linalg.pinv(vectors.T)
    clean_coords = clean_cache_dict[name].float() @ pinv.T
    clamped_coords = clamped_cache[name].float() @ pinv.T
    torch.testing.assert_close(clamped_coords, clean_coords[..., [1, 0]], atol=1e-5, rtol=1e-5)


def test_deprecated_swap_clamp_hooks_builds_the_clamp_to_hooks(
    toy_model: _ToyBridge, fitted_lens: JacobianLens
) -> None:
    tokens = toy_model.to_tokens("a toy prompt")
    _, clean_cache = toy_model.run_with_cache(toy_model.to_tokens("another toy prompt"))
    with pytest.warns(DeprecationWarning, match=r"swap_hooks\(.*clamp_to=clean_cache\)"):
        old = fitted_lens.swap_clamp_hooks(toy_model, 3, 5, [1, 2], clean_cache, positions=[0, -1])
    new = fitted_lens.swap_hooks(toy_model, 3, 5, [1, 2], positions=[0, -1], clamp_to=clean_cache)

    with toy_model.hooks(fwd_hooks=old):
        old_logits = toy_model(tokens)
    with toy_model.hooks(fwd_hooks=new):
        new_logits = toy_model(tokens)

    assert torch.equal(old_logits, new_logits)
    assert not torch.equal(new_logits, toy_model(tokens))


def test_swap_clamp_alpha_moves_that_fraction_toward_the_clean_exchange(
    toy_model: _ToyBridge, fitted_lens: JacobianLens
) -> None:
    layer = 1
    name = f"blocks.{layer}.hook_out"
    tokens = toy_model.to_tokens("a toy prompt")
    _, clean_cache = toy_model.run_with_cache(toy_model.to_tokens("another toy prompt"))
    _, live_cache = toy_model.run_with_cache(tokens)
    hooks = fitted_lens.swap_hooks(toy_model, 3, 5, [layer], alpha=0.25, clamp_to=clean_cache)

    with toy_model.hooks(fwd_hooks=hooks):
        _, clamped_cache = toy_model.run_with_cache(tokens)

    pinv = torch.linalg.pinv(fitted_lens.lens_vectors(toy_model, [3, 5], layer).T)
    clean_coords = clean_cache[name].float() @ pinv.T
    live_coords = live_cache[name].float() @ pinv.T
    expected = live_coords + 0.25 * (clean_coords[..., [1, 0]] - live_coords)
    torch.testing.assert_close(clamped_cache[name].float() @ pinv.T, expected)


def test_swap_clamp_requires_each_clean_activation(toy_model: _ToyBridge) -> None:
    with pytest.raises(ValueError, match="clamp_to is missing"):
        _lens().swap_hooks(toy_model, 3, 5, layers=[0], clamp_to=ActivationCache({}, toy_model))


@_SAME_ID_SPELLINGS
def test_swap_clamp_rejects_identical_tokens(toy_model: _ToyBridge, source: Any) -> None:
    tokens = toy_model.to_tokens("a toy prompt")
    _, clean_cache_dict = toy_model.run_with_cache(tokens)
    clean_cache = ActivationCache(clean_cache_dict, toy_model)
    with pytest.raises(ValueError, match="same token id; a coordinate clamp would be"):
        _lens().swap_hooks(toy_model, source, 3, layers=[0], clamp_to=clean_cache)


def test_swap_clamp_warns_for_near_parallel_vectors() -> None:
    model = _ToyBridge()
    with torch.no_grad():
        source = model.unembed.weight[3]
        noise = torch.randn_like(source)
        noise -= noise.dot(source) / source.square().sum() * source
        noise *= 0.05 * source.norm() / noise.norm()
        model.unembed.weight[5].copy_(source + noise)
    tokens = model.to_tokens("a toy prompt")
    _, clean_cache_dict = model.run_with_cache(tokens)
    clean_cache = ActivationCache(clean_cache_dict, model)
    with pytest.warns(UserWarning, match="parallel|ill-conditioned|poorly conditioned"):
        hooks = _lens().swap_hooks(model, 3, 5, layers=[0], clamp_to=clean_cache)
    assert hooks[0][0] == "blocks.0.hook_out"


def test_swap_clamp_validates_clean_activation_shape(toy_model: _ToyBridge) -> None:
    tokens = toy_model.to_tokens("a toy prompt")
    _, clean_cache_dict = toy_model.run_with_cache(tokens)
    clean_cache = ActivationCache(clean_cache_dict, toy_model)
    name = "blocks.0.hook_out"
    clean_cache.cache_dict[name] = clean_cache[name][..., :-1]
    with pytest.raises(ValueError, match="d_model|shape"):
        _lens().swap_hooks(toy_model, 3, 5, layers=[0], clamp_to=clean_cache)


def test_swap_clamp_validates_clean_live_batch_shape(toy_model: _ToyBridge) -> None:
    tokens = toy_model.to_tokens("a toy prompt")
    _, clean_cache_dict = toy_model.run_with_cache(tokens)
    clean_cache = ActivationCache(clean_cache_dict, toy_model)
    name = "blocks.0.hook_out"
    clean_cache.cache_dict[name] = clean_cache[name].repeat(2, 1, 1)
    hooks = _lens().swap_hooks(toy_model, 3, 5, layers=[0], clamp_to=clean_cache)
    with pytest.raises(ValueError, match="incompatible with the live activation"):
        with toy_model.hooks(fwd_hooks=hooks):
            toy_model(tokens)


def test_swap_clamp_positions_and_orthogonal_complement(
    toy_model: _ToyBridge, fitted_lens: JacobianLens
) -> None:
    layer = 2
    name = f"blocks.{layer}.hook_out"
    positions = [1, -1]
    tokens = toy_model.to_tokens("a toy prompt")
    _, clean_cache_dict = toy_model.run_with_cache(tokens)
    clean_cache = ActivationCache(clean_cache_dict, toy_model)
    hooks = fitted_lens.swap_hooks(
        toy_model, 3, 5, layers=[layer], clamp_to=clean_cache, positions=positions
    )
    with toy_model.hooks(fwd_hooks=hooks):
        _, clamped_cache = toy_model.run_with_cache(tokens)

    normalized = [1, clean_cache[name].shape[1] - 1]
    untouched = [index for index in range(clean_cache[name].shape[1]) if index not in normalized]
    torch.testing.assert_close(clamped_cache[name][:, untouched], clean_cache[name][:, untouched])

    vectors = fitted_lens.lens_vectors(toy_model, [3, 5], layer)
    pinv = torch.linalg.pinv(vectors.T)
    clean_coords = clean_cache[name][:, normalized].float() @ pinv.T
    clamped_coords = clamped_cache[name][:, normalized].float() @ pinv.T
    torch.testing.assert_close(clamped_coords, clean_coords[..., [1, 0]], atol=1e-5, rtol=1e-5)

    delta = (clamped_cache[name][:, normalized] - clean_cache[name][:, normalized]).reshape(
        -1, D_MODEL
    )
    basis, _ = torch.linalg.qr(vectors.T)
    orthogonal_part = delta - (delta @ basis) @ basis.T
    assert orthogonal_part.abs().max().item() < 1e-4


def test_exports() -> None:
    from transformer_lens.tools import analysis

    assert analysis.JacobianLens is JacobianLens
    assert analysis.solve_coordinate_patch is solve_coordinate_patch


# ---------------------------------------------------------------------------
# Registry / from_pretrained short-name resolution tests
# ---------------------------------------------------------------------------


class TestRegistry:
    """Tests for the bundled jacobian_lens_registry.json and its resolution helpers."""

    def test_registry_is_valid_json_and_nonempty(self) -> None:
        import json
        import pathlib

        path = (
            pathlib.Path(__file__).parents[3]
            / "transformer_lens"
            / "tools"
            / "analysis"
            / "jacobian_lens_registry.json"
        )
        assert path.is_file(), f"Registry not found at {path}"
        with path.open() as fh:
            registry = json.load(fh)
        model_entries = {k: v for k, v in registry.items() if isinstance(v, dict)}
        assert len(model_entries) >= 30, "Expected at least 30 model entries"
        assert re.fullmatch(r"[0-9a-f]{40}", registry["revision"])

    def test_registry_entries_have_required_fields(self) -> None:
        import json
        import pathlib

        path = (
            pathlib.Path(__file__).parents[3]
            / "transformer_lens"
            / "tools"
            / "analysis"
            / "jacobian_lens_registry.json"
        )
        with path.open() as fh:
            registry = json.load(fh)
        for key, entry in registry.items():
            if key.startswith("_") or key == "revision":
                continue
            assert "repo_id" in entry, f"Missing repo_id in entry '{key}'"
            assert "filename" in entry, f"Missing filename in entry '{key}'"
            assert entry["filename"].endswith(
                ".pt"
            ), f"filename in '{key}' does not end with .pt: {entry['filename']}"
            assert "aliases" in entry, f"Missing aliases list in entry '{key}'"

    def test_resolve_registry_entry_by_short_name(self) -> None:
        from transformer_lens.tools.analysis.jacobian_lens import (
            _resolve_registry_entry,
        )

        result = _resolve_registry_entry("gemma-2-2b")
        assert result is not None
        repo_id, filename = result
        assert repo_id == "neuronpedia/jacobian-lens"
        assert "gemma-2-2b" in filename
        assert filename.endswith(".pt")

    def test_resolve_registry_entry_by_hf_model_id(self) -> None:
        from transformer_lens.tools.analysis.jacobian_lens import (
            _resolve_registry_entry,
        )

        result = _resolve_registry_entry("google/gemma-2-2b")
        assert result is not None
        repo_id, filename = result
        assert repo_id == "neuronpedia/jacobian-lens"
        assert "gemma-2-2b" in filename

    def test_resolve_registry_entry_unknown_returns_none(self) -> None:
        from transformer_lens.tools.analysis.jacobian_lens import (
            _resolve_registry_entry,
        )

        assert _resolve_registry_entry("not-a-real-model") is None
        assert _resolve_registry_entry("some/unknown-repo") is None
        assert _resolve_registry_entry("revision") is None

    @pytest.mark.parametrize(
        ("name", "revision", "expected"),
        [
            ("gemma-2-2b", None, "registry"),
            ("google/gemma-2-2b", None, "registry"),
            ("gemma-2-2b", "refs/pr/1", "refs/pr/1"),
            ("my-org/my-repo", None, None),
        ],
    )
    def test_from_pretrained_pins_registry_names_to_the_registry_revision(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Any,
        name: str,
        revision: Optional[str],
        expected: Optional[str],
    ) -> None:
        """Registry names load the registry's commit unless the caller pins one."""
        path = tmp_path / "lens.pt"
        _lens().save(str(path))
        calls: dict[str, Any] = {}

        def fake_retry(function: Any, **kwargs: Any) -> str:
            calls.update(kwargs)
            return str(path)

        monkeypatch.setattr(jacobian_lens_module, "call_hf_with_retry", fake_retry)
        JacobianLens.from_pretrained(name, revision=revision)

        pinned = jacobian_lens_module._load_registry()["revision"]
        assert re.fullmatch(r"[0-9a-f]{40}", pinned)
        assert calls["revision"] == (pinned if expected == "registry" else expected)

    def test_from_pretrained_resolves_short_name_via_registry(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
    ) -> None:
        """Short model name resolves to the registry's repo_id and filename."""
        import huggingface_hub

        path = tmp_path / "lens.pt"
        _lens().save(str(path))
        calls: dict[str, Any] = {}

        def fake_download(**kwargs: Any) -> str:
            raise AssertionError("Must use retry wrapper")

        def fake_retry(function: Any, **kwargs: Any) -> str:
            calls["kwargs"] = kwargs
            return str(path)

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
        monkeypatch.setattr(jacobian_lens_module, "call_hf_with_retry", fake_retry)

        JacobianLens.from_pretrained("gemma-2-2b")

        assert calls["kwargs"]["repo_id"] == "neuronpedia/jacobian-lens"
        assert "gemma-2-2b" in calls["kwargs"]["filename"]
        assert calls["kwargs"]["filename"].endswith(".pt")

    def test_from_pretrained_resolves_hf_model_id_via_registry(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
    ) -> None:
        """HF model ID alias resolves to the same artifact as the short name."""
        import huggingface_hub

        path = tmp_path / "lens.pt"
        _lens().save(str(path))

        short_calls: dict[str, Any] = {}
        alias_calls: dict[str, Any] = {}

        def make_fake_retry(store: dict[str, Any]):
            def fake_retry(function: Any, **kwargs: Any) -> str:
                store["kwargs"] = kwargs
                return str(path)

            return fake_retry

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda **kw: None)

        monkeypatch.setattr(
            jacobian_lens_module, "call_hf_with_retry", make_fake_retry(short_calls)
        )
        JacobianLens.from_pretrained("gemma-2-2b")

        monkeypatch.setattr(
            jacobian_lens_module, "call_hf_with_retry", make_fake_retry(alias_calls)
        )
        JacobianLens.from_pretrained("google/gemma-2-2b")

        assert short_calls["kwargs"]["filename"] == alias_calls["kwargs"]["filename"]
        assert short_calls["kwargs"]["repo_id"] == alias_calls["kwargs"]["repo_id"]

    def test_from_pretrained_unknown_name_falls_through_to_hub(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
    ) -> None:
        """An unrecognised name is forwarded to Hub as the repo_id (backward compat)."""
        import huggingface_hub

        path = tmp_path / "lens.pt"
        _lens().save(str(path))
        calls: dict[str, Any] = {}

        def fake_retry(function: Any, **kwargs: Any) -> str:
            calls["kwargs"] = kwargs
            return str(path)

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda **kw: None)
        monkeypatch.setattr(jacobian_lens_module, "call_hf_with_retry", fake_retry)

        custom_filename = "custom/path/lens.pt"
        JacobianLens.from_pretrained("my-org/my-repo", filename=custom_filename)

        assert calls["kwargs"]["repo_id"] == "my-org/my-repo"
        assert calls["kwargs"]["filename"] == custom_filename

    def test_from_pretrained_registry_ignores_explicit_filename_kwarg(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
    ) -> None:
        """When the registry resolves a name, the registry filename wins over the kwarg."""
        import huggingface_hub

        path = tmp_path / "lens.pt"
        _lens().save(str(path))
        calls: dict[str, Any] = {}

        def fake_retry(function: Any, **kwargs: Any) -> str:
            calls["kwargs"] = kwargs
            return str(path)

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda **kw: None)
        monkeypatch.setattr(jacobian_lens_module, "call_hf_with_retry", fake_retry)

        JacobianLens.from_pretrained("gemma-2-2b", filename="should-be-ignored.pt")

        assert calls["kwargs"]["filename"] != "should-be-ignored.pt"
        assert "gemma-2-2b" in calls["kwargs"]["filename"]

    def test_gpt2_small_alias_resolves(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
    ) -> None:
        """Both 'gpt2' and 'openai-community/gpt2' are aliases for gpt2-small."""
        import huggingface_hub

        path = tmp_path / "lens.pt"
        _lens().save(str(path))

        filenames: list[str] = []

        def fake_retry(function: Any, **kwargs: Any) -> str:
            filenames.append(kwargs["filename"])
            return str(path)

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda **kw: None)
        monkeypatch.setattr(jacobian_lens_module, "call_hf_with_retry", fake_retry)

        for name in ("gpt2-small", "gpt2", "openai-community/gpt2"):
            JacobianLens.from_pretrained(name)

        assert len(set(filenames)) == 1, "All three aliases should resolve to the same filename"
        assert filenames[0].endswith("gpt2_jacobian_lens.pt")


def test_lens_vector_dictionary_matches_lens_vectors_and_caches(toy_model: _ToyBridge) -> None:
    """The dictionary matches lens_vectors, caches unchanged weights, and can be cleared."""
    torch.manual_seed(0)
    d_model = toy_model.cfg.d_model
    layer = 1
    lens = JacobianLens({layer: torch.randn(d_model, d_model)}, n_prompts=1, d_model=d_model)
    d_vocab = toy_model.W_U.shape[1]

    dictionary = lens.lens_vector_dictionary(toy_model, layer)
    assert dictionary.shape == (d_vocab, d_model)

    all_vectors = lens.lens_vectors(toy_model, list(range(d_vocab)), layer)
    assert torch.allclose(dictionary, all_vectors, atol=1e-5)

    # cached: the same object is returned on a repeat call, and clearing releases it
    assert lens.lens_vector_dictionary(toy_model, layer) is dictionary
    lens.clear_device_cache()
    assert lens._unembedding_snapshots == {}
    assert lens.lens_vector_dictionary(toy_model, layer) is not dictionary


def test_lens_vector_dictionary_invalidates_after_in_place_weight_update() -> None:
    toy_model = _ToyBridge()
    lens = JacobianLens({1: torch.eye(D_MODEL)}, n_prompts=1, d_model=D_MODEL)
    original = lens.lens_vector_dictionary(toy_model, 1)

    with torch.no_grad():
        toy_model.unembed.weight.copy_(2 * toy_model.unembed.weight)

    updated = lens.lens_vector_dictionary(toy_model, 1)
    assert updated is not original
    torch.testing.assert_close(
        updated,
        lens.lens_vectors(toy_model, list(range(D_VOCAB)), 1),
    )


def test_lens_vector_dictionary_invalidates_after_optimizer_step() -> None:
    toy_model = _ToyBridge()
    lens = JacobianLens({1: torch.eye(D_MODEL)}, n_prompts=1, d_model=D_MODEL)
    original = lens.lens_vector_dictionary(toy_model, 1)
    optimizer = torch.optim.SGD([toy_model.unembed.weight], lr=0.1)
    toy_model.unembed.weight.grad = torch.ones_like(toy_model.unembed.weight)

    optimizer.step()

    updated = lens.lens_vector_dictionary(toy_model, 1)
    assert updated is not original
    torch.testing.assert_close(
        updated,
        lens.lens_vectors(toy_model, list(range(D_VOCAB)), 1),
    )


def test_lens_vector_dictionary_does_not_cross_model_instances() -> None:
    toy_model = _ToyBridge()
    lens = JacobianLens({1: torch.eye(D_MODEL)}, n_prompts=1, d_model=D_MODEL)
    first = lens.lens_vector_dictionary(toy_model, 1)
    other_model = _ToyBridge()
    with torch.no_grad():
        other_model.unembed.weight.add_(1)

    second = lens.lens_vector_dictionary(other_model, 1)

    assert second is not first
    torch.testing.assert_close(
        second,
        lens.lens_vectors(other_model, list(range(D_VOCAB)), 1),
    )


def test_lens_vector_dictionary_invalidates_after_parameter_replacement() -> None:
    toy_model = _ToyBridge()
    lens = JacobianLens({1: torch.eye(D_MODEL)}, n_prompts=1, d_model=D_MODEL)
    original = lens.lens_vector_dictionary(toy_model, 1)
    old_weight_ref = ref(toy_model.unembed.weight)
    shape = toy_model.unembed.weight.shape
    dtype = toy_model.unembed.weight.dtype
    device = toy_model.unembed.weight.device
    toy_model.unembed.register_parameter("weight", None)
    gc.collect()
    assert old_weight_ref() is None
    toy_model.unembed.weight = nn.Parameter(torch.empty(shape, dtype=dtype, device=device).fill_(2))

    updated = lens.lens_vector_dictionary(toy_model, 1)

    assert updated is not original
    torch.testing.assert_close(
        updated,
        lens.lens_vectors(toy_model, list(range(D_VOCAB)), 1),
    )


def test_lens_vector_dictionary_tracks_temporary_parameter_swap() -> None:
    toy_model = _ToyBridge()
    lens = JacobianLens({1: torch.eye(D_MODEL)}, n_prompts=1, d_model=D_MODEL)
    baseline = lens.lens_vector_dictionary(toy_model, 1)
    replacement = 2 * toy_model.unembed.weight.detach()

    with temporarily_swap_parameter(toy_model.unembed.weight, replacement):
        swapped = lens.lens_vector_dictionary(toy_model, 1)
        assert swapped is not baseline
        torch.testing.assert_close(
            swapped,
            lens.lens_vectors(toy_model, list(range(D_VOCAB)), 1),
        )

    restored = lens.lens_vector_dictionary(toy_model, 1)
    assert restored is not swapped
    torch.testing.assert_close(restored, baseline)


def test_unembedding_snapshot_is_shared_across_layers_and_invalidates_all() -> None:
    toy_model = _ToyBridge()
    lens = JacobianLens(
        {0: torch.eye(D_MODEL), 1: torch.eye(D_MODEL)}, n_prompts=1, d_model=D_MODEL
    )
    device = torch.device("cpu")
    first_layer_zero = lens.lens_vector_dictionary(toy_model, 0)
    first_layer_one = lens.lens_vector_dictionary(toy_model, 1)
    snapshot = lens._unembedding_snapshots[device]

    assert len(lens._unembedding_snapshots) == 1
    assert lens.lens_vector_dictionary(toy_model, 0) is first_layer_zero
    assert lens._unembedding_snapshots[device] is snapshot

    with torch.no_grad():
        toy_model.unembed.weight.data.add_(1)

    updated_layer_zero = lens.lens_vector_dictionary(toy_model, 0)

    assert updated_layer_zero is not first_layer_zero
    assert lens._unembedding_snapshots[device] is not snapshot
    assert (1, device) not in lens._dictionary_cache
    updated_layer_one = lens.lens_vector_dictionary(toy_model, 1)
    assert updated_layer_one is not first_layer_one


def test_decompose_detects_data_row_swap_without_a_version_change() -> None:
    toy_model = _ToyBridge()
    lens = JacobianLens({1: torch.eye(D_MODEL)}, n_prompts=1, d_model=D_MODEL)
    lens.lens_vector_dictionary(toy_model, 1)
    original = toy_model.unembed.weight.detach().clone()
    version = toy_model.unembed.weight._version

    try:
        toy_model.unembed.weight.data[[0, 1]] = toy_model.unembed.weight.data[[1, 0]].clone()
        assert toy_model.unembed.weight._version == version
        current_token_zero = toy_model.W_U[:, 0].detach().clone()
        result = lens.decompose(toy_model, current_token_zero, layer=1, k=1)
    finally:
        toy_model.unembed.weight.data.copy_(original)

    assert result.support.tolist() == [0]
    torch.testing.assert_close(
        result.non_j_space_component, torch.zeros(D_MODEL), atol=1e-6, rtol=0
    )


def test_lens_vector_dictionary_rejects_unfitted_layer(toy_model: _ToyBridge) -> None:
    """Requesting a layer the lens was not fitted at raises (delegated to _matrix_on)."""
    d_model = toy_model.cfg.d_model
    lens = JacobianLens({1: torch.randn(d_model, d_model)}, n_prompts=1, d_model=d_model)
    with pytest.raises(ValueError):
        lens.lens_vector_dictionary(toy_model, 0)  # layer 0 was not fitted


def test_decompose_raw_activation_returns_jspace_decomposition(
    toy_model: _ToyBridge, fitted_lens: JacobianLens
) -> None:
    """decompose on a raw activation vector runs the solver against the layer's dictionary."""
    torch.manual_seed(0)
    activation = torch.randn(toy_model.cfg.d_model)
    result = fitted_lens.decompose(toy_model, activation, layer=0, k=3)
    assert isinstance(result, JSpaceDecomposition)
    # ``k`` is an upper bound: only active atoms are returned, as a subset of the selected set.
    assert result.support.numel() <= result.selected_support.numel() <= 3
    assert set(result.support.tolist()).issubset(set(result.selected_support.tolist()))
    assert result.coordinates.numel() == result.support.numel()
    assert (result.coordinates > 0).all()
    assert result.j_space_component.shape == (toy_model.cfg.d_model,)


def test_decompose_prompt_matches_manual_activation(
    toy_model: _ToyBridge, fitted_lens: JacobianLens
) -> None:
    """decompose(prompt, position) decomposes the blocks.{layer}.hook_out activation at that
    position -- identical to fetching it manually and decomposing directly."""
    layer, position, k = 0, -1, 3
    result = fitted_lens.decompose(toy_model, "a toy prompt", layer=layer, position=position, k=k)

    tokens = toy_model.to_tokens("a toy prompt")
    hook = f"blocks.{layer}.hook_out"
    _, cache = toy_model.run_with_cache(tokens, names_filter=lambda name: name == hook)
    activation = cache[hook][0, position, :]
    dictionary = fitted_lens.lens_vector_dictionary(toy_model, layer)
    expected = get_sparse_decomposition(activation.float(), dictionary, k)

    assert torch.equal(result.support, expected.support)
    assert torch.equal(result.selected_support, expected.selected_support)
    assert torch.allclose(result.coordinates, expected.coordinates, atol=1e-5)


def test_decompose_rejects_bad_inputs(toy_model: _ToyBridge, fitted_lens: JacobianLens) -> None:
    d_model = toy_model.cfg.d_model
    # a string with no position is neither a raw activation nor a positioned prompt
    with pytest.raises(ValueError):
        fitted_lens.decompose(toy_model, "a toy prompt", layer=0, k=3)
    # raw activation of the wrong width
    with pytest.raises(ValueError):
        fitted_lens.decompose(toy_model, torch.randn(d_model + 1), layer=0, k=3)
    # a batched prompt
    with pytest.raises(ValueError):
        fitted_lens.decompose(
            toy_model, torch.zeros(2, 3, dtype=torch.long), layer=0, position=1, k=3
        )
    # a raw activation paired with a position is ambiguous
    with pytest.raises(ValueError):
        fitted_lens.decompose(toy_model, torch.randn(d_model), layer=0, position=0, k=3)


def test_decompose_passes_algorithm_through(
    toy_model: _ToyBridge, fitted_lens: JacobianLens
) -> None:
    """The wrapper forwards ``algorithm`` to the solver."""
    torch.manual_seed(0)
    activation = torch.randn(toy_model.cfg.d_model)
    result = fitted_lens.decompose(
        toy_model, activation, layer=0, k=3, algorithm="gradient_pursuit"
    )
    dictionary = fitted_lens.lens_vector_dictionary(toy_model, 0)
    expected = get_sparse_decomposition(
        activation.float(), dictionary, 3, algorithm="gradient_pursuit"
    )
    assert torch.equal(result.support, expected.support)
    assert torch.equal(result.selected_support, expected.selected_support)
    assert torch.allclose(result.coordinates, expected.coordinates, atol=1e-5)


def test_decompose_rejects_unfitted_layer(toy_model: _ToyBridge, fitted_lens: JacobianLens) -> None:
    """Decomposing at a layer the lens was not fitted at raises (the final layer is never fit)."""
    with pytest.raises(ValueError):
        fitted_lens.decompose(
            toy_model, torch.randn(toy_model.cfg.d_model), layer=N_LAYERS - 1, k=3
        )


def test_coordinate_patch_raw_activation_matches_model_free_core(
    toy_model: _ToyBridge, fitted_lens: JacobianLens
) -> None:
    layer, source_id, target_id = 0, 3, 5
    dictionary = fitted_lens.lens_vector_dictionary(toy_model, layer)
    activation = 2.0 * dictionary[source_id]

    result = fitted_lens.coordinate_patch(toy_model, activation, layer, source_id, target_id, k=1)
    expected = solve_coordinate_patch(activation, dictionary, source_id, target_id, k=1)

    assert isinstance(result, CoordinatePatch)
    assert torch.equal(result.support_after, expected.support_after)
    torch.testing.assert_close(result.coordinates_after, expected.coordinates_after)
    torch.testing.assert_close(result.patched, expected.patched)


def test_coordinate_patch_prompt_matches_manual_activation_and_reuses_decomposition(
    toy_model: _ToyBridge, fitted_lens: JacobianLens
) -> None:
    layer, position, k = 0, -1, 3
    tokens = toy_model.to_tokens("a toy prompt")
    hook = f"blocks.{layer}.hook_out"
    _, cache = toy_model.run_with_cache(tokens, names_filter=lambda name: name == hook)
    activation = cache[hook][0, position, :]
    dictionary = fitted_lens.lens_vector_dictionary(toy_model, layer)
    decomposition = get_sparse_decomposition(activation.float(), dictionary, k)
    source_id = int(decomposition.support[0])
    target_id = next(token_id for token_id in range(D_VOCAB) if token_id != source_id)

    prompt_result = fitted_lens.coordinate_patch(
        toy_model,
        "a toy prompt",
        layer,
        source_id,
        target_id,
        position=position,
        decomposition=decomposition,
    )
    raw_result = fitted_lens.coordinate_patch(
        toy_model,
        activation,
        layer,
        source_id,
        target_id,
        decomposition=decomposition,
    )

    assert torch.equal(prompt_result.support_after, raw_result.support_after)
    torch.testing.assert_close(prompt_result.coordinates_after, raw_result.coordinates_after)
    torch.testing.assert_close(prompt_result.patched, raw_result.patched)


def test_coordinate_patch_resolves_string_tokens(
    toy_model: _ToyBridge, fitted_lens: JacobianLens
) -> None:
    layer = 0
    source_token = "abc"
    target_token = "abcde"
    source_id = toy_model.to_single_token(source_token)
    dictionary = fitted_lens.lens_vector_dictionary(toy_model, layer)
    activation = dictionary[source_id].clone()

    result = fitted_lens.coordinate_patch(
        toy_model, activation, layer, source_token, target_token, k=1
    )

    assert int(result.support_after[result.source_slot]) == source_id
    assert int(result.support_after[result.target_slot]) == toy_model.to_single_token(target_token)


def test_coordinate_patch_reuses_activation_validation(
    toy_model: _ToyBridge, fitted_lens: JacobianLens
) -> None:
    with pytest.raises(ValueError, match="raw activation"):
        fitted_lens.coordinate_patch(toy_model, "a toy prompt", 0, 3, 5, k=1)
    with pytest.raises(ValueError, match="position is only valid"):
        fitted_lens.coordinate_patch(toy_model, torch.randn(D_MODEL), 0, 3, 5, position=0, k=1)


def test_coordinate_patch_rejects_unfitted_layer(
    toy_model: _ToyBridge, fitted_lens: JacobianLens
) -> None:
    """coordinate_patch shares decompose's resolution: the never-fitted final layer raises."""
    with pytest.raises(ValueError):
        fitted_lens.coordinate_patch(
            toy_model, torch.randn(toy_model.cfg.d_model), N_LAYERS - 1, 3, 5, k=1
        )


def test_coordinate_patch_swap_matches_pseudoinverse_oracle() -> None:
    """Restricted oracle: a planted two-atom positive swap matches the pseudoinverse intervention
    swap_hooks performs, ``x + V(sigma(c) - c)`` with ``c = V^+ x``. The pseudoinverse appears only
    in this test; the core never inverts a basis."""
    dictionary = torch.tensor([[1.0, 0.0, 0.0], [0.6, 0.8, 0.0]])
    activation = 2.0 * dictionary[0] + 3.0 * dictionary[1] + torch.tensor([0.0, 0.0, 4.0])

    result = solve_coordinate_patch(
        activation, dictionary, source_idx=0, target_idx=1, k=2, mode="swap"
    )
    basis = dictionary[[0, 1]].T
    coordinates = torch.linalg.pinv(basis) @ activation
    expected = activation + basis @ (coordinates[[1, 0]] - coordinates)

    torch.testing.assert_close(result.patched, expected, atol=1e-5, rtol=1e-5)


def _fit_lens_with_parallel_target(*, exact: bool) -> tuple["_ToyBridge", JacobianLens]:
    """Fit a lens on a model whose token-5 unembedding is (near-)parallel to token 3's, so the
    lens vectors for 3 and 5 collide."""
    model = _ToyBridge()
    with torch.no_grad():
        source = model.unembed.weight[3]
        if exact:
            model.unembed.weight[5].copy_(2 * source)
        else:
            noise = torch.randn_like(source)
            noise -= noise.dot(source) / source.square().sum() * source
            noise *= 0.05 * source.norm() / noise.norm()  # cosine ~= 0.99875
            model.unembed.weight[5].copy_(source + noise)
    lens = JacobianLens.fit(
        model,
        ["a toy prompt"],
        corpus=CORPUS,
        dim_batch=4,
        skip_first_positions=SKIP_FIRST,
        show_progress=False,
    )
    return model, lens


def _pin_source_atom(
    model: "_ToyBridge", lens: JacobianLens
) -> tuple[torch.Tensor, JSpaceDecomposition]:
    """A supplied decomposition that pins atom 3 active, so the near-duplicate atom 5 cannot shadow
    it during selection. ``activation = 2 * dictionary[3]`` lies exactly in that atom's span."""
    activation = 2.0 * lens.lens_vector_dictionary(model, 0)[3]
    decomposition = JSpaceDecomposition(
        support=torch.tensor([3]),
        coordinates=torch.tensor([2.0]),
        selected_support=torch.tensor([3]),
        reconstruction=activation.clone(),
        j_space_component=activation.clone(),
        non_j_space_component=torch.zeros_like(activation),
    )
    return activation, decomposition


def test_coordinate_patch_propagates_core_near_parallel_warning() -> None:
    """The wrapper adds no warning handling: the core's near-parallel warning surfaces unchanged."""
    model, lens = _fit_lens_with_parallel_target(exact=False)
    activation, decomposition = _pin_source_atom(model, lens)
    with pytest.warns(UserWarning, match="near-parallel"):
        lens.coordinate_patch(model, activation, 0, 3, 5, decomposition=decomposition)


def test_coordinate_patch_propagates_core_conditioning_warning() -> None:
    """A colinear target makes the edit basis rank deficient; that core warning must propagate."""
    model, lens = _fit_lens_with_parallel_target(exact=True)
    activation, decomposition = _pin_source_atom(model, lens)
    with pytest.warns(UserWarning, match="rank deficient"):
        lens.coordinate_patch(model, activation, 0, 3, 5, decomposition=decomposition)


def test_occupancy_on_toy_model_raw_activation(
    toy_model: _ToyBridge, fitted_lens: JacobianLens
) -> None:
    """occupancy on a raw activation returns a JSpaceOccupancy with a count in [1, max_atoms]."""
    layer = fitted_lens.source_layers[0]
    activation = torch.randn(toy_model.cfg.d_model)
    result = fitted_lens.occupancy(toy_model, activation, layer, max_atoms=5, seed=0)
    assert isinstance(result, JSpaceOccupancy)
    assert 1 <= result.occupancy <= 5
    assert result.support.numel() == 5
    assert result.marginal_captured_variance.shape == result.control_captured_variance.shape


def test_occupancy_prompt_path_runs(toy_model: _ToyBridge, fitted_lens: JacobianLens) -> None:
    """occupancy accepts a prompt plus position, running the model to fetch the activation."""
    layer = fitted_lens.source_layers[0]
    result = fitted_lens.occupancy(
        toy_model, "a toy prompt", layer, position=-1, max_atoms=5, seed=0
    )
    assert isinstance(result, JSpaceOccupancy)
    assert 1 <= result.occupancy <= 5


def test_occupancy_rejects_unfitted_layer(toy_model: _ToyBridge, fitted_lens: JacobianLens) -> None:
    """occupancy shares decompose's validation: an unfitted layer raises."""
    with pytest.raises(ValueError):
        fitted_lens.occupancy(toy_model, torch.randn(toy_model.cfg.d_model), layer=N_LAYERS - 1)


def test_fraction_of_variance_on_toy_model(
    toy_model: _ToyBridge, fitted_lens: JacobianLens
) -> None:
    """fraction_of_variance returns per-layer median and pooled ratios in [0, 1] over a corpus."""
    profile = fitted_lens.fraction_of_variance(
        toy_model, ["a toy prompt here", "another toy prompt goes here"], k=3, skip_first=0
    )
    assert isinstance(profile, JSpaceVarianceProfile)
    assert profile.layers == list(fitted_lens.source_layers)
    for layer in profile.layers:
        assert 0.0 <= profile.median[layer] <= 1.0
        assert 0.0 <= profile.pooled[layer] <= 1.0
        assert profile.per_position[layer].numel() > 0


def test_fraction_of_variance_rejects_unfitted_layer(
    toy_model: _ToyBridge, fitted_lens: JacobianLens
) -> None:
    with pytest.raises(ValueError):
        fitted_lens.fraction_of_variance(toy_model, "a toy prompt", layers=[N_LAYERS - 1])


def test_fraction_of_variance_rejects_empty_corpus(
    toy_model: _ToyBridge, fitted_lens: JacobianLens
) -> None:
    with pytest.raises(ValueError):
        fitted_lens.fraction_of_variance(toy_model, [])


@pytest.mark.parametrize(
    "tokens",
    [
        torch.zeros(4, dtype=torch.long),
        torch.zeros((2, 4), dtype=torch.long),
        torch.zeros((1, 1, 4), dtype=torch.long),
    ],
    ids=["missing-batch-dimension", "multiple-prompts", "extra-dimension"],
)
def test_fraction_of_variance_rejects_invalid_token_shape(
    toy_model: _ToyBridge, fitted_lens: JacobianLens, tokens: torch.Tensor
) -> None:
    with pytest.raises(
        ValueError,
        match=r"fraction_of_variance expects each tokenized prompt to have shape \[1, seq\]",
    ):
        fitted_lens.fraction_of_variance(toy_model, tokens, k=3, skip_first=0)


@pytest.mark.parametrize("positions", [None, [0]], ids=["default-sampling", "explicit-positions"])
def test_fraction_of_variance_rejects_negative_skip_first(
    toy_model: _ToyBridge,
    fitted_lens: JacobianLens,
    positions: Optional[Sequence[int]],
) -> None:
    with pytest.raises(ValueError, match="skip_first must be non-negative"):
        fitted_lens.fraction_of_variance(
            toy_model, "a toy prompt", k=3, skip_first=-1, positions=positions
        )


def test_fraction_of_variance_yields_nan_when_no_positions_are_sampled(
    toy_model: _ToyBridge, fitted_lens: JacobianLens
) -> None:
    """When ``skip_first`` exceeds every prompt's length no position is sampled, so each layer's
    ``median`` and ``pooled`` are NaN and ``per_position`` is empty (the documented contract)."""
    import math

    profile = fitted_lens.fraction_of_variance(toy_model, "a toy prompt", k=3, skip_first=999)
    assert profile.layers == list(fitted_lens.source_layers)
    for layer in profile.layers:
        assert math.isnan(profile.median[layer])
        assert math.isnan(profile.pooled[layer])
        assert profile.per_position[layer].numel() == 0
