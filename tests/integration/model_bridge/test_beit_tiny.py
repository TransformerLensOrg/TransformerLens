"""Tiny from_config BEiT tests: CI stand-in for the slow real-weights parity file."""

import copy
from functools import partial
from typing import Any

import pytest
import torch
from transformers import BeitConfig, BeitForImageClassification

from transformer_lens.benchmarks.component_benchmark import benchmark_all_components
from transformer_lens.model_bridge.sources import build_bridge_from_module

N_LAYERS = 2
ATOL = 1e-5

VARIANTS = {
    "relative_bias": dict(use_relative_position_bias=True),
    "shared_relative_bias": dict(use_shared_relative_position_bias=True),
    # DiT checkpoints: absolute positions, no relative bias.
    "absolute_positions": dict(use_absolute_position_embeddings=True),
    "cls_pooling": dict(use_relative_position_bias=True, use_mean_pooling=False),
}


@pytest.fixture(scope="module", params=list(VARIANTS))
def reference(request):
    config = BeitConfig(
        hidden_size=32,
        num_hidden_layers=N_LAYERS,
        num_attention_heads=4,
        intermediate_size=48,
        image_size=32,
        patch_size=8,
        num_labels=3,
        layer_scale_init_value=0.1,
        **VARIANTS[request.param],
    )
    torch.manual_seed(0)
    model = BeitForImageClassification(config).eval()
    model.config._attn_implementation = "eager"
    # HF initializes biases and bias tables to zero and each layer scale to a constant,
    # which would hide a misplaced hook or fold.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith(("lambda_1", "lambda_2", "bias", "bias_table", "position_embeddings")):
                param.uniform_(-0.5, 0.5)
    return model


def _bridge(reference):
    return build_bridge_from_module(
        copy.deepcopy(reference),
        "BeitForImageClassification",
        hf_config=copy.deepcopy(reference.config),
        tokenizer=None,
        dtype=torch.float32,
        device="cpu",
    )


@pytest.fixture(scope="module")
def bridge(reference):
    return _bridge(reference)


@pytest.fixture(scope="module", params=[(32, 32), (40, 48)], ids=["native", "interpolated"])
def inputs(request):
    height, width = request.param
    pixel_values = torch.randn(2, 3, height, width, generator=torch.Generator().manual_seed(1))
    return pixel_values, {"interpolate_pos_encoding": request.param != (32, 32)}


@pytest.fixture(scope="module")
def run(bridge, inputs):
    pixel_values, kwargs = inputs
    with torch.no_grad():
        return bridge.run_with_cache(pixel_values, **kwargs)


def _record(seen: dict, name: str, _module: Any, args: tuple, kwargs: dict, output: Any) -> None:
    hook_in = args[0] if args else kwargs.get("hidden_states", kwargs.get("pixel_values"))
    seen[name] = (hook_in, output)


def _bias_modules(model: Any) -> dict:
    """The relative position bias modules, by the name of the bridge component on each."""
    beit = model.beit
    modules = {
        f"blocks.{i}.rel_pos_bias": layer.relative_position_bias
        for i, layer in enumerate(beit.layers)
        if layer.relative_position_bias is not None
    }
    if beit.shared_position_bias is not None:
        modules["rel_pos_bias"] = beit.shared_position_bias
    return modules


def _hf_tensors(reference: Any, pixel_values: torch.Tensor, kwargs: dict) -> dict:
    """What each bridge hook should hold, read from forward hooks on the unfolded HF model."""
    beit = reference.beit
    mean_pooling = beit.pooler.layernorm is not None
    modules = {
        "embed": beit.embeddings,
        "ln_final": beit.pooler.layernorm if mean_pooling else beit.layernorm,
        "unembed": reference.classifier,
    }
    for i, layer in enumerate(beit.layers):
        attn, mlp = layer.attention, layer.mlp
        modules.update(
            {
                f"blocks.{i}": layer,
                f"blocks.{i}.ln1": layer.layernorm_before,
                f"blocks.{i}.attn": attn,
                f"blocks.{i}.attn.q": attn.q_proj,
                f"blocks.{i}.attn.k": attn.k_proj,
                f"blocks.{i}.attn.v": attn.v_proj,
                f"blocks.{i}.attn.o": attn.o_proj,
                f"blocks.{i}.ln2": layer.layernorm_after,
                f"blocks.{i}.mlp": mlp,
                f"blocks.{i}.mlp.in": mlp.fc1,
                f"blocks.{i}.mlp.out": mlp.fc2,
            }
        )
    modules.update(_bias_modules(reference))
    seen: dict = {}
    handles = [
        module.register_forward_hook(partial(_record, seen, name), with_kwargs=True)
        for name, module in modules.items()
    ]
    with torch.no_grad():
        reference(pixel_values=pixel_values, **kwargs)
    for handle in handles:
        handle.remove()

    expected = {}
    for name, (hook_in, output) in seen.items():
        # A bias module's first argument is the patch grid, not a tensor, so its hook_in
        # never fires and the cache has none.
        if isinstance(hook_in, torch.Tensor):
            expected[f"{name}.hook_in"] = hook_in
        # BeitAttention returns (output, weights).
        expected[f"{name}.hook_out"] = output[0] if name.endswith(".attn") else output
    for name, module in modules.items():
        if isinstance(module, torch.nn.LayerNorm):
            x, out = seen[name][0], expected[f"{name}.hook_out"]
            expected[f"{name}.hook_normalized"] = (out - module.bias) / module.weight
            var = x.var(-1, unbiased=False, keepdim=True)
            expected[f"{name}.hook_scale"] = (var + module.eps).sqrt()

    n_heads = reference.config.num_attention_heads

    def heads(t: torch.Tensor) -> torch.Tensor:
        return t.reshape(*t.shape[:-1], n_heads, -1)

    for i, layer in enumerate(beit.layers):
        b = f"blocks.{i}"
        # BeitLayer scales these outputs before adding them to the residual stream.
        for name in (f"{b}.attn.hook_out", f"{b}.attn.o.hook_out"):
            expected[name] = layer.lambda_1 * expected[name]
        for name in (f"{b}.mlp.hook_out", f"{b}.mlp.out.hook_out"):
            expected[name] = layer.lambda_2 * expected[name]
        for p in "qkv":
            expected[f"{b}.attn.{p}.hook_out"] = heads(expected[f"{b}.attn.{p}.hook_out"])
            expected[f"{b}.attn.hook_{p}"] = expected[f"{b}.attn.{p}.hook_out"]
        expected[f"{b}.attn.o.hook_in"] = heads(expected[f"{b}.attn.o.hook_in"])
        expected[f"{b}.attn.hook_z"] = expected[f"{b}.attn.o.hook_in"]
        expected[f"{b}.attn.hook_pattern"] = seen[f"{b}.attn"][1][1]
        expected[f"{b}.hook_resid_pre"] = expected[f"{b}.hook_in"]
        expected[f"{b}.hook_resid_mid"] = expected[f"{b}.ln2.hook_in"]
        expected[f"{b}.hook_resid_post"] = expected[f"{b}.hook_out"]
        expected[f"{b}.hook_attn_out"] = expected[f"{b}.attn.hook_out"]
        expected[f"{b}.hook_mlp_in"] = expected[f"{b}.mlp.hook_in"]
        expected[f"{b}.hook_mlp_out"] = expected[f"{b}.mlp.hook_out"]
        expected[f"{b}.mlp.hook_pre"] = expected[f"{b}.mlp.in.hook_out"]
        expected[f"{b}.mlp.hook_post"] = expected[f"{b}.mlp.out.hook_in"]
    expected["hook_embed"] = expected["embed.hook_out"]
    expected["hook_unembed"] = expected["unembed.hook_out"]
    return expected


class TestBeitTinyBridgeCreation:
    def test_n_ctx_counts_the_cls_token_and_patches(self, reference, bridge):
        assert bridge.cfg.n_ctx == reference.beit.embeddings.patch_embeddings.num_patches + 1


class TestBeitTinyForwardEquivalence:
    def test_logits_match_hf(self, reference, inputs, run):
        pixel_values, kwargs = inputs
        with torch.no_grad():
            expected = reference(pixel_values=pixel_values, **kwargs).logits
        torch.testing.assert_close(run[0], expected, rtol=0, atol=ATOL)

    def test_residual_stream_matches_hf_hidden_states(self, reference, inputs, run):
        pixel_values, kwargs = inputs
        with torch.no_grad():
            hidden = reference(pixel_values=pixel_values, output_hidden_states=True, **kwargs)
        _, cache = run
        for i in range(N_LAYERS):
            torch.testing.assert_close(
                cache[f"blocks.{i}.hook_resid_pre"], hidden.hidden_states[i], rtol=0, atol=ATOL
            )
            torch.testing.assert_close(
                cache[f"blocks.{i}.hook_resid_post"], hidden.hidden_states[i + 1], rtol=0, atol=ATOL
            )

    def test_fold_ln_keeps_logits(self, reference, inputs):
        pixel_values, kwargs = inputs
        bridge = _bridge(reference)
        # fold_ln alone keeps the logits exactly; center_unembed shifts each image's logits
        # by a constant (TestBeitTinyCompatibilityMode runs the default processing).
        bridge.process_weights(
            center_writing_weights=False, fold_value_biases=False, center_unembed=False
        )
        with torch.no_grad():
            expected = reference(pixel_values=pixel_values, **kwargs).logits
            torch.testing.assert_close(bridge(pixel_values, **kwargs), expected, rtol=0, atol=ATOL)


class TestBeitTinyHFDelegation:
    def test_bridges_are_installed_in_the_hf_modules(self, bridge):
        beit = bridge.original_model.beit
        assert bridge.embed is beit.embeddings
        # prepare_model() folds the layer scale into these two in place.
        assert bridge.blocks[0].attn.o is beit.layers[0].attention.o_proj
        assert bridge.blocks[0].mlp.out is beit.layers[0].mlp.fc2
        # The bias bridges replace HF's modules, so their hooks reach the attention scores.
        if beit.layers[0].relative_position_bias is not None:
            assert bridge.blocks[0].rel_pos_bias is beit.layers[0].relative_position_bias
        if beit.shared_position_bias is not None:
            assert bridge.rel_pos_bias is beit.shared_position_bias


class TestBeitTinyHookShapes:
    def test_every_hook_holds_the_tensor_of_the_hf_module_it_names(self, reference, inputs, run):
        pixel_values, kwargs = inputs
        _, cache = run
        expected = _hf_tensors(reference, pixel_values, kwargs)
        # AttentionBridge fires hook_attn_scores on HF's post-softmax weights, as for ViT.
        hooks = {name for name in cache if not name.endswith("hook_attn_scores")}
        assert hooks == set(expected)
        for name in sorted(hooks):
            torch.testing.assert_close(cache[name], expected[name], rtol=0, atol=ATOL, msg=name)


class TestBeitTinyComponentBenchmark:
    def test_component_benchmark_passes(self, reference):
        """As in verify_models, where one component that cannot run fails the model."""
        bridge = _bridge(reference)
        hf_model = copy.deepcopy(reference)
        bridge.adapter.prepare_model(hf_model)
        result = benchmark_all_components(bridge, hf_model)
        assert result.passed, result.message


class TestBeitTinyLayerScale:
    def test_residual_stream_is_the_sum_of_hooked_writes(self, run):
        _, cache = run
        for i in range(N_LAYERS):
            resid_mid = cache[f"blocks.{i}.hook_resid_pre"] + cache[f"blocks.{i}.hook_attn_out"]
            torch.testing.assert_close(cache[f"blocks.{i}.hook_resid_mid"], resid_mid)
            resid_post = resid_mid + cache[f"blocks.{i}.hook_mlp_out"]
            torch.testing.assert_close(cache[f"blocks.{i}.hook_resid_post"], resid_post)


class TestBeitTinyRelativePositionBias:
    def test_hook_pattern_includes_relative_position_bias(self, reference, inputs, run):
        pixel_values, kwargs = inputs
        with torch.no_grad():
            attentions = reference(
                pixel_values=pixel_values, output_attentions=True, **kwargs
            ).attentions
        _, cache = run
        for i in range(N_LAYERS):
            torch.testing.assert_close(
                cache[f"blocks.{i}.attn.hook_pattern"], attentions[i], rtol=0, atol=ATOL
            )

    def test_bias_hooks_hold_the_bias_hf_adds_to_the_scores(self, reference, bridge, inputs, run):
        pixel_values, kwargs = inputs
        _, cache = run
        names = {f"{name}.hook_out" for name in _bias_modules(reference)}
        # Absolute positions (DiT) have no bias, so no bias hook.
        assert {name for name in cache if "rel_pos_bias" in name} == names
        # Each bias module has a hook_in too, which never fires: its input is the patch grid.
        assert {f"{name}.hook_in" for name in _bias_modules(reference)} <= set(bridge.hook_dict)
        expected = _hf_tensors(reference, pixel_values, kwargs)
        n_pos = cache["hook_embed"].shape[1]
        for name in names:
            assert cache[name].shape == (1, reference.config.num_attention_heads, n_pos, n_pos)
            torch.testing.assert_close(cache[name], expected[name], rtol=0, atol=ATOL)

    def test_zeroing_the_bias_hook_is_zeroing_the_bias_table(self, reference, bridge, inputs, run):
        pixel_values, kwargs = inputs
        biases = _bias_modules(reference)
        if not biases:
            # Absolute positions (DiT): no bias, so no bias hook.
            assert not any("rel_pos_bias" in name for name in bridge.hook_dict)
            return
        name = next(iter(biases))  # blocks.0.rel_pos_bias, or the shared rel_pos_bias
        ablated = copy.deepcopy(reference)
        with torch.no_grad():
            _bias_modules(ablated)[name].relative_position_bias_table.zero_()
            expected = ablated(pixel_values=pixel_values, **kwargs).logits
            logits = bridge.run_with_hooks(
                pixel_values,
                fwd_hooks=[(f"{name}.hook_out", lambda bias, hook: torch.zeros_like(bias))],
                **kwargs,
            )
        torch.testing.assert_close(logits, expected, rtol=0, atol=ATOL)
        assert not torch.allclose(logits, run[0], rtol=0, atol=ATOL)


class TestBeitTinyMeanPooling:
    def test_classifier_reads_ln_final(self, run):
        _, cache = run
        resid = cache[f"blocks.{N_LAYERS - 1}.hook_resid_post"]
        normalized = cache["ln_final.hook_out"]
        if normalized.ndim == 2:
            # Mean pooling: the final norm reads the mean of the patch tokens.
            torch.testing.assert_close(cache["ln_final.hook_in"], resid[:, 1:].mean(1))
        else:
            torch.testing.assert_close(cache["ln_final.hook_in"], resid)
            normalized = normalized[:, 0]
        torch.testing.assert_close(cache["unembed.hook_in"], normalized)


# A 32x32 image has 16 patch tokens after the CLS token.
POS_SLICES = {"all": None, "patches": (1, 17), "list": [0, 2], "last": -1}


@pytest.fixture(scope="module", params=[1, 2, 3], ids=lambda n: f"batch{n}")
def batch_cache(bridge, request):
    pixel_values = torch.randn(request.param, 3, 32, 32, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        return bridge.run_with_cache(pixel_values)[1]


def _at_positions(x: torch.Tensor, pos_slice: Any) -> torch.Tensor:
    """x at the positions that pos_slice selects on axis 1."""
    if pos_slice is None:
        return x
    return x[:, slice(*pos_slice) if isinstance(pos_slice, tuple) else pos_slice]


def _final_scale(cache: Any, pos_slice: Any) -> torch.Tensor:
    """ln_final's cached scale at the positions of a stack sliced with pos_slice."""
    scale = cache["ln_final.hook_scale"]
    if scale.ndim == 3:
        # CLS pooling: the final norm runs at every position.
        return _at_positions(scale, pos_slice)
    # Mean pooling: one scale per image, for every position.
    return scale if isinstance(pos_slice, int) else scale[:, None]


class TestBeitTinyApplyLn:
    @pytest.mark.parametrize("pos_slice", list(POS_SLICES.values()), ids=list(POS_SLICES))
    def test_decompose_resid_divides_by_each_images_final_scale(self, batch_cache, pos_slice):
        stack = batch_cache.decompose_resid(pos_slice=pos_slice)
        expected = (stack - stack.mean(-1, keepdim=True)) / _final_scale(batch_cache, pos_slice)
        actual = batch_cache.decompose_resid(apply_ln=True, pos_slice=pos_slice)
        torch.testing.assert_close(actual, expected)

    @pytest.mark.parametrize("pos_slice", list(POS_SLICES.values()), ids=list(POS_SLICES))
    def test_accumulated_resid_divides_by_each_images_final_scale(self, batch_cache, pos_slice):
        # accumulated_resid(apply_ln=True) recomputes the final norm per component instead.
        stack = batch_cache.accumulated_resid(pos_slice=pos_slice)
        expected = (stack - stack.mean(-1, keepdim=True)) / _final_scale(batch_cache, pos_slice)
        actual = batch_cache.apply_ln_to_stack(stack, pos_slice=pos_slice)
        torch.testing.assert_close(actual, expected)

    @pytest.mark.parametrize("pos_slice", list(POS_SLICES.values()), ids=list(POS_SLICES))
    def test_projected_neuron_rows_use_each_images_final_scale(self, batch_cache, pos_slice):
        # With a projection the neuron rows divide by the cached scale outside apply_ln_to_stack.
        directions = torch.randn(32, 3, generator=torch.Generator().manual_seed(3))
        stack = batch_cache.get_full_resid_decomposition(apply_ln=True, pos_slice=pos_slice)
        projected = batch_cache.get_full_resid_decomposition(
            apply_ln=True, pos_slice=pos_slice, project_output_onto=directions
        )
        torch.testing.assert_close(projected, stack @ directions)

    def test_decomposition_sums_to_what_ln_final_normalizes(self, batch_cache):
        total = batch_cache.decompose_resid(apply_ln=True).sum(0)
        normalized = batch_cache["ln_final.hook_normalized"]
        if normalized.ndim == 2:
            # Mean pooling: ln_final normalizes the mean of the patch positions.
            total = total[:, 1:].mean(1)
        torch.testing.assert_close(total, normalized)

    @pytest.mark.parametrize("batch_slice", [None, -1, [0]], ids=["all", "last", "list"])
    @pytest.mark.parametrize("rows", [1, 2, 3])
    def test_pooled_stack_divides_by_each_images_final_scale(self, batch_cache, rows, batch_slice):
        """A stack pooled like ln_final's input, also when it has as many rows as images."""
        stack, scale = batch_cache.accumulated_resid(), batch_cache["ln_final.hook_scale"]
        normalized = batch_cache["ln_final.hook_normalized"]
        if scale.ndim == 3:
            # CLS pooling: the position is chosen after the final norm.
            pooled, pos_slice = stack[:, :, 0], 0
            scale, normalized = scale[:, 0], normalized[:, 0]
        else:
            pooled, pos_slice = stack[:, :, 1:].mean(2), None
        assert len(pooled) == 3
        pooled = pooled[-rows:]
        images = slice(None) if batch_slice is None else batch_slice
        expected = ((pooled - pooled.mean(-1, keepdim=True)) / scale)[:, images]
        actual = batch_cache.apply_ln_to_stack(pooled, pos_slice=pos_slice, batch_slice=batch_slice)
        torch.testing.assert_close(actual, expected)
        # The last row is the residual stream that ln_final itself normalizes.
        torch.testing.assert_close(actual[-1], normalized[images])

    @pytest.mark.parametrize("mlp_input", [False, True], ids=["ln1", "ln2"])
    @pytest.mark.parametrize("pos_slice", list(POS_SLICES.values()), ids=list(POS_SLICES))
    def test_block_norm_divides_each_position_by_its_own_scale(
        self, reference, batch_cache, mlp_input, pos_slice
    ):
        # Block norms run before pooling, so their scale keeps its position axis.
        layer = N_LAYERS - 1
        block = reference.beit.layers[layer]
        eps = (block.layernorm_after if mlp_input else block.layernorm_before).eps
        resid = batch_cache[f"blocks.{layer}.hook_resid_{'mid' if mlp_input else 'pre'}"]
        x = _at_positions(resid, pos_slice)
        scale = (x.var(-1, unbiased=False, keepdim=True) + eps).sqrt()
        stack = batch_cache.decompose_resid(layer=layer, mlp_input=mlp_input, pos_slice=pos_slice)
        actual = batch_cache.decompose_resid(
            layer=layer, mlp_input=mlp_input, apply_ln=True, pos_slice=pos_slice
        )
        torch.testing.assert_close(actual, (stack - stack.mean(-1, keepdim=True)) / scale)
        torch.testing.assert_close(actual.sum(0), (x - x.mean(-1, keepdim=True)) / scale)

    @pytest.mark.parametrize("pos_slice", list(POS_SLICES.values()), ids=list(POS_SLICES))
    def test_remove_batch_dim_matches_the_batched_result(self, bridge, pos_slice):
        pixel_values = torch.randn(1, 3, 32, 32, generator=torch.Generator().manual_seed(2))
        with torch.no_grad():
            _, batched = bridge.run_with_cache(pixel_values)
            _, unbatched = bridge.run_with_cache(pixel_values, remove_batch_dim=True)
        torch.testing.assert_close(
            unbatched.decompose_resid(apply_ln=True, pos_slice=pos_slice),
            batched.decompose_resid(apply_ln=True, pos_slice=pos_slice)[:, 0],
        )
        stack = unbatched.accumulated_resid(pos_slice=pos_slice)
        torch.testing.assert_close(
            unbatched.apply_ln_to_stack(stack, pos_slice=pos_slice, has_batch_dim=False),
            batched.apply_ln_to_stack(stack[:, None], pos_slice=pos_slice)[:, 0],
        )


def _compat_bridge(reference, **flags):
    bridge = _bridge(reference)
    bridge.enable_compatibility_mode(disable_warnings=True, **flags)
    return bridge


@pytest.fixture(scope="module")
def compat_bridge(reference):
    return _compat_bridge(reference)


def _centered(logits: torch.Tensor) -> torch.Tensor:
    return logits - logits.mean(dim=-1, keepdim=True)


class TestBeitTinyCompatibilityMode:
    """enable_compatibility_mode() runs ViT's residual layout and embedding centering."""

    def test_logits_match_hf_up_to_a_per_row_constant(self, reference, compat_bridge, inputs):
        # center_unembed shifts each image's logits by a constant; nothing else moves.
        pixel_values, kwargs = inputs
        with torch.no_grad():
            logits = compat_bridge(pixel_values, **kwargs)
            expected = reference(pixel_values=pixel_values, **kwargs).logits
        torch.testing.assert_close(_centered(logits), _centered(expected), rtol=0, atol=ATOL)

    def test_norms_folded_value_biases_moved_and_writes_centered(self, compat_bridge):
        d_model = compat_bridge.cfg.d_model
        # The pooler's norm with mean pooling, else beit.layernorm.
        norms = [compat_bridge.ln_final]
        for layer in compat_bridge.original_model.beit.layers:
            norms += [layer.layernorm_before, layer.layernorm_after]
            assert layer.attention.v_proj.bias.abs().max() == 0
            assert layer.attention.o_proj.weight.mean(dim=0).abs().max() < 1e-6
            assert layer.mlp.fc2.weight.mean(dim=0).abs().max() < 1e-6
        for norm in norms:
            assert torch.equal(norm.weight, torch.ones(d_model))
            assert torch.equal(norm.bias, torch.zeros(d_model))
        assert compat_bridge.original_model.classifier.weight.mean(dim=0).abs().max() < 1e-6

    def test_residual_stream_is_mean_zero(self, compat_bridge, inputs):
        # The embeddings' writes are centered too, the position table included (DiT).
        pixel_values, kwargs = inputs
        with torch.no_grad():
            _, cache = compat_bridge.run_with_cache(pixel_values, **kwargs)
        for i in range(N_LAYERS):
            for site in ("pre", "mid", "post"):
                name = f"blocks.{i}.hook_resid_{site}"
                assert cache[name].mean(dim=-1).abs().max() < 1e-5, name

    def test_bias_tables_and_layer_scale_are_left_alone(self, reference, compat_bridge):
        # Neither is in the state dict that processing rewrites; the layer scale stays folded.
        tables = _bias_modules(reference)
        for name, module in _bias_modules(compat_bridge.original_model).items():
            expected = tables[name].relative_position_bias_table
            assert torch.equal(module.relative_position_bias_table, expected), name
        for layer in compat_bridge.original_model.beit.layers:
            assert torch.equal(layer.lambda_1, torch.ones_like(layer.lambda_1))
            assert torch.equal(layer.lambda_2, torch.ones_like(layer.lambda_2))

    @pytest.mark.parametrize("center_writing_weights", [True, False])
    def test_refactor_keeps_the_processed_output(self, reference, inputs, center_writing_weights):
        flags = dict(center_writing_weights=center_writing_weights)
        processed = _compat_bridge(reference, **flags)
        refactored = _compat_bridge(reference, refactor_factored_attn_matrices=True, **flags)
        pixel_values, kwargs = inputs
        with torch.no_grad():
            expected = processed(pixel_values, **kwargs)
            output = refactored(pixel_values, **kwargs)
        torch.testing.assert_close(output, expected, rtol=0, atol=ATOL)
        d_head = refactored.cfg.d_head
        for layer in refactored.original_model.beit.layers:
            for W_O in layer.attention.o_proj.weight.T.split(d_head):
                torch.testing.assert_close(W_O @ W_O.T, torch.eye(d_head), rtol=0, atol=1e-5)

    def test_no_processing_leaves_the_output_unchanged(self, reference, bridge, inputs):
        pixel_values, kwargs = inputs
        unprocessed = _compat_bridge(reference, no_processing=True)
        with torch.no_grad():
            assert torch.equal(unprocessed(pixel_values, **kwargs), bridge(pixel_values, **kwargs))
