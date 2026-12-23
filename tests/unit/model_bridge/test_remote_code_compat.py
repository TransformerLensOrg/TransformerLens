"""Unit tests for the shared remote-code transformers-v5 compat helpers.

These patches only fire on real ``trust_remote_code`` loads, which CI never
performs, so the helpers are exercised directly with stand-in classes and tiny
``nn.Module``s that mirror how the patches detect loaded-ness (first parameter
on a non-meta device).
"""

import sys
from types import ModuleType
from typing import Any

import pytest
import torch
import torch.nn as nn
from transformers import LlamaConfig, PretrainedConfig

from transformer_lens.model_bridge.supported_architectures import _remote_code_compat
from transformer_lens.model_bridge.supported_architectures._remote_code_compat import (
    accept_tie_weights_kwargs,
    backfill_is_torch_fx_available,
    compute_default_rope_inv_freq,
    create_dynamic_cache_when_missing,
    disable_tied_weights_lookup,
    force_import_remote_class,
    hide_default_rope_scaling_from_init_rope,
    iter_remote_modeling_modules,
    patch_init_weights_skip_loaded,
    restore_default_rope_init,
    retie_weights_keys_v5,
    use_native_config,
)


def _make_remote_class() -> tuple[type, list[Any]]:
    """A stand-in remote PreTrainedModel subclass whose _init_weights both
    records the module and clobbers its weight (the v5 re-randomisation bug)."""
    calls: list[Any] = []

    class FakeRemotePreTrained:
        def _init_weights(self, module: Any) -> None:
            calls.append(module)
            weight = getattr(module, "weight", None)
            if weight is not None:
                weight.data.fill_(0.0)

    return FakeRemotePreTrained, calls


class TestPatchInitWeightsSkipLoaded:
    def test_refuses_transformers_base_class(self) -> None:
        """Patching the HF base would disable init for every later model load."""
        from transformers import PreTrainedModel

        before = PreTrainedModel.__dict__["_init_weights"]
        with pytest.raises(ValueError, match="PreTrainedModel itself"):
            patch_init_weights_skip_loaded(PreTrainedModel)
        assert PreTrainedModel.__dict__["_init_weights"] is before
        assert not getattr(PreTrainedModel, "_tl_patched", False)

    def test_refuses_class_without_own_init_weights(self) -> None:
        """Wrapping an inherited implementation is never what the patch means."""

        class Parent:
            def _init_weights(self, module: Any) -> None:
                pass

        class Child(Parent):
            pass

        with pytest.raises(ValueError, match="defines no _init_weights of its own"):
            patch_init_weights_skip_loaded(Child)
        assert "_init_weights" not in Child.__dict__
        assert not getattr(Child, "_tl_patched", False)

    def test_skips_materialized_modules(self) -> None:
        """A module with real (non-meta) params was loaded from the checkpoint:
        the original init must never run on it."""
        cls, calls = _make_remote_class()
        patch_init_weights_skip_loaded(cls)

        loaded = nn.Linear(2, 2)
        checkpoint_values = loaded.weight.detach().clone()
        cls._init_weights(None, loaded)

        assert calls == []
        assert torch.equal(loaded.weight, checkpoint_values)

    def test_delegates_for_meta_modules(self) -> None:
        """Modules still on meta device are pre-materialisation: init proceeds."""
        cls, calls = _make_remote_class()
        patch_init_weights_skip_loaded(cls)

        meta = nn.Linear(2, 2, device="meta")
        cls._init_weights(None, meta)
        assert calls == [meta]

    def test_delegates_for_parameterless_modules(self) -> None:
        """No params means loaded-ness cannot be proven; the patch stays out
        of the way and lets the original decide."""
        cls, calls = _make_remote_class()
        patch_init_weights_skip_loaded(cls)

        container = nn.Module()
        cls._init_weights(None, container)
        assert calls == [container]

    def test_double_patch_wraps_once(self) -> None:
        cls, calls = _make_remote_class()
        patch_init_weights_skip_loaded(cls)
        wrapper = cls.__dict__["_init_weights"]

        patch_init_weights_skip_loaded(cls)
        assert cls.__dict__["_init_weights"] is wrapper
        assert cls._tl_patched is True

        # One delegation per call, not one per patch application.
        meta = nn.Linear(2, 2, device="meta")
        cls._init_weights(None, meta)
        assert calls == [meta]

    def test_real_subclass_is_patched_without_touching_base(self) -> None:
        """The intended target: a remote-code subclass of the HF base."""
        from transformers import PreTrainedModel

        calls: list[Any] = []

        class _RemoteSub(PreTrainedModel):
            def _init_weights(self, module: Any) -> None:
                calls.append(module)

        base_before = PreTrainedModel.__dict__["_init_weights"]
        patch_init_weights_skip_loaded(_RemoteSub)

        assert PreTrainedModel.__dict__["_init_weights"] is base_before
        assert not getattr(PreTrainedModel, "_tl_patched", False)

        meta = nn.Linear(2, 2, device="meta")
        _RemoteSub._init_weights(None, meta)
        assert calls == [meta]


class TestRetieWeightsKeysV5:
    def test_list_is_rewritten_to_mapping(self) -> None:
        class Model:
            _tied_weights_keys: Any = ["lm_head.weight"]

        retie_weights_keys_v5(Model, {"lm_head.weight": "model.embed.weight"})
        assert Model._tied_weights_keys == {"lm_head.weight": "model.embed.weight"}

    def test_dict_is_left_alone(self) -> None:
        existing = {"lm_head.weight": "already.v5.weight"}

        class Model:
            _tied_weights_keys: Any = existing

        retie_weights_keys_v5(Model, {"lm_head.weight": "other.weight"})
        assert Model._tied_weights_keys is existing

    def test_none_cls_and_absent_attribute_are_noops(self) -> None:
        retie_weights_keys_v5(None, {"a": "b"})

        class Model:
            pass

        retie_weights_keys_v5(Model, {"a": "b"})
        assert "_tied_weights_keys" not in Model.__dict__


class TestBackfillIsTorchFxAvailable:
    @pytest.fixture
    def import_utils(self, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
        import transformers.utils.import_utils as import_utils

        # setattr-then-delattr registers an undo that removes whatever the test installs.
        monkeypatch.setattr(import_utils, "is_torch_fx_available", None, raising=False)
        monkeypatch.delattr(import_utils, "is_torch_fx_available")
        return import_utils

    def test_restores_the_removed_name(self, import_utils: ModuleType) -> None:
        """4.x modeling files import it at module level, so it must exist."""
        backfill_is_torch_fx_available()
        from transformers.utils.import_utils import is_torch_fx_available  # noqa: F401

        assert is_torch_fx_available() is False

    def test_existing_definition_is_kept(
        self, import_utils: ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        original = lambda: True  # noqa: E731
        monkeypatch.setattr(import_utils, "is_torch_fx_available", original, raising=False)
        backfill_is_torch_fx_available()
        assert getattr(import_utils, "is_torch_fx_available") is original


def _make_cached_model_class() -> type:
    """Mirrors MiniCPMModel: rejects use_cache=True without a Cache object."""
    from transformers import PretrainedConfig
    from transformers.cache_utils import Cache

    class RemoteModel:
        def __init__(self, use_cache: bool = True) -> None:
            # The base config stores neither; model configs set them (DynamicCache reads both).
            self.config = PretrainedConfig()
            self.config.use_cache = use_cache
            self.config.num_hidden_layers = 2

        def forward(
            self, input_ids: Any = None, past_key_values: Any = None, use_cache: Any = None
        ) -> Any:
            use_cache = use_cache if use_cache is not None else self.config.use_cache
            if use_cache and not isinstance(past_key_values, Cache):
                raise ValueError("You must use the new past_key_values format")
            return past_key_values

    return RemoteModel


class TestCreateDynamicCacheWhenMissing:
    def test_config_default_use_cache_gets_a_cache(self) -> None:
        from transformers.cache_utils import DynamicCache

        cls = _make_cached_model_class()
        create_dynamic_cache_when_missing(cls)
        assert isinstance(cls().forward(torch.ones(1, 2)), DynamicCache)

    def test_explicit_use_cache_true_gets_a_cache(self) -> None:
        from transformers.cache_utils import DynamicCache

        cls = _make_cached_model_class()
        create_dynamic_cache_when_missing(cls)
        assert isinstance(cls(use_cache=False).forward(use_cache=True), DynamicCache)

    def test_use_cache_off_passes_nothing(self) -> None:
        cls = _make_cached_model_class()
        create_dynamic_cache_when_missing(cls)
        assert cls().forward(use_cache=False) is None
        assert cls(use_cache=False).forward() is None

    def test_caller_cache_is_kept(self) -> None:
        from transformers.cache_utils import DynamicCache

        cls = _make_cached_model_class()
        create_dynamic_cache_when_missing(cls)
        cache = DynamicCache()
        assert cls().forward(past_key_values=cache) is cache

    def test_positional_none_cache_is_replaced(self) -> None:
        """A positional past_key_values=None must not collide with the injected keyword."""
        from transformers.cache_utils import DynamicCache

        cls = _make_cached_model_class()
        create_dynamic_cache_when_missing(cls)
        assert isinstance(cls().forward(torch.ones(1, 2), None), DynamicCache)

    def test_double_patch_wraps_once(self) -> None:
        cls = _make_cached_model_class()
        create_dynamic_cache_when_missing(cls)
        forward = cls.forward
        create_dynamic_cache_when_missing(cls)
        assert cls.forward is forward


def _make_init_rope_attention_class() -> Any:
    """A stand-in for 1/2-era remote attention whose _init_rope indexes ``"type"``."""

    class Config:
        def __init__(self, rope_scaling: Any) -> None:
            self.rope_scaling = rope_scaling

    class RemoteAttention:
        def __init__(self, rope_scaling: Any) -> None:
            self.config = Config(rope_scaling)
            self._init_rope()

        def _init_rope(self) -> None:
            if self.config.rope_scaling is None:
                self.rotary_emb = "plain"
            else:
                self.rotary_emb = self.config.rope_scaling["type"]

    return RemoteAttention


class TestHideDefaultRopeScalingFromInitRope:
    def test_unpatched_default_dict_fails(self) -> None:
        cls = _make_init_rope_attention_class()
        with pytest.raises(KeyError):
            cls({"rope_type": "default", "rope_theta": 10000.0})

    @pytest.mark.parametrize(
        "rope_scaling",
        [{"rope_type": "default", "rope_theta": 10000.0}, {"type": "default"}],
    )
    def test_default_dict_builds_the_plain_rotary(self, rope_scaling: dict) -> None:
        cls = _make_init_rope_attention_class()
        hide_default_rope_scaling_from_init_rope(cls)
        attention = cls(rope_scaling)
        assert attention.rotary_emb == "plain"
        assert attention.config.rope_scaling == rope_scaling

    @pytest.mark.parametrize("rope_scaling", [None, {"type": "linear", "factor": 2.0}])
    def test_other_rope_scaling_is_untouched(self, rope_scaling: Any) -> None:
        cls = _make_init_rope_attention_class()
        hide_default_rope_scaling_from_init_rope(cls)
        expected = "plain" if rope_scaling is None else "linear"
        assert cls(rope_scaling).rotary_emb == expected

    def test_double_patch_wraps_once(self) -> None:
        cls = _make_init_rope_attention_class()
        hide_default_rope_scaling_from_init_rope(cls)
        init_rope = cls._init_rope
        hide_default_rope_scaling_from_init_rope(cls)
        assert cls._init_rope is init_rope


class TestDisableTiedWeightsLookup:
    def test_sets_empty_mapping(self) -> None:
        class Model:
            pass

        disable_tied_weights_lookup(Model)
        assert Model.all_tied_weights_keys == {}  # type: ignore[attr-defined]


class TestAcceptTieWeightsKwargs:
    def _remote_class(self) -> type:
        class Remote:
            tied = 0

            def tie_weights(self) -> None:
                self.tied += 1

        return Remote

    def test_v5_keywords_reach_a_zero_argument_override(self) -> None:
        cls = self._remote_class()
        with pytest.raises(TypeError):
            getattr(cls(), "tie_weights")(missing_keys=set(), recompute_mapping=False)

        accept_tie_weights_kwargs(cls)
        model = cls()
        model.tie_weights(missing_keys=set(), recompute_mapping=False)
        model.tie_weights()
        assert model.tied == 2

    def test_patch_is_idempotent(self) -> None:
        cls = self._remote_class()
        accept_tie_weights_kwargs(cls)
        patched = cls.tie_weights
        accept_tie_weights_kwargs(cls)
        assert cls.tie_weights is patched

    def test_override_that_already_takes_kwargs_is_left_alone(self) -> None:
        class Remote:
            def tie_weights(self, **kwargs: Any) -> None:
                self.seen = kwargs

        original = Remote.tie_weights
        accept_tie_weights_kwargs(Remote)
        assert Remote.tie_weights is original


class TestIterRemoteModelingModules:
    def test_yields_only_modeling_modules_matching_a_fragment(self) -> None:
        names = {
            "match": "transformers_modules.acme.zorbo_modeling_minimal",
            "match_case": "transformers_modules.acme2.Modeling_ZORBO",
            "not_modeling": "transformers_modules.acme.configuration_zorbo",
            "other_arch": "transformers_modules.acme.modeling_florble",
        }
        for name in names.values():
            sys.modules[name] = ModuleType(name)
        try:
            found = {m.__name__ for m in iter_remote_modeling_modules("zorbo")}
            assert names["match"] in found
            assert names["match_case"] in found
            assert names["not_modeling"] not in found
            assert names["other_arch"] not in found

            both = {m.__name__ for m in iter_remote_modeling_modules("zorbo", "florble")}
            assert names["other_arch"] in both
            assert names["match"] in both
        finally:
            for name in names.values():
                del sys.modules[name]


class TestForceImportRemoteClass:
    def test_returns_class_and_forwards_arguments(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import transformers.dynamic_module_utils as dmu

        class Sentinel:
            pass

        seen: dict[str, Any] = {}

        def fake(ref: str, name: str, **kwargs: Any) -> type:
            seen["args"] = (ref, name, kwargs)
            return Sentinel

        monkeypatch.setattr(dmu, "get_class_from_dynamic_module", fake)
        result = force_import_remote_class("org/model", "modeling_x.XForCausalLM", revision="abc")
        assert result is Sentinel
        assert seen["args"] == ("modeling_x.XForCausalLM", "org/model", {"revision": "abc"})

    def test_returns_none_when_dynamic_module_unavailable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import transformers.dynamic_module_utils as dmu

        def boom(*args: Any, **kwargs: Any) -> None:
            raise RuntimeError("offline / not a remote-code repo")

        monkeypatch.setattr(dmu, "get_class_from_dynamic_module", boom)
        assert force_import_remote_class("org/model", "modeling_x.XForCausalLM") is None


class TestComputeDefaultRopeInvFreq:
    def test_config_path_matches_v4_reference_formula(self) -> None:
        class Cfg:
            rope_theta = 10000.0
            hidden_size = 64
            num_attention_heads = 4

        inv_freq, scaling = compute_default_rope_inv_freq(Cfg(), device="cpu")
        dim = 16
        expected = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim))
        torch.testing.assert_close(inv_freq, expected)
        assert scaling == 1.0

    def test_partial_rotary_factor_none_treated_as_full(self) -> None:
        """Some configs carry an explicit None; ouro's `or 1.0` guard must hold."""

        class Cfg:
            rope_theta = 10000.0
            hidden_size = 64
            num_attention_heads = 4
            partial_rotary_factor = None

        inv_freq, _ = compute_default_rope_inv_freq(Cfg())
        assert inv_freq.shape == (8,)

    def test_kwargs_only_path(self) -> None:
        """v4 also allowed configless calls with base/dim; remote code may use that form."""
        inv_freq, scaling = compute_default_rope_inv_freq(base=10000.0, dim=8)
        expected = 1.0 / (10000.0 ** (torch.arange(0, 8, 2, dtype=torch.int64).float() / 8))
        torch.testing.assert_close(inv_freq, expected)
        assert scaling == 1.0


class TestRestoreDefaultRopeInit:
    MODULE = "transformers_modules.acme.zorbo.modeling_zorbo"

    def _install_fake_remote_module(self, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
        """A stand-in remote modeling module that imported the (default-less) v5 dict."""
        import transformers.dynamic_module_utils as dmu
        from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

        class ZorboRotaryEmbedding:
            pass

        module = ModuleType(self.MODULE)
        setattr(module, "ROPE_INIT_FUNCTIONS", ROPE_INIT_FUNCTIONS)
        setattr(module, "ZorboRotaryEmbedding", ZorboRotaryEmbedding)
        monkeypatch.setitem(sys.modules, self.MODULE, module)
        monkeypatch.setattr(
            dmu, "get_class_from_dynamic_module", lambda *args, **kwargs: ZorboRotaryEmbedding
        )
        return module

    def test_patches_remote_module_only(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

        module = self._install_fake_remote_module(monkeypatch)
        restore_default_rope_init("acme/zorbo", "modeling_zorbo.ZorboModel", "ZorboRotaryEmbedding")

        assert getattr(module, "ROPE_INIT_FUNCTIONS")["default"] is compute_default_rope_inv_freq
        rotary_cls = getattr(module, "ZorboRotaryEmbedding")
        assert rotary_cls.compute_default_rope_parameters is compute_default_rope_inv_freq
        assert "default" not in ROPE_INIT_FUNCTIONS

    def test_native_models_still_build_afterwards(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """transformers>=5.17 lets shared ROPE_INIT_FUNCTIONS entries override a
        native model's own default rope init, so the shared dict must stay clean."""
        from transformers import LlamaConfig, LlamaForCausalLM

        self._install_fake_remote_module(monkeypatch)
        restore_default_rope_init("acme/zorbo", "modeling_zorbo.ZorboModel", "ZorboRotaryEmbedding")

        cfg = LlamaConfig(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            vocab_size=32,
        )
        LlamaForCausalLM(cfg)

    def test_noop_when_dynamic_module_unavailable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import transformers.dynamic_module_utils as dmu

        def boom(*args: Any, **kwargs: Any) -> None:
            raise RuntimeError("offline / not a remote-code repo")

        monkeypatch.setattr(dmu, "get_class_from_dynamic_module", boom)
        restore_default_rope_init("acme/zorbo", "modeling_zorbo.ZorboModel", "ZorboRotaryEmbedding")

    def test_patches_the_requested_revision(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A pinned revision is its own module copy; only importing that revision
        brings it into sys.modules, so the revision must be forwarded."""
        import transformers.dynamic_module_utils as dmu
        from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

        default_copy = self._install_fake_remote_module(monkeypatch)
        revision_name = "transformers_modules.acme.zorbo.abc123.modeling_zorbo"

        def fake_import(ref: str, name: str, revision: str | None = None, **kwargs: Any) -> type:
            if revision == "abc123":
                module = ModuleType(revision_name)
                setattr(module, "ROPE_INIT_FUNCTIONS", ROPE_INIT_FUNCTIONS)
                monkeypatch.setitem(sys.modules, revision_name, module)
            return type("ZorboModel", (), {})

        monkeypatch.setattr(dmu, "get_class_from_dynamic_module", fake_import)
        restore_default_rope_init(
            "acme/zorbo", "modeling_zorbo.ZorboModel", "ZorboRotaryEmbedding", revision="abc123"
        )

        revision_copy = sys.modules[revision_name]
        assert getattr(revision_copy, "ROPE_INIT_FUNCTIONS")["default"] is (
            compute_default_rope_inv_freq
        )
        assert getattr(default_copy, "ROPE_INIT_FUNCTIONS")["default"] is (
            compute_default_rope_inv_freq
        )
        assert "default" not in ROPE_INIT_FUNCTIONS


class TestUseNativeConfig:
    @pytest.fixture
    def model_kwargs(self) -> dict[str, Any]:
        class HubConfig(PretrainedConfig):
            model_type = "llama"

        auto_map = {"AutoModelForCausalLM": "modeling_hub.HubForCausalLM"}
        config = HubConfig(
            hidden_size=48, num_attention_heads=4, output_attentions=True, auto_map=auto_map
        )
        return {"config": config, "revision": "abc"}

    @pytest.mark.parametrize("release", ["5.25.0", "5.27.1"])
    def test_values_move_to_the_transformers_class(
        self, model_kwargs: dict[str, Any], monkeypatch: pytest.MonkeyPatch, release: str
    ) -> None:
        monkeypatch.setattr(_remote_code_compat.transformers, "__version__", release)
        use_native_config(model_kwargs)
        config = model_kwargs["config"]
        assert type(config) is LlamaConfig
        assert config.hidden_size == 48
        assert config.output_attentions is True
        assert not hasattr(config, "auto_map")
        assert model_kwargs["revision"] == "abc"

    def test_hub_config_is_kept_below_5_25(
        self, model_kwargs: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(_remote_code_compat.transformers, "__version__", "5.24.1")
        hub_config = model_kwargs["config"]
        use_native_config(model_kwargs)
        assert model_kwargs["config"] is hub_config

    def test_missing_config_is_a_noop(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_remote_code_compat.transformers, "__version__", "5.25.0")
        model_kwargs: dict[str, Any] = {}
        use_native_config(model_kwargs)
        assert model_kwargs == {}
