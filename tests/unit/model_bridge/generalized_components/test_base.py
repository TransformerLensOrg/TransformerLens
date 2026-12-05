"""Tests for GeneralizedComponent base class functionality."""

import inspect
import pickle

import pytest
import torch
import torch.nn as nn

from transformer_lens.config import TransformerBridgeConfig
from transformer_lens.hook_points import HookPoint
from transformer_lens.model_bridge import TransformerBridge
from transformer_lens.model_bridge.generalized_components.attention import (
    AttentionBridge,
)
from transformer_lens.model_bridge.generalized_components.base import (
    GeneralizedComponent,
)
from transformer_lens.model_bridge.generalized_components.unembedding import (
    UnembeddingBridge,
)


class MockOriginalComponent(nn.Module):
    """Mock original component for testing."""

    def __init__(self):
        super().__init__()
        self.existing_attr = "original_value"
        self.tensor_attr = torch.tensor([1.0, 2.0, 3.0])

    def forward(self, x):
        return x


class MockGeneralizedComponent(GeneralizedComponent):
    """Mock generalized component for testing."""

    def __init__(self, name: str = "test_component"):
        super().__init__(name)
        self.bridge_attr = "bridge_value"

    @property
    def test_property(self):
        """Test property with getter."""
        return getattr(self, "_test_property", None)

    @test_property.setter
    def test_property(self, value):
        """Test property with setter."""
        self._test_property = value


class TestGeneralizedComponentBase:
    """Test suite for GeneralizedComponent base functionality."""

    def setup_method(self):
        """Set up test fixtures."""
        self.component = MockGeneralizedComponent("test")
        self.original = MockOriginalComponent()
        self.component.set_original_component(self.original)

    def test_initialization(self):
        """Test GeneralizedComponent initialization."""
        component = MockGeneralizedComponent("init_test")
        assert component.name == "init_test"
        assert isinstance(component.hook_in, HookPoint)
        assert isinstance(component.hook_out, HookPoint)
        assert component.submodules == {}
        assert component.conversion_rule is None

    def test_set_original_component(self):
        """Test setting original component."""
        component = MockGeneralizedComponent("orig_test")
        original = MockOriginalComponent()

        component.set_original_component(original)
        assert component.original_component is original
        assert component._modules["_original_component"] is original

    def test_original_component_property(self):
        """Test original_component property."""
        component = MockGeneralizedComponent("prop_test")
        assert component.original_component is None

        original = MockOriginalComponent()
        component.set_original_component(original)
        assert component.original_component is original


class TestGeneralizedComponentSetAttr:
    """Test suite for GeneralizedComponent.__setattr__ functionality."""

    def setup_method(self):
        """Set up test fixtures."""
        self.component = MockGeneralizedComponent("test")
        self.original = MockOriginalComponent()
        self.component.set_original_component(self.original)

    def test_set_private_attribute(self):
        """Test setting private attributes (should go to bridge component)."""
        self.component._private_attr = "private_value"
        assert self.component._private_attr == "private_value"
        assert not hasattr(self.original, "_private_attr")

    def test_set_own_attributes(self):
        """Test setting GeneralizedComponent's own attributes."""
        # Test non-module attributes
        for attr in [
            "name",
            "config",
            "submodules",
            "conversion_rule",
            "compatibility_mode",
            "disable_warnings",
        ]:
            value = f"test_{attr}"
            setattr(self.component, attr, value)
            assert getattr(self.component, attr) == value

        # Test module attributes separately (they need to be modules or None)
        new_hook = HookPoint()
        self.component.hook_in = new_hook
        assert self.component.hook_in is new_hook

    def test_set_property_with_setter(self):
        """Test setting property that has a setter."""
        self.component.test_property = "property_value"
        assert self.component.test_property == "property_value"
        assert not hasattr(self.original, "test_property")

    def test_set_existing_attribute_on_original(self):
        """Test setting attribute that exists on original component."""
        self.component.existing_attr = "new_value"
        assert self.original.existing_attr == "new_value"

    def test_set_tensor_attribute_on_original(self):
        """Test setting tensor attribute on original component."""
        new_tensor = torch.tensor([4.0, 5.0, 6.0])
        self.component.tensor_attr = new_tensor
        assert torch.equal(self.original.tensor_attr, new_tensor)

    def test_set_nonexistent_attribute_fallback(self):
        """Test setting attribute that doesn't exist on original (should fall back to bridge)."""
        self.component.new_attr = "new_value"
        assert self.component.new_attr == "new_value"
        assert not hasattr(self.original, "new_attr")

    def test_set_attribute_no_original_component(self):
        """Test setting attribute when no original component is set."""
        component_no_orig = MockGeneralizedComponent("no_orig")
        component_no_orig.test_attr = "test_value"
        assert component_no_orig.test_attr == "test_value"

    def test_set_attribute_original_component_fails(self):
        """Test setting attribute when original component raises AttributeError."""

        class FailingOriginal(nn.Module):
            def __setattr__(self, name, value):
                if name == "failing_attr":
                    raise AttributeError("Cannot set this attribute")
                super().__setattr__(name, value)

        failing_orig = FailingOriginal()
        self.component.set_original_component(failing_orig)

        # Should fall back to bridge component
        self.component.failing_attr = "fallback_value"
        assert self.component.failing_attr == "fallback_value"

    def test_set_module_attribute(self):
        """Test setting PyTorch module attributes."""
        linear = nn.Linear(10, 5)
        self.component.linear_module = linear
        assert self.component.linear_module is linear

    def test_set_parameter_attribute(self):
        """Test setting PyTorch parameter attributes."""
        param = nn.Parameter(torch.randn(10, 5))
        self.component.param_attr = param
        # Parameters are stored in _parameters dict and accessible via named_parameters()
        param_names = [name for name, _ in self.component.named_parameters()]
        assert "param_attr" in param_names
        assert self.component._parameters["param_attr"] is param

    def test_readonly_property_fallback(self):
        """Test setting attribute on readonly property falls back to original."""

        class ComponentWithReadonlyProp(GeneralizedComponent):
            @property
            def readonly_prop(self):
                return "readonly"

            # No setter defined

        component = ComponentWithReadonlyProp("readonly_test")
        original = MockOriginalComponent()
        original.readonly_prop = "original_readonly"  # Set it on original
        component.set_original_component(original)

        # Should try original component since property has no setter
        component.readonly_prop = "new_readonly"
        assert original.readonly_prop == "new_readonly"


class TestGeneralizedComponentGetAttr:
    """Test suite for GeneralizedComponent.__getattr__ functionality."""

    def setup_method(self):
        """Set up test fixtures."""
        self.component = MockGeneralizedComponent("test")
        self.original = MockOriginalComponent()
        self.component.set_original_component(self.original)

    def test_get_existing_bridge_attribute(self):
        """Test getting attribute that exists on bridge component."""
        assert self.component.bridge_attr == "bridge_value"

    def test_get_original_component_attribute(self):
        """Test getting attribute from original component."""
        assert self.component.existing_attr == "original_value"

    def test_get_nonexistent_attribute_raises_error(self):
        """Test that getting nonexistent attribute raises AttributeError."""
        with pytest.raises(
            AttributeError, match="'MockGeneralizedComponent' object has no attribute 'nonexistent'"
        ):
            _ = self.component.nonexistent

    def test_get_module_attribute(self):
        """Test getting module attributes."""
        assert isinstance(self.component.hook_in, HookPoint)
        assert isinstance(self.component.hook_out, HookPoint)


class TestGeneralizedComponentHooks:
    """Test suite for GeneralizedComponent hook functionality."""

    def setup_method(self):
        """Set up test fixtures."""
        self.component = MockGeneralizedComponent("hook_test")

    def test_add_hook_output(self):
        """Test adding hook to output."""
        called = []

        def test_hook(tensor, hook):
            called.append(True)
            return tensor

        self.component.add_hook(test_hook, "output")

        # Simulate hook execution
        test_tensor = torch.tensor([1.0, 2.0])
        result = self.component.hook_out(test_tensor)

        assert len(called) == 1
        assert torch.equal(result, test_tensor)

    def test_add_hook_input(self):
        """Test adding hook to input."""
        called = []

        def test_hook(tensor, hook):
            called.append(True)
            return tensor

        self.component.add_hook(test_hook, "input")

        # Simulate hook execution
        test_tensor = torch.tensor([1.0, 2.0])
        result = self.component.hook_in(test_tensor)

        assert len(called) == 1
        assert torch.equal(result, test_tensor)

    def test_add_hook_invalid_name(self):
        """Test adding hook with invalid name raises error."""

        def test_hook(tensor, hook):
            return tensor

        with pytest.raises(ValueError, match="Hook name 'invalid' not supported"):
            self.component.add_hook(test_hook, "invalid")

    def test_remove_hooks_all(self):
        """Test removing all hooks stops them from firing."""
        call_count = {"input": 0, "output": 0}

        def input_hook(tensor, hook):
            call_count["input"] += 1
            return tensor

        def output_hook(tensor, hook):
            call_count["output"] += 1
            return tensor

        self.component.add_hook(input_hook, "input")
        self.component.add_hook(output_hook, "output")

        # Verify hooks fire before removal
        test_tensor = torch.tensor([1.0, 2.0])
        self.component.hook_in(test_tensor)
        self.component.hook_out(test_tensor)
        assert call_count["input"] == 1
        assert call_count["output"] == 1

        self.component.remove_hooks()

        # Verify hooks no longer fire after removal
        self.component.hook_in(test_tensor)
        self.component.hook_out(test_tensor)
        assert call_count["input"] == 1  # unchanged
        assert call_count["output"] == 1  # unchanged

    def test_remove_hooks_specific(self):
        """Test removing specific hooks leaves others intact."""
        call_count = {"input": 0, "output": 0}

        def input_hook(tensor, hook):
            call_count["input"] += 1
            return tensor

        def output_hook(tensor, hook):
            call_count["output"] += 1
            return tensor

        self.component.add_hook(input_hook, "input")
        self.component.add_hook(output_hook, "output")

        # Remove only input hooks
        self.component.remove_hooks("input")

        test_tensor = torch.tensor([1.0, 2.0])
        self.component.hook_in(test_tensor)
        self.component.hook_out(test_tensor)
        assert call_count["input"] == 0  # removed, never fires
        assert call_count["output"] == 1  # still active

        # Now remove output
        self.component.remove_hooks("output")
        self.component.hook_out(test_tensor)
        assert call_count["output"] == 1  # unchanged after removal

    def test_remove_hooks_invalid_name(self):
        """Test removing hooks with invalid name raises error."""
        with pytest.raises(ValueError, match="Hook name 'invalid' not supported"):
            self.component.remove_hooks("invalid")


class TestGeneralizedComponentEdgeCases:
    """Test edge cases for GeneralizedComponent."""

    def test_circular_reference_prevention(self):
        """Test that circular references don't cause infinite recursion."""
        component1 = MockGeneralizedComponent("comp1")
        component2 = MockGeneralizedComponent("comp2")

        # This should not cause infinite recursion
        component1.other_component = component2
        component2.other_component = component1

        assert component1.other_component is component2
        assert component2.other_component is component1

    def test_none_values(self):
        """Test setting None values."""
        component = MockGeneralizedComponent("none_test")
        original = MockOriginalComponent()
        original.nullable_attr = "initial"
        component.set_original_component(original)

        component.nullable_attr = None
        assert original.nullable_attr is None

    def test_complex_object_attributes(self):
        """Test setting complex object attributes."""
        component = MockGeneralizedComponent("complex")

        complex_obj = {
            "nested": {"deep": [1, 2, 3]},
            "tensor": torch.randn(5, 5),
            "function": lambda x: x + 1,
        }

        component.complex_attr = complex_obj
        assert component.complex_attr is complex_obj
        assert component.complex_attr["nested"]["deep"] == [1, 2, 3]


@pytest.mark.parametrize("use_keyword", [False, True])
def test_forward_preserves_input_dtype(use_keyword: bool):
    """Parameter storage dtype must not determine the component compute dtype."""

    class MixedPrecisionComponent(nn.Module):
        def __init__(self):
            super().__init__()
            self.auxiliary = nn.Parameter(torch.ones((), dtype=torch.float32))
            self.received_dtype = None

        def forward(self, hidden_states):
            self.received_dtype = hidden_states.dtype
            return hidden_states.clone()

    original = MixedPrecisionComponent()
    component = MockGeneralizedComponent("mixed_precision")
    component.set_original_component(original)
    inputs = torch.ones(2, 3, dtype=torch.bfloat16)

    output = component(hidden_states=inputs) if use_keyword else component(inputs)

    assert original.received_dtype == torch.bfloat16
    assert output.dtype == torch.bfloat16
    torch.testing.assert_close(output, inputs)


@pytest.mark.parametrize("input_name", ["positional", "hidden_states", "query_input"])
def test_attention_forward_preserves_input_dtype(input_name: str):
    class MixedPrecisionAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.auxiliary = nn.Parameter(torch.ones((), dtype=torch.float32))
            self.received_dtype = None

        def forward(self, hidden_states=None, query_input=None):
            value = query_input if query_input is not None else hidden_states
            self.received_dtype = value.dtype
            return value

    original = MixedPrecisionAttention()
    bridge = AttentionBridge(name="attention", config=None)
    bridge.set_original_component(original)
    inputs = torch.ones(2, 3, dtype=torch.bfloat16)

    if input_name == "positional":
        output = bridge(inputs)
    else:
        output = bridge(**{input_name: inputs})

    assert original.received_dtype == torch.bfloat16
    assert output.dtype == torch.bfloat16


def test_unembedding_forward_preserves_input_dtype():
    class MixedPrecisionUnembedding(nn.Module):
        def __init__(self):
            super().__init__()
            self.auxiliary = nn.Parameter(torch.ones((), dtype=torch.float32))
            self.received_dtype = None

        def forward(self, hidden_states):
            self.received_dtype = hidden_states.dtype
            return hidden_states

    original = MixedPrecisionUnembedding()
    bridge = UnembeddingBridge(name="unembed")
    bridge.set_original_component(original)
    inputs = torch.ones(2, 3, dtype=torch.bfloat16)

    output = bridge(inputs)

    assert original.received_dtype == torch.bfloat16
    assert output.dtype == torch.bfloat16


def test_original_forward_signature_cached_until_forward_replaced():
    component = MockGeneralizedComponent()
    original = MockOriginalComponent()
    component.set_original_component(original)
    signature = component._original_forward_signature()
    assert component._original_forward_signature() is signature
    original.forward = lambda x, y=None: x
    assert list(component._original_forward_signature().parameters) == ["x", "y"]


def test_original_forward_signature_requires_original_component():
    with pytest.raises(RuntimeError, match="Original component not set"):
        MockGeneralizedComponent()._original_forward_signature()


def test_block_and_embedding_forwards_reuse_cached_signature(monkeypatch):
    cfg = TransformerBridgeConfig(
        d_model=32,
        d_head=16,
        n_heads=2,
        n_layers=2,
        n_ctx=8,
        d_vocab=16,
        d_mlp=64,
        act_fn="gelu",
        normalization_type="LN",
        seed=0,
    )
    bridge = TransformerBridge.boot_native(cfg)
    tokens = torch.randint(0, 16, (1, 6))
    bridge(tokens)  # first forward fills each component's cached signature
    wrapped = [block.original_component for block in bridge.blocks] + [
        bridge.embed.original_component
    ]
    seen: list[object] = []
    real_signature = inspect.signature

    def recording(obj, *args, **kwargs):
        seen.append(getattr(obj, "__self__", None))
        return real_signature(obj, *args, **kwargs)

    monkeypatch.setattr(inspect, "signature", recording)
    bridge(tokens)

    assert not any(module in wrapped for module in seen)


def test_call_skips_align_module_device_when_not_offloaded(monkeypatch):
    import transformer_lens.model_bridge.generalized_components.base as base

    monkeypatch.setattr(base, "align_module_device", lambda module: pytest.fail("entered"))
    component = MockGeneralizedComponent()
    component.set_original_component(MockOriginalComponent())
    component(torch.ones(2))


def _unwrapped_decorator_forward():
    def forward(self, x):
        return x

    return forward


class ClosureForwardComponent(nn.Module):
    """Its forward is a local closure, as a decorator without functools.wraps leaves it."""

    forward = _unwrapped_decorator_forward()


def test_bridge_over_closure_forward_pickles():
    component = MockGeneralizedComponent()
    component.set_original_component(ClosureForwardComponent())
    restored = pickle.loads(pickle.dumps(component))
    assert isinstance(restored.original_component, ClosureForwardComponent)


if __name__ == "__main__":
    pytest.main([__file__])
