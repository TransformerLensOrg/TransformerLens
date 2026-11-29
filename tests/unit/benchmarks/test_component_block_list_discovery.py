"""Block stacks registered under any name are walked layer by layer.

Huginn registers ``prelude`` / ``core_block`` / ``coda`` instead of ``blocks``.
A fixed name list sent each ``ModuleList`` to the single-component path, where
it failed with "missing the required forward function" and none of the stack's
submodules were compared.
"""

import torch

from tests.unit.model_bridge.supported_architectures.helpers import make_bridge_cfg
from transformer_lens.benchmarks.component_outputs import ComponentBenchmarker
from transformer_lens.model_bridge.architecture_adapter import ArchitectureAdapter
from transformer_lens.model_bridge.generalized_components.base import (
    GeneralizedComponent,
)


class _Block(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm = torch.nn.LayerNorm(8)


class _Model(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.coda = torch.nn.ModuleList([_Block(), _Block()])
        self.cfg = make_bridge_cfg("RavenForCausalLM", d_model=8, n_heads=2, d_vocab=16)


class _Adapter(ArchitectureAdapter):
    def __init__(self) -> None:
        # Skips the base constructor: only the mapping and the path lookup are exercised.
        self.component_mapping = {
            "coda": GeneralizedComponent(
                name="coda", submodules={"norm": GeneralizedComponent(name="norm")}
            )
        }

    def get_component(self, model, path):
        node = model
        for part in path.split("."):
            node = node[int(part)] if part.isdigit() else getattr(node, part)
        return node


def test_unconventionally_named_stack_is_tested_per_layer() -> None:
    bridge_model, hf_model = _Model(), _Model()
    report = ComponentBenchmarker(
        bridge_model, hf_model, _Adapter(), bridge_model.cfg
    ).benchmark_all_components()

    assert {r.component_path for r in report.component_results} == {"coda.0.norm", "coda.1.norm"}
    assert all(r.passed for r in report.component_results)
