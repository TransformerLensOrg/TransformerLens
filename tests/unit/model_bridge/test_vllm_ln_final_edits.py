"""Edits at ``ln_final.hook_normalized`` on the vLLM driver match ``boot_transformers``.

vLLM's final norm returns the value after its weight and bias; the hook serves the
value before them, so that is what an edit must change. Here the plugin installs its
hooks on a tiny HF model, whose final norm stands in for vLLM's: the driver's edit has
to give the unembedding the same input as the same edit on a TransformerBridge.
"""
from __future__ import annotations

import copy
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from transformers import (
    AutoModelForCausalLM,
    Gemma2Config,
    GPT2Config,
    GPTNeoXConfig,
    LlamaConfig,
)

from transformer_lens.factories.architecture_adapter_factory import (
    ArchitectureAdapterFactory,
)
from transformer_lens.model_bridge.sources._bridge_builder import (
    build_bridge_config_from_hf,
    build_bridge_from_module,
)
from transformer_lens.model_bridge.sources._hf_format import (
    determine_architecture_from_hf_config,
)
from transformer_lens.model_bridge.sources.vllm import plugin
from transformer_lens.model_bridge.sources.vllm.driver import VLLMDriver
from transformer_lens.model_bridge.sources.vllm.overlays import get_overlay
from transformer_lens.model_bridge.sources.vllm.worker_extension import (
    TLWorkerExtension,
    resolve_dot_path,
)

HOOK = "ln_final.hook_normalized"
TOKENS = torch.tensor([[1, 2, 3, 4]])
WIDTH = 8
VECTOR = [0.5 * (i - 3) for i in range(WIDTH)]
_DECODER = dict(
    num_hidden_layers=1,
    hidden_size=WIDTH,
    num_attention_heads=2,
    intermediate_size=16,
    vocab_size=32,
    max_position_embeddings=16,
)
CONFIGS = [
    # LayerNorm: weight and bias.
    pytest.param(GPT2Config(n_layer=1, n_embd=WIDTH, n_head=2, vocab_size=32), id="gpt2"),
    pytest.param(GPTNeoXConfig(**_DECODER), id="gpt_neox"),
    # RMSNorm: weight only, applied as 1 + weight on Gemma.
    pytest.param(LlamaConfig(**_DECODER), id="llama"),
    pytest.param(Gemma2Config(**_DECODER, num_key_value_heads=1, head_dim=4), id="gemma2"),
]
EDITS = [
    pytest.param({"op": "suppress"}, lambda x: 0 * x, id="suppress"),
    pytest.param({"op": "scale", "factor": 0.5}, lambda x: 0.5 * x, id="scale"),
    pytest.param({"op": "add", "value": 2.0}, lambda x: x + 2.0, id="add-scalar"),
    pytest.param({"op": "add", "value": VECTOR}, lambda x: x + torch.tensor(VECTOR), id="add"),
    pytest.param({"op": "set", "value": VECTOR}, lambda x: 0 * x + torch.tensor(VECTOR), id="set"),
]


class _Engine:
    """A vLLM engine reduced to its final norm, run on the rows ``norm_input`` holds."""

    def __init__(self, worker, norm, norm_input):
        self._worker, self._norm, self._norm_input = worker, norm, norm_input

    def collective_rpc(self, method, args=()):
        return [getattr(self._worker, method)(*args)]

    def generate(self, prompts, sampling_params):
        self.norm_output = self._norm(self._norm_input)
        completion = SimpleNamespace(token_ids=[5], logprobs=None)
        return [SimpleNamespace(request_id="r0", outputs=[completion])]


@pytest.fixture
def boot(monkeypatch):
    """Return ``boot(hf_config, **flags) -> (reference bridge, driver, engine)``."""
    stubs = {
        name: ModuleType(name) for name in ("vllm", "vllm.inputs", "vllm.v1.worker.gpu_worker")
    }

    class Worker(TLWorkerExtension):
        def load_model(self):
            pass

    setattr(stubs["vllm"], "SamplingParams", lambda **kwargs: kwargs)
    setattr(stubs["vllm.inputs"], "TokensPrompt", lambda **kwargs: kwargs)
    setattr(stubs["vllm.v1.worker.gpu_worker"], "Worker", Worker)
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(plugin, "_install_patched", False)
    monkeypatch.setattr(plugin, "_orig_load_model", None)
    plugin.register()

    def _boot(hf_config, *, enable_batching=False, enable_position_interventions=False):
        torch.manual_seed(0)
        architecture = determine_architecture_from_hf_config(hf_config)
        overlay = get_overlay(architecture)
        specs = overlay.capture_specs(hf_config)
        model = AutoModelForCausalLM.from_config(hf_config).eval()
        norm_path = specs[HOOK][0]
        with torch.no_grad():
            for param in resolve_dot_path(model, norm_path).parameters():
                param.add_(torch.randn_like(param))  # a fresh norm's affine is the identity
        served = copy.deepcopy(model)
        reference = build_bridge_from_module(model, architecture, hf_config=hf_config)
        with torch.no_grad():
            _, cache = reference.run_with_cache(TOKENS)

        worker = Worker()
        worker.model_runner = SimpleNamespace(
            model=served,
            query_start_loc=torch.tensor([0, TOKENS.shape[1]]),
            input_batch=SimpleNamespace(req_ids=["r0"]),
        )
        flags = dict(
            enable_batching=enable_batching,
            enable_position_interventions=enable_position_interventions,
        )
        plugin.configure(specs, 16, torch.float32, **flags)
        try:
            worker.load_model()
        finally:
            plugin.clear_config()
        engine = _Engine(worker, resolve_dot_path(served, norm_path), cache["ln_final.hook_in"][0])
        driver = VLLMDriver(
            llm=engine,
            adapter=ArchitectureAdapterFactory.select_architecture_adapter(
                build_bridge_config_from_hf(hf_config, architecture, "tiny", torch.float32)
            ),
            tokenizer=None,
            overlay=overlay,
            hf_config=hf_config,
            max_num_batched_tokens=16,
            **flags,
        )
        return reference, driver, engine

    return _boot


def _reference_values(reference, edit) -> dict:
    """The edited hook value and the final norm's output on the TransformerBridge."""
    seen = {}

    def keep(value, hook):
        seen[hook.name] = value.detach().clone()

    hooks = [(HOOK, lambda value, hook: edit(value)), (HOOK, keep), ("ln_final.hook_out", keep)]
    with torch.no_grad():
        reference.run_with_hooks(TOKENS, fwd_hooks=hooks)
    return seen


def _assert_same_edit(reference, driver, engine, spec, edit) -> None:
    """The edited hook value and the norm's output (the unembedding's input) both agree."""
    seen = _reference_values(reference, edit)
    with torch.no_grad():
        result = driver.forward(
            TOKENS, capture=(HOOK,), intervene={HOOK: spec}, return_logits=False
        )
    torch.testing.assert_close(result.captured[HOOK], seen[HOOK], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        engine.norm_output, seen["ln_final.hook_out"][0], atol=1e-5, rtol=1e-5
    )


@pytest.mark.parametrize("enable_batching", [False, True], ids=["compiled", "batched"])
@pytest.mark.parametrize("hf_config", CONFIGS)
@pytest.mark.parametrize("spec,edit", EDITS)
def test_edit_acts_on_the_value_the_hook_serves(boot, hf_config, spec, edit, enable_batching):
    _assert_same_edit(*boot(hf_config, enable_batching=enable_batching), spec, edit)


@pytest.mark.parametrize("enable_batching", [False, True], ids=["compiled", "batched"])
@pytest.mark.parametrize("hf_config", CONFIGS)
def test_generation_edit_acts_on_the_value_the_hook_serves(boot, hf_config, enable_batching):
    """A call for several tokens pushes its specs on its own path; the edit is the same."""
    reference, driver, engine = boot(hf_config, enable_batching=enable_batching)
    seen = _reference_values(reference, lambda x: x + 2.0)
    with torch.no_grad():
        driver.forward(
            TOKENS,
            intervene={HOOK: {"op": "add", "value": 2.0}},
            max_new_tokens=2,
            return_logits=False,
        )
    torch.testing.assert_close(
        engine.norm_output, seen["ln_final.hook_out"][0], atol=1e-5, rtol=1e-5
    )


@pytest.mark.parametrize("hf_config", CONFIGS)
def test_position_edit_acts_on_the_value_the_hook_serves(boot, hf_config):
    def edit(value):
        value = value.clone()
        value[:, [0, 2]] *= 0.5
        return value

    booted = boot(hf_config, enable_position_interventions=True)
    _assert_same_edit(*booted, {"op": "scale", "factor": 0.5, "pos": [0, 2]}, edit)


@pytest.mark.parametrize("enable_batching", [False, True], ids=["compiled", "batched"])
def test_an_edit_does_not_outlast_its_forward(boot, enable_batching):
    _, driver, engine = boot(CONFIGS[0].values[0], enable_batching=enable_batching)
    driver.forward(TOKENS, return_logits=False)
    unedited = engine.norm_output
    driver.forward(TOKENS, intervene={HOOK: {"op": "suppress"}}, return_logits=False)
    assert not torch.equal(engine.norm_output, unedited)
    driver.forward(TOKENS, return_logits=False)
    assert torch.equal(engine.norm_output, unedited)
