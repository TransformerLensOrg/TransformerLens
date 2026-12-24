"""Pattern patching refuses attention bridges whose hook_pattern fires after HF consumed it."""

import importlib
import pkgutil
from functools import partial
from typing import Any, Callable, Dict, List, Type

import pytest
import torch
from transformers import AutoModelForCausalLM, GPT2Config, NanoChatConfig

from transformer_lens import patching
from transformer_lens.config import TransformerBridgeConfig
from transformer_lens.model_bridge import (
    TransformerBridge,
    generalized_components,
    supported_architectures,
)
from transformer_lens.model_bridge.generalized_components.attention import (
    AttentionBridge,
)
from transformer_lens.model_bridge.sources import build_bridge_from_module

CLEAN = torch.tensor([[1, 2, 3, 4, 5, 6]])
CORRUPT = torch.tensor([[7, 8, 9, 10, 11, 12]])

PATTERN_ENTRY_POINTS: Dict[str, Callable[..., Any]] = {
    "pattern_all_pos": patching.get_act_patch_attn_head_pattern_all_pos,
    "pattern_by_pos": patching.get_act_patch_attn_head_pattern_by_pos,
    "pattern_dest_src_pos": patching.get_act_patch_attn_head_pattern_dest_src_pos,
    "head_all_pos_every": patching.get_act_patch_attn_head_all_pos_every,
    "head_by_pos_every": patching.get_act_patch_attn_head_by_pos_every,
    "generic_pattern": partial(
        patching.generic_activation_patch,
        patch_setter=patching.layer_head_pattern_patch_setter,
        activation_name="pattern",
        index_axis_names=("layer", "head_index"),
    ),
}

ATTN_SCORES = partial(
    patching.generic_activation_patch,
    patch_setter=patching.layer_head_pattern_patch_setter,
    activation_name="attn_scores",
    index_axis_names=("layer", "head_index"),
)


def _metric(logits: torch.Tensor) -> torch.Tensor:
    return logits[0, -1, 0] - logits[0, -1, 1]


def _hf_bridge(architecture: str, config):
    config._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        hf = AutoModelForCausalLM.from_config(config).eval()
    return build_bridge_from_module(hf, architecture, hf_config=config, device="cpu").eval()


@pytest.fixture(scope="module")
def nanochat():
    # initializer_range widened so the attention is far from uniform and patches move the metric.
    config = NanoChatConfig(
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        intermediate_size=32,
        max_position_embeddings=32,
        vocab_size=32,
        initializer_range=0.5,
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=1,
    )
    return _hf_bridge("NanoChatForCausalLM", config)


@pytest.fixture(scope="module")
def gpt2():
    config = GPT2Config(
        n_embd=16, n_layer=2, n_head=4, n_positions=32, vocab_size=32, initializer_range=0.5
    )
    return _hf_bridge("GPT2LMHeadModel", config)


@pytest.fixture(scope="module")
def native():
    cfg = TransformerBridgeConfig(
        n_layers=2, d_model=16, n_ctx=8, d_head=4, n_heads=4, d_vocab=32, act_fn="gelu"
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        return TransformerBridge.boot_native(cfg).eval()


def _count_forwards(model) -> list:
    calls: list = []
    model.register_forward_pre_hook(lambda module, args: calls.append(1))
    return calls


@pytest.mark.parametrize("entry", list(PATTERN_ENTRY_POINTS))
@torch.no_grad()
def test_pattern_patching_refuses_delegating_attention(nanochat, entry):
    _, cache = nanochat.run_with_cache(CLEAN)
    calls = _count_forwards(nanochat)
    try:
        with pytest.raises(
            ValueError,
            match=r"blocks\.0\.attn\.hook_pattern.*attention pattern cannot be patched",
        ):
            PATTERN_ENTRY_POINTS[entry](nanochat, CORRUPT, cache, _metric)
    finally:
        nanochat._forward_pre_hooks.clear()
    assert calls == []


@torch.no_grad()
def test_attn_scores_patching_refuses_delegating_attention(nanochat):
    _, cache = nanochat.run_with_cache(CLEAN)
    with pytest.raises(ValueError, match=r"hook_attn_scores.*attention scores cannot be patched"):
        ATTN_SCORES(nanochat, CORRUPT, cache, _metric)


@pytest.mark.parametrize("entry", list(PATTERN_ENTRY_POINTS))
@pytest.mark.parametrize("model_name", ["gpt2", "native"])
@torch.no_grad()
def test_pattern_patching_still_moves_the_metric_where_writable(request, model_name, entry):
    model = request.getfixturevalue(model_name)
    _, cache = model.run_with_cache(CLEAN)
    baseline = _metric(model(CORRUPT))
    result = PATTERN_ENTRY_POINTS[entry](model, CORRUPT, cache, _metric)
    if entry.endswith("_every"):
        result = result[-1]
    assert (result - baseline).abs().max() > 1e-2


@torch.no_grad()
def test_attn_scores_patching_still_moves_the_metric_on_reimplemented_attention(gpt2):
    _, cache = gpt2.run_with_cache(CLEAN)
    baseline = _metric(gpt2(CORRUPT))
    assert (ATTN_SCORES(gpt2, CORRUPT, cache, _metric) - baseline).abs().max() > 1e-2


@torch.no_grad()
def test_attn_scores_patching_refuses_native_attention(native):
    """Native attention hooks the pattern inside its computation, but not the scores."""
    _, cache = native.run_with_cache(CLEAN)
    with pytest.raises(ValueError, match="attention scores cannot be patched"):
        ATTN_SCORES(native, CORRUPT, cache, _metric)


# Whether each bridge's forward computes attention itself (True) or runs the wrapped module whole.
COMPUTES_ATTENTION_ITSELF = {
    "generalized_components.alibi_joint_qkv_attention.ALiBiJointQKVAttentionBridge": True,
    "generalized_components.attention.AttentionBridge": False,
    "generalized_components.bloom_attention.BloomAttentionBridge": True,
    "generalized_components.codegen_attention.CodeGenAttentionBridge": True,
    "generalized_components.glm_moe_dsa_attention.GlmMoeDsaAttentionBridge": True,
    "generalized_components.joint_qkv_attention.JointQKVAttentionBridge": True,
    "generalized_components.joint_qkv_position_embeddings_attention."
    "JointQKVPositionEmbeddingsAttentionBridge": True,
    "generalized_components.mla_attention.MLAAttentionBridge": True,
    "generalized_components.mpt_alibi_attention.MPTALiBiAttentionBridge": True,
    "generalized_components.position_embeddings_attention.PositionEmbeddingsAttentionBridge": True,
    "generalized_components.t5gemma2_merged_attention.T5Gemma2MergedAttentionBridge": False,
    "supported_architectures.baichuan._BaichuanAttentionBridge": True,
    "supported_architectures.bitnet._BitNetAttentionBridge": True,
    "supported_architectures.cohere._Cohere2AttentionBridge": True,
    "supported_architectures.dinov2._Dinov2AttentionBridge": True,
    "supported_architectures.exaone4._Exaone4AttentionBridge": True,
    "supported_architectures.internlm2._InternLM2AttentionBridge": True,
    "supported_architectures.jetmoe._JetMoeAttentionBridge": False,
    "supported_architectures.llada._LLaDAAttentionBridge": True,
    "supported_architectures.llada2_moe._LLaDA2FusedAttentionBridge": False,
    "supported_architectures.minicpm._MiniCPMAttentionBridge": True,
    "supported_architectures.neo._GPTNeoAttentionBridge": True,
    "supported_architectures.openai_gpt._OpenAIGPTJointQKVAttentionBridge": True,
    "supported_architectures.opt._OptAttentionBridge": True,
    "supported_architectures.pretrain.NativeForwardAttentionBridge": False,
    "supported_architectures.smollm3._SmolLM3AttentionBridge": True,
    "supported_architectures.xglm._XGLMAttentionBridge": True,
}

_PREFIX = "transformer_lens.model_bridge."


def _library_attention_bridges() -> Dict[str, Type[AttentionBridge]]:
    for package in (generalized_components, supported_architectures):
        for module in pkgutil.iter_modules(package.__path__):
            importlib.import_module(f"{package.__name__}.{module.name}")
    found: Dict[str, Type[AttentionBridge]] = {}
    pending: List[Type[AttentionBridge]] = [AttentionBridge]
    while pending:
        cls = pending.pop()
        pending.extend(cls.__subclasses__())
        if cls.__module__.startswith(_PREFIX):
            found[f"{cls.__module__[len(_PREFIX):]}.{cls.__qualname__}"] = cls
    return found


def test_every_attention_bridge_declares_whether_it_computes_attention():
    """Super()-wrapping forwards inherit their parent's value; a new bridge must be classified."""
    found = _library_attention_bridges()
    unclassified = sorted(set(found) - set(COMPUTES_ATTENTION_ITSELF))
    assert not unclassified, (
        f"Unclassified attention bridges {unclassified}: decide whether each one's forward "
        "computes attention itself (set computes_attention_itself = True on it or a base) or "
        "runs the wrapped module whole, then add it to COMPUTES_ATTENTION_ITSELF."
    )
    assert sorted(found) == sorted(COMPUTES_ATTENTION_ITSELF)
    for name, cls in found.items():
        assert cls.computes_attention_itself is COMPUTES_ATTENTION_ITSELF[name], name
