"""Stateful models refuse right-padded prompts in generation; left padding stays exact."""

import copy

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    AutoModelForCausalLM,
    BambaConfig,
    FalconMambaConfig,
    Mamba2Config,
    MambaConfig,
    NemotronHConfig,
    PreTrainedTokenizerFast,
)
from transformers.models.olmo_hybrid import OlmoHybridConfig

from transformer_lens.model_bridge.sources import build_bridge_from_module

VOCAB = 64
PAD = 0
NEW_TOKENS = 5
SPECIAL = dict(pad_token_id=PAD, bos_token_id=1, eos_token_id=2)


def _tokenizer():
    vocab = {"<pad>": PAD, "<bos>": 1, "<eos>": 2, **{f"w{i}": i for i in range(3, VOCAB)}}
    backend = Tokenizer(WordLevel(vocab, unk_token="<pad>"))
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, bos_token="<bos>", eos_token="<eos>", pad_token="<pad>"
    )


def _mamba_kwargs():
    return dict(
        vocab_size=VOCAB,
        hidden_size=32,
        state_size=8,
        num_hidden_layers=2,
        expand=2,
        time_step_rank=4,
        conv_kernel=4,
        **SPECIAL,
    )


CONFIGS = {
    "mamba": lambda: MambaConfig(**_mamba_kwargs()),
    "falcon_mamba": lambda: FalconMambaConfig(**_mamba_kwargs()),
    "mamba2": lambda: Mamba2Config(
        vocab_size=VOCAB,
        hidden_size=32,
        num_hidden_layers=2,
        state_size=16,
        expand=2,
        head_dim=16,
        num_heads=4,
        n_groups=2,
        conv_kernel=4,
        chunk_size=8,
        **SPECIAL,
    ),
    "bamba": lambda: BambaConfig(
        vocab_size=VOCAB,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        attn_layer_indices=[1],
        mamba_n_heads=8,
        mamba_d_state=16,
        mamba_chunk_size=16,
        **SPECIAL,
    ),
    "nemotron_h": lambda: NemotronHConfig(
        vocab_size=VOCAB,
        hidden_size=64,
        layers_block_type=["mamba", "attention", "mamba", "mlp"],
        num_attention_heads=4,
        num_key_value_heads=2,
        ssm_state_size=16,
        mamba_num_heads=4,
        mamba_head_dim=16,
        n_groups=2,
        conv_kernel=4,
        expand=2,
        intermediate_size=128,
        chunk_size=256,
        **SPECIAL,
    ),
    "olmo_hybrid": lambda: OlmoHybridConfig(
        vocab_size=VOCAB,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        **SPECIAL,
    ),
}


@pytest.fixture(scope="module", params=list(CONFIGS))
def models(request):
    config = CONFIGS[request.param]()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(config, attn_implementation="eager")
        model = model.float().eval()
        # Default init decodes one repeated token, which would hide divergence.
        with torch.no_grad():
            for param in model.parameters():
                param.add_(0.2 * torch.randn_like(param))
    reference = copy.deepcopy(model)
    bridge = build_bridge_from_module(
        model,
        type(model).__name__,
        hf_config=config,
        device="cpu",
        tokenizer=_tokenizer(),
    ).eval()
    assert bridge.cfg.is_stateful
    return bridge, reference


LONG = [25, 13, 41, 7, 56, 30, 9, 47, 18]
SHORT = [8, 12, 30, 44, 21]
N_PAD = len(LONG) - len(SHORT)
RIGHT = torch.tensor([LONG, SHORT + [PAD] * N_PAD])
LEFT = torch.tensor([LONG, [PAD] * N_PAD + SHORT])
RIGHT_MASK = (RIGHT != PAD).long()
LEFT_MASK = (LEFT != PAD).long()


def _generate(bridge, prompt, **kwargs):
    with torch.no_grad():
        return bridge.generate(
            prompt,
            max_new_tokens=NEW_TOKENS,
            do_sample=False,
            stop_at_eos=False,
            verbose=False,
            use_past_kv_cache=True,
            return_type="tokens",
            output_logits=True,
            **kwargs,
        )


@pytest.mark.parametrize(
    "kwargs",
    [{"attention_mask": RIGHT_MASK}, {"padding_side": "right"}],
    ids=["explicit_mask", "padding_side"],
)
def test_right_padded_prompt_raises(models, kwargs):
    bridge, _ = models
    with pytest.raises(ValueError, match="Right-padded prompts are not supported on stateful"):
        _generate(bridge, RIGHT, **kwargs)


def _stream(bridge, prompt, **kwargs):
    with torch.no_grad():
        chunks = list(
            bridge.generate_stream(
                prompt,
                max_new_tokens=NEW_TOKENS,
                max_tokens_per_yield=NEW_TOKENS,
                do_sample=False,
                stop_at_eos=False,
                verbose=False,
                return_type="tokens",
                **kwargs,
            )
        )
    return torch.cat(chunks, dim=-1)


@pytest.mark.parametrize(
    "kwargs",
    [{"attention_mask": RIGHT_MASK}, {"padding_side": "right"}],
    ids=["explicit_mask", "padding_side"],
)
def test_right_padded_prompt_raises_in_generate_stream(models, kwargs):
    bridge, _ = models
    with pytest.raises(ValueError, match="Right-padded prompts are not supported on stateful"):
        _stream(bridge, RIGHT, **kwargs)


CONTROLS = {
    "unpadded": (torch.tensor([LONG]), {}),
    "all_ones_mask": (
        torch.tensor([LONG]),
        {"attention_mask": torch.ones(1, len(LONG), dtype=torch.long)},
    ),
    "left_mask": (LEFT, {"attention_mask": LEFT_MASK}),
    "left_padding_side": (LEFT, {"padding_side": "left"}),
}


@pytest.mark.parametrize("case", list(CONTROLS))
def test_unpadded_and_left_padded_match_hf(models, case):
    bridge, reference = models
    prompt, kwargs = CONTROLS[case]
    hf_mask = kwargs.get("attention_mask", (prompt != PAD).long())
    result = _generate(bridge, prompt, **kwargs)
    with torch.no_grad():
        expected = reference.generate(
            prompt,
            attention_mask=hf_mask,
            max_new_tokens=NEW_TOKENS,
            do_sample=False,
            eos_token_id=[],
            pad_token_id=PAD,
            return_dict_in_generate=True,
            output_logits=True,
        )
    assert expected.sequences[:, -NEW_TOKENS:].unique().numel() > 1, "degenerate model"
    assert torch.equal(result.sequences, expected.sequences)
    for actual, reference_logits in zip(result.logits, expected.logits):
        torch.testing.assert_close(actual, reference_logits, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("case", list(CONTROLS))
def test_generate_stream_matches_generate_without_right_padding(models, case):
    bridge, _ = models
    prompt, kwargs = CONTROLS[case]
    expected = _generate(bridge, prompt, **kwargs).sequences
    assert torch.equal(_stream(bridge, prompt, **kwargs), expected)
