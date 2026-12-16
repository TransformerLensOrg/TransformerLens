"""Generation edge cases: tokenizer-less EOS, BOS-only right padding, argument validation."""

import copy

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from transformer_lens.model_bridge.sources import build_bridge_from_module
from transformer_lens.utilities.logits_utils import sample_logits


@pytest.fixture(scope="module")
def bridge():
    cfg = GPT2Config(vocab_size=32, n_positions=32, n_embd=16, n_layer=2, n_head=2)
    cfg._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = GPT2LMHeadModel(cfg).eval()
    return build_bridge_from_module(
        model, "GPT2LMHeadModel", hf_config=cfg, dtype=torch.float32, device="cpu"
    ).eval()


# With this seed, greedy decoding continues [4, 5, 6] with 6, EOS and never emits EOS
# from [1, 2, 3].
EOS = 7


@pytest.fixture(scope="module")
def eos_bridge_and_reference():
    cfg = GPT2Config(
        vocab_size=50,
        n_positions=32,
        n_embd=16,
        n_layer=1,
        n_head=2,
        bos_token_id=EOS,
        eos_token_id=EOS,
        pad_token_id=EOS,
    )
    cfg._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        model = GPT2LMHeadModel(cfg).eval()
        # Re-draw the weights so the greedy outputs above do not depend on the
        # library's init scheme (GPT-2's changed in huggingface/transformers#47459).
        torch.manual_seed(360)
        with torch.no_grad():
            for param in model.parameters():
                if param.dim() > 1:
                    param.normal_(mean=0.0, std=0.02)
    reference = copy.deepcopy(model)
    bridge = build_bridge_from_module(
        model, "GPT2LMHeadModel", hf_config=cfg, tokenizer=None, device="cpu"
    )
    assert bridge.tokenizer is None
    return bridge, reference


def test_hf_generate_without_tokenizer_stops_on_model_eos(eos_bridge_and_reference):
    bridge, reference = eos_bridge_and_reference
    prompt = torch.tensor([[4, 5, 6]])
    out = bridge.hf_generate(prompt, max_new_tokens=6, do_sample=False, return_type="tokens")
    with torch.no_grad():
        expected = reference.generate(prompt, max_new_tokens=6, do_sample=False)
    assert expected.shape[1] < prompt.shape[1] + 6 and expected[0, -1] == EOS
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


def test_hf_generate_without_tokenizer_pads_finished_rows(eos_bridge_and_reference):
    bridge, reference = eos_bridge_and_reference
    prompt = torch.tensor([[1, 2, 3], [4, 5, 6]])
    out = bridge.hf_generate(prompt, max_new_tokens=6, do_sample=False, return_type="tokens")
    with torch.no_grad():
        expected = reference.generate(prompt, max_new_tokens=6, do_sample=False)
    assert (expected[0] != EOS).all()
    assert expected[1, 5] == EOS and (expected[1, 6:] == EOS).all()
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.fixture()
def shared_bos_pad_bridge(bridge, monkeypatch):
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"<bos-pad>": 0, "<unk>": 1}, unk_token="<unk>")),
        bos_token="<bos-pad>",
        pad_token="<bos-pad>",
        unk_token="<unk>",
    )
    monkeypatch.setattr(bridge, "tokenizer", tokenizer)
    return bridge


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("batched", [False, True])
def test_right_padded_bos_only_prompt_logits_match_unpadded(shared_bos_pad_bridge, cached, batched):
    bridge = shared_bos_pad_bridge
    tokens = torch.tensor([[0, 0, 0], [0, 3, 4]]) if batched else torch.tensor([[0]])
    opts = dict(
        max_new_tokens=3,
        do_sample=False,
        stop_at_eos=False,
        verbose=False,
        use_past_kv_cache=cached,
        output_logits=True,
    )
    result = bridge.generate(tokens, padding_side="right", prepend_bos=True, **opts)
    assert len(result.logits) == 3
    prompts = [torch.tensor([[0]])] + ([tokens[1:]] if batched else [])
    for row, prompt in enumerate(prompts):
        reference = bridge.generate(prompt, **opts)
        assert torch.equal(result.sequences[row, -3:], reference.sequences[0, -3:])
        for actual, expected in zip(result.logits, reference.logits):
            torch.testing.assert_close(actual[row], expected[0], rtol=1e-5, atol=1e-6)


def test_position_ids_with_trailing_dim_raise_before_forward(bridge, monkeypatch):
    # Batch and length both match the prompt, so only the rank check can reject this.
    def fail(*args, **kwargs):
        pytest.fail("invalid positions must be rejected before forward")

    monkeypatch.setattr(bridge, "forward", fail)
    with pytest.raises(ValueError, match="position_ids must have shape"):
        bridge.generate(
            torch.tensor([[1, 2, 3]]),
            position_ids=torch.ones(1, 3, 1, dtype=torch.long),
            verbose=False,
        )


@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_sample_logits_checks_top_p_when_top_k_is_set(temperature):
    with pytest.raises(AssertionError, match=r"top_p has to be in \(0, 1\]"):
        sample_logits(torch.randn(1, 4), top_k=2, top_p=1.5, temperature=temperature)
