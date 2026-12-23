"""Unit tests for ``utilities.get_act_name`` shorthand parsing."""

import pytest

from transformer_lens.utilities import get_act_name


@pytest.mark.parametrize(
    "shorthand, expected",
    [
        ("k6", "blocks.6.attn.hook_k"),
        ("pre5", "blocks.5.mlp.hook_pre"),
        ("scale4ln1", "blocks.4.ln1.hook_scale"),
        ("embed", "hook_embed"),
    ],
)
def test_single_word_shorthand(shorthand: str, expected: str):
    assert get_act_name(shorthand) == expected


@pytest.mark.parametrize(
    "shorthand, expected",
    [
        ("resid_pre5", "blocks.5.hook_resid_pre"),
        ("resid_post11", "blocks.11.hook_resid_post"),
        ("attn_out0", "blocks.0.hook_attn_out"),
        ("mlp_out2", "blocks.2.hook_mlp_out"),
        ("attn_scores3", "blocks.3.attn.hook_attn_scores"),
        ("rot_k1", "blocks.1.attn.hook_rot_k"),
        ("mlp_post7", "blocks.7.mlp.hook_post"),
    ],
)
def test_underscored_name_shorthand_reads_the_layer(shorthand: str, expected: str):
    """A name with an underscore takes its trailing digits as the layer, like 'pre5' does."""
    assert get_act_name(shorthand) == expected


@pytest.mark.parametrize("shorthand", ["resid_pre5", "attn_scores3", "mlp_post7"])
def test_shorthand_matches_explicit_layer(shorthand: str):
    name, layer = shorthand.rstrip("0123456789"), int(shorthand[-1])
    assert get_act_name(shorthand) == get_act_name(name, layer)


def test_underscore_before_digits_is_not_a_layer():
    """Digits that follow an underscore belong to the name, not to a layer suffix."""
    assert get_act_name("expert_0_out") == "hook_expert_0_out"
