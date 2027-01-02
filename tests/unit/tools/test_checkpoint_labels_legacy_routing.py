"""Checkpoint labels follow the same legacy-repo list that boot routing uses."""

from unittest import mock

import pytest

from transformer_lens.model_bridge.sources.tl_legacy import TL_LEGACY_MODEL_NAMES
from transformer_lens.tools.model_registry import checkpoints


def _fake_api(files):
    api = mock.MagicMock()
    api.list_repo_files.return_value = files
    return mock.patch("huggingface_hub.HfApi", return_value=api)


def test_listed_legacy_name_reads_checkpoint_files():
    name = "NeelNanda/GELU_1L512W_C4_Code"
    assert name in TL_LEGACY_MODEL_NAMES
    files = ["checkpoints/m_100.pth", "checkpoints/m_200.pth", "README.md"]
    with _fake_api(files) as api_cls:
        labels, kind = checkpoints.get_checkpoint_labels(name)
    assert (labels, kind) == ([100, 200], "step")
    api_cls.return_value.list_repo_files.assert_called_once_with(name)


@pytest.mark.parametrize(
    "name",
    ["Baidicoot/Llama-3-8B-Instruct-LAT", "NeelNanda/not-a-legacy-repo", "ArthurConmy/other"],
)
def test_unlisted_name_in_legacy_namespace_is_not_checkpointed(name):
    assert name not in TL_LEGACY_MODEL_NAMES
    with _fake_api(["checkpoints/m_100.pth"]) as api_cls:
        with pytest.raises(ValueError, match="not checkpointed"):
            checkpoints.get_checkpoint_labels(name)
    api_cls.return_value.list_repo_files.assert_not_called()
