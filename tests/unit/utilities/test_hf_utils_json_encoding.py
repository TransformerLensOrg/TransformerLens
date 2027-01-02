"""JSON files fetched from the Hub must be decoded as UTF-8 whatever the platform default is."""

import builtins
import json
from unittest import mock

import pytest

from transformer_lens.utilities import hf_utils

NON_ASCII = "café → 日本"


@pytest.fixture
def cp1252_default_open():
    """Make open() behave as on a cp1252 locale when no encoding is passed."""
    real_open = builtins.open

    def locale_open(file, mode="r", *args, **kwargs):
        if "b" not in mode and kwargs.get("encoding") is None and not args[1:2]:
            kwargs["encoding"] = "cp1252"
        return real_open(file, mode, *args, **kwargs)

    with mock.patch.object(hf_utils, "open", locale_open, create=True):
        yield


def test_download_file_from_hf_decodes_json_as_utf8(tmp_path, cp1252_default_open):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"note": NON_ASCII}, ensure_ascii=False), encoding="utf-8")
    with mock.patch.object(hf_utils, "hf_hub_download", return_value=str(path)):
        loaded = hf_utils.download_file_from_hf("repo", "config.json")
    assert loaded == {"note": NON_ASCII}


def test_fast_tokenizer_config_decoded_as_utf8(tmp_path, cp1252_default_open):
    config = tmp_path / "tokenizer_config.json"
    config.write_text(json.dumps({"bos_token": NON_ASCII}, ensure_ascii=False), encoding="utf-8")
    tok_file = tmp_path / "tokenizer.json"
    tok_file.write_text("{}", encoding="utf-8")
    captured = {}

    class FakeTokenizer:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    with mock.patch.object(
        hf_utils, "hf_hub_download", side_effect=[str(tok_file), str(config)]
    ), mock.patch("transformers.PreTrainedTokenizerFast", FakeTokenizer):
        hf_utils._fast_tokenizer_from_file("repo")
    assert captured["bos_token"] == NON_ASCII
