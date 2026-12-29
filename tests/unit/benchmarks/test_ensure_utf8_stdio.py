"""Benchmark output must not crash on a non-UTF-8 stdout.

On Windows, output piped or redirected to a file uses the ANSI code page
(cp1252). The first status line containing ⚠ raised UnicodeEncodeError inside
the benchmark, and verify_models wrote a passing model to the registry as
FAILED, with the codec error as its note.
"""

import io
import sys

import pytest

from transformer_lens.benchmarks.utils import ensure_utf8_stdio
from transformer_lens.tools.model_registry import verify_models

STATUS_LINE = "⚠ Could not capture HF reference outputs 🟢 ✓"


def _stream(encoding: str, raw: io.BytesIO | None = None) -> io.TextIOWrapper:
    # newline="\n" keeps the written bytes the same on every platform
    return io.TextIOWrapper(raw or io.BytesIO(), encoding=encoding, newline="\n")


def test_cp1252_stream_cannot_print_status_glyphs():
    """The failure mode on a Windows pipe, before the fix."""
    with pytest.raises(UnicodeEncodeError):
        _stream("cp1252").write(STATUS_LINE)


def test_non_utf8_streams_are_switched_to_utf8(monkeypatch):
    raw_out, raw_err = io.BytesIO(), io.BytesIO()
    stdout, stderr = _stream("cp1252", raw_out), _stream("cp1252", raw_err)
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(sys, "stderr", stderr)

    ensure_utf8_stdio()
    print(STATUS_LINE)
    print(STATUS_LINE, file=sys.stderr)

    for stream, raw in ((stdout, raw_out), (stderr, raw_err)):
        stream.flush()
        assert stream.encoding == "utf-8"
        assert raw.getvalue().decode("utf-8") == STATUS_LINE + "\n"


def test_utf8_streams_and_non_text_wrappers_are_left_alone(monkeypatch):
    stdout = _stream("utf-8")
    stderr = io.StringIO()  # e.g. replaced by a test runner: nothing to reconfigure
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(sys, "stderr", stderr)

    ensure_utf8_stdio()

    assert sys.stdout is stdout and stdout.encoding == "utf-8"
    assert sys.stderr is stderr


def test_verify_models_switches_stdio_before_parsing_arguments(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "transformer_lens.benchmarks.utils.ensure_utf8_stdio", lambda: calls.append("stdio")
    )
    monkeypatch.setattr(sys, "argv", ["verify_models", "--help"])

    with pytest.raises(SystemExit):
        verify_models.main()

    assert calls == ["stdio"]
