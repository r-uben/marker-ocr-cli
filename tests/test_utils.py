"""Tests for utility functions.

Input discovery (recursive walk + output-root exclusion) now lives in the shared
``ocr-output-contract`` package and is unit-tested there; the engine-side proof
that discovery excludes the resolved output root lives in
``test_output_contract.py``. What stays here is the marker-specific surface:
file-type detection and size formatting.
"""

from pathlib import Path

import pytest

from marker_ocr.utils import (
    format_actionable_error,
    format_file_size,
    is_image_file,
    is_pdf_file,
    is_supported_file,
    redact_credentials,
)


class TestFileTypeDetection:
    """Tests for file type detection functions."""

    @pytest.mark.parametrize(
        "filename,expected",
        [
            ("test.pdf", True),
            ("test.PDF", True),
            ("document.pdf", True),
            ("test.jpg", False),
            ("test.txt", False),
            ("test", False),
        ],
    )
    def test_is_pdf_file(self, filename: str, expected: bool):
        assert is_pdf_file(Path(filename)) == expected

    @pytest.mark.parametrize(
        "filename,expected",
        [
            ("page_0001.png", True),
            ("page_0002.JPG", True),
            ("scan.tiff", True),
            ("doc.pdf", False),
            ("notes.txt", False),
        ],
    )
    def test_is_image_file(self, filename: str, expected: bool):
        assert is_image_file(Path(filename)) == expected

    @pytest.mark.parametrize(
        "filename,expected",
        [
            ("doc.pdf", True),
            ("page_0002.png", True),
            ("scan.jpeg", True),
            ("notes.txt", False),
        ],
    )
    def test_is_supported_file(self, filename: str, expected: bool):
        assert is_supported_file(Path(filename)) == expected


class TestCredentialRedaction:
    """Tests for credential-safe stderr/error formatting."""

    def test_redacts_common_secret_shapes_and_env_vars(self, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "my-super-secret-env-key")
        raw = (
            "HTTP 401 from https://user:pw@api.example.com/v1 "
            "Authorization: Bearer tok_abc123 "
            "api_key=AIzaSyDummyKeyValue1234567890 "
            "leaked=my-super-secret-env-key"
        )
        redacted = redact_credentials(raw)
        assert "pw" not in redacted
        assert "tok_abc123" not in redacted
        assert "AIzaSyDummyKeyValue1234567890" not in redacted
        assert "my-super-secret-env-key" not in redacted
        assert "HTTP 401" in redacted

    def test_format_actionable_error_is_single_line(self):
        err = RuntimeError(
            "HTTP 503 Service Unavailable\nfinish_reason=SAFETY\napi_key=sk-secret1234567890123456"
        )
        formatted = format_actionable_error(err)
        assert "\n" not in formatted
        assert "HTTP 503" in formatted
        assert "finish_reason=SAFETY" in formatted
        assert "sk-secret1234567890123456" not in formatted


class TestFormatFileSize:
    """Tests for file size formatting."""

    @pytest.mark.parametrize(
        "size_bytes,expected",
        [
            (0, "0.0 B"),
            (500, "500.0 B"),
            (1024, "1.0 KB"),
            (1536, "1.5 KB"),
            (1048576, "1.0 MB"),
            (1073741824, "1.0 GB"),
        ],
    )
    def test_format_file_size(self, size_bytes: int, expected: str):
        assert format_file_size(size_bytes) == expected
