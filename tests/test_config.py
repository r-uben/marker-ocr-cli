"""Tests for configuration module."""

import pytest

from marker_ocr.config import Config


class TestConfigDefaults:
    """Tests for default configuration values."""

    def test_default_pages_none(self):
        config = Config()
        assert config.pages is None

    def test_default_force_ocr_false(self):
        config = Config()
        assert config.force_ocr is False

    def test_default_max_file_size(self):
        config = Config()
        assert config.max_file_size_mb == 500.0

    def test_default_output_format(self):
        config = Config()
        assert config.output_format == "markdown"

    def test_default_quiet(self):
        config = Config()
        assert config.quiet is False

    def test_default_verbose(self):
        config = Config()
        assert config.verbose is False

    def test_default_model_none_resolves_to_marker(self):
        config = Config()
        assert config.model is None
        assert config.resolved_model == "marker"


class TestConfigCustom:
    """Tests for custom configuration."""

    def test_custom_pages(self):
        config = Config(pages="0-5")
        assert config.pages == "0-5"

    def test_custom_force_ocr(self):
        config = Config(force_ocr=True)
        assert config.force_ocr is True

    def test_custom_model(self):
        config = Config(model="marker-custom")
        assert config.resolved_model == "marker-custom"

    def test_from_env_returns_defaults(self, monkeypatch):
        monkeypatch.delenv("MARKER_MODEL", raising=False)
        monkeypatch.delenv("TORCH_DEVICE", raising=False)
        config = Config.from_env()
        assert config.pages is None
        assert config.resolved_model == "marker"

    def test_from_env_reads_marker_model(self, monkeypatch):
        monkeypatch.setenv("MARKER_MODEL", "marker-v2")
        config = Config.from_env()
        assert config.resolved_model == "marker-v2"

    def test_invalid_page_range_raises(self):
        with pytest.raises(ValueError, match="Invalid page range"):
            Config(pages="5-2").parse_page_range()
        with pytest.raises(ValueError):
            Config(pages="-1").parse_page_range()


class TestConfigFileValidation:
    """Tests for file validation."""

    def test_validate_file_size_passes(self, tmp_path):
        config = Config()
        test_file = tmp_path / "small.txt"
        test_file.write_text("small content")
        config.validate_file_size(test_file)

    def test_validate_file_size_raises_for_large_file(self, tmp_path):
        config = Config(max_file_size_mb=0.0001)
        test_file = tmp_path / "large.txt"
        test_file.write_text("x" * 1000)
        with pytest.raises(ValueError, match="exceeds maximum"):
            config.validate_file_size(test_file)
