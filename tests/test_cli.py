"""Tests for CLI module."""

import shutil

import pytest
from click.testing import CliRunner

from marker_ocr import __version__
from marker_ocr.cli import cli, main


@pytest.fixture
def runner():
    return CliRunner()


class TestCLIBasics:
    """Tests for basic CLI functionality."""

    def test_cli_help(self, runner):
        result = runner.invoke(cli, ["--help"])
        assert result.exit_code == 0
        assert "Marker OCR" in result.output

    def test_cli_version(self, runner):
        result = runner.invoke(cli, ["--version"])
        assert result.exit_code == 0
        assert __version__ in result.output

    def test_cli_shows_options(self, runner):
        result = runner.invoke(cli, ["--help"])
        assert result.exit_code == 0
        assert "--output" in result.output
        assert "--output-dir" in result.output
        assert "--model" in result.output
        assert "--dry-run" in result.output
        assert "--quiet" in result.output
        assert "--verbose" in result.output
        assert "--pages" in result.output
        assert "--force-ocr" in result.output
        assert "--reprocess" in result.output


class TestDryRun:
    """Tests for --dry-run mode."""

    def test_dry_run_single_file(self, runner, sample_pdf):
        result = runner.invoke(cli, [str(sample_pdf), "--dry-run"])
        assert result.exit_code == 0
        assert "dry run" in result.output.lower()

    def test_dry_run_directory(self, runner, tmp_path, sample_pdf):
        target = tmp_path / "docs"
        target.mkdir()
        shutil.copy(sample_pdf, target / "test.pdf")
        result = runner.invoke(cli, [str(target), "--dry-run"])
        assert result.exit_code == 0

    def test_dry_run_no_model_loading(self, runner, sample_pdf):
        result = runner.invoke(cli, [str(sample_pdf), "--dry-run"])
        assert result.exit_code == 0


class TestProcessCommand:
    """Tests for file processing."""

    def test_process_missing_file(self, runner):
        result = runner.invoke(cli, ["nonexistent.pdf"])
        assert result.exit_code != 0

    def test_missing_input_path_is_usage_error(self, runner):
        # A bare invocation with no INPUT_PATH (and no --info) must be a usage
        # error (exit 2), not a successful nested --help (exit 0).
        result = runner.invoke(cli, [])
        assert result.exit_code != 0
        assert "INPUT_PATH" in result.output

    def test_quiet_missing_input_path_is_usage_error(self, runner):
        # Even under --quiet a missing INPUT_PATH must fail, not silently exit 0.
        result = runner.invoke(cli, ["--quiet"])
        assert result.exit_code != 0


class TestConsoleEntryPoint:
    """The packaged ``marker-ocr`` binary (main()) must honour the exit policy.

    ROUND-2 BLOCKER: the prior main() intercepted the bare no-arg case and
    rewrote it to ``cli(['--help'])`` (exit 0), so the shipped binary returned
    success on missing required input. The CLI tests above bypass main() by
    invoking ``cli`` directly, so they could not catch it. These exercise main()
    via the real argv path (SystemExit carries the process exit code).
    """

    def test_main_bare_no_arg_exits_nonzero(self, monkeypatch):
        # No args at all: missing INPUT_PATH must be a nonzero exit, not 0.
        monkeypatch.setattr("sys.argv", ["marker-ocr"])
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code not in (0, None)

    def test_main_flag_without_input_exits_nonzero(self, monkeypatch):
        # A flag but no INPUT_PATH must also fail (scripting contract).
        monkeypatch.setattr("sys.argv", ["marker-ocr", "--force-ocr"])
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code not in (0, None)

    def test_main_help_exits_zero(self, monkeypatch):
        # --help is an explicit success path and must stay exit 0.
        monkeypatch.setattr("sys.argv", ["marker-ocr", "--help"])
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 0

    def test_main_info_exits_zero(self, monkeypatch):
        # --info is a success path even with no INPUT_PATH.
        monkeypatch.setattr("sys.argv", ["marker-ocr", "--info"])
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code in (0, None)


class TestInfoFlag:
    """Tests for --info flag."""

    def test_info_shows_system_info(self, runner):
        result = runner.invoke(cli, ["--info", "."])
        assert result.exit_code == 0
        assert "System Information" in result.output
        assert "Python" in result.output


class TestQuietMode:
    """Tests for --quiet mode."""

    def test_quiet_dry_run(self, runner, sample_pdf):
        result = runner.invoke(cli, [str(sample_pdf), "--dry-run", "--quiet"])
        assert "Marker OCR" not in result.output


class TestHomogeneousCLI:
    """Tests for fleet-uniform CLI flags, image-dir support, and stderr errors."""

    def test_dry_run_image_directory(self, runner, tmp_path):
        from PIL import Image

        img_dir = tmp_path / "pages"
        img_dir.mkdir()
        Image.new("RGB", (10, 10)).save(img_dir / "page_0001.png")
        Image.new("RGB", (10, 10)).save(img_dir / "page_0002.png")

        result = runner.invoke(cli, [str(img_dir), "--dry-run"])
        assert result.exit_code == 0
        assert "page_0001.png" in result.output
        assert "page_0002.png" in result.output

    def test_unsupported_single_file_writes_stderr_and_exits_nonzero(self, runner, tmp_path):
        bad = tmp_path / "notes.txt"
        bad.write_text("hello")
        result = runner.invoke(cli, [str(bad), "--quiet"])
        assert result.exit_code != 0
        assert result.stdout == ""
        assert "Unsupported file type" in result.stderr

    def test_output_alias_and_model_flag_plumbed_end_to_end(self, runner, tmp_path, monkeypatch):
        from unittest.mock import MagicMock, patch

        from PIL import Image

        from marker_ocr.processor import OCRProcessor

        img_dir = tmp_path / "pages"
        img_dir.mkdir()
        Image.new("RGB", (10, 10)).save(img_dir / "page_0002.png")
        out_dir = tmp_path / "custom_out"

        def fake_convert(path_str: str) -> MagicMock:
            out = MagicMock()
            out.markdown = "\n\n{0}" + ("-" * 48) + "\n\nPage 2 OCR text"
            out.images = {}
            return out

        with (
            patch.object(OCRProcessor, "_load_models"),
            patch.object(OCRProcessor, "_get_converter", return_value=fake_convert),
        ):
            result = runner.invoke(
                cli,
                [
                    str(img_dir),
                    "--output",
                    str(out_dir),
                    "--model",
                    "marker-custom",
                    "-q",
                    "-v",
                ],
            )

        assert result.exit_code == 0
        expected_md = out_dir / "page_0002_png" / "page_0002.md"
        assert expected_md.exists()
        assert result.stdout.strip() == str(expected_md)
        import json

        meta = json.loads((out_dir / "page_0002_png" / "metadata.json").read_text())
        assert meta["model"] == "marker-custom"

    def test_partial_image_dir_failure_preserves_good_pages_and_redacts_stderr(
        self, runner, tmp_path, monkeypatch
    ):
        from unittest.mock import MagicMock, patch

        from PIL import Image

        from marker_ocr.processor import OCRProcessor

        monkeypatch.setenv("GEMINI_API_KEY", "secret-key-must-never-leak")
        img_dir = tmp_path / "pages"
        img_dir.mkdir()
        Image.new("RGB", (10, 10)).save(img_dir / "page_0001.png")
        Image.new("RGB", (10, 10)).save(img_dir / "page_0002.png")
        out_dir = tmp_path / "out"

        def fake_convert(path_str: str) -> MagicMock:
            if path_str.endswith("page_0002.png"):
                raise RuntimeError(
                    "HTTP 503 finish_reason=SAFETY key=secret-key-must-never-leak\n"
                    "Bearer tok_leak_123"
                )
            out = MagicMock()
            out.markdown = "\n\n{0}" + ("-" * 48) + "\n\nPage 1 text"
            out.images = {}
            return out

        with (
            patch.object(OCRProcessor, "_load_models"),
            patch.object(OCRProcessor, "_get_converter", return_value=fake_convert),
        ):
            result = runner.invoke(
                cli,
                [str(img_dir), "-o", str(out_dir), "-q"],
            )

        assert result.exit_code == 1
        # Succeeded page is preserved on disk and emitted on stdout under -q
        good_md = out_dir / "page_0001_png" / "page_0001.md"
        bad_md = out_dir / "page_0002_png" / "page_0002.md"
        assert good_md.exists()
        assert not bad_md.exists()
        assert result.stdout.strip() == str(good_md)
        # Clean structured error on last line of stderr, no leaked secrets
        last_line = result.stderr.strip().splitlines()[-1]
        assert "page_0002.png" in last_line
        assert "HTTP 503" in last_line
        assert "finish_reason=SAFETY" in last_line
        assert "secret-key-must-never-leak" not in result.stderr
        assert "tok_leak_123" not in result.stderr
