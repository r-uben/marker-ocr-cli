"""Configuration management for Marker OCR CLI."""

import os
from dataclasses import dataclass
from pathlib import Path

#: Default model identifier recorded in metadata (Marker's Surya + Texify stack).
DEFAULT_MODEL = "marker"


@dataclass
class Config:
    """Configuration settings for Marker OCR."""

    # Processing
    model: str | None = None
    pages: str | None = None
    force_ocr: bool = False
    device: str | None = None
    max_file_size_mb: float = 500.0

    # Output
    output_format: str = "markdown"
    output_dir: Path | None = None
    verbose: bool = False
    quiet: bool = False

    @property
    def resolved_model(self) -> str:
        """Return the effective model identifier for metadata and fingerprinting."""
        if self.model and self.model.strip():
            return self.model.strip()
        return DEFAULT_MODEL

    def apply_device(self) -> None:
        """Set TORCH_DEVICE env var before Marker imports.

        Must be called before any marker imports so that Marker's Settings
        picks up the override. On macOS/MPS, defaults to cpu because Surya's
        layout model crashes on Apple Metal.
        """
        if self.device:
            os.environ["TORCH_DEVICE"] = self.device
        elif not os.environ.get("TORCH_DEVICE"):
            # MPS is broken for Surya — default to cpu on Apple Silicon
            import platform

            if platform.processor() == "arm" or platform.machine() == "arm64":
                os.environ["TORCH_DEVICE"] = "cpu"

    def parse_page_range(self) -> list[int] | None:
        """Parse --pages string into list of ints for Marker's page_range."""
        if not self.pages:
            return None

        pages: list[int] = []
        for part in self.pages.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                start_str, end_str = part.split("-", 1)
                start, end = int(start_str), int(end_str)
                if start < 0 or end < start:
                    raise ValueError(f"Invalid page range: {part!r}")
                pages.extend(range(start, end + 1))
            else:
                page_idx = int(part)
                if page_idx < 0:
                    raise ValueError(f"Invalid page index: {part!r}")
                pages.append(page_idx)
        return sorted(set(pages))

    def to_marker_config(self) -> dict:
        """Build config dict for Marker's PdfConverter.

        ``paginate_output`` is forced on so the rendered whole-document markdown
        carries marker's per-page boundary markers (``{page_id}`` + a rule). We
        split on those to recover per-page text and re-emit it under the
        canonical ``## Page N`` headers required by the output contract.
        """
        config: dict = {"paginate_output": True}
        page_range = self.parse_page_range()
        if page_range is not None:
            config["page_range"] = page_range
        if self.force_ocr:
            config["force_ocr"] = True
        return config

    @classmethod
    def from_env(cls) -> "Config":
        """Load configuration from environment variables (defaults if unset)."""
        model = os.environ.get("MARKER_MODEL") or None
        device = os.environ.get("TORCH_DEVICE") or None
        return cls(model=model, device=device)

    def validate_file_size(self, file_path: Path) -> None:
        """Validate file size is within limits."""
        file_size_mb = file_path.stat().st_size / (1024 * 1024)
        if file_size_mb > self.max_file_size_mb:
            raise ValueError(
                f"File size ({file_size_mb:.2f} MB) exceeds maximum "
                f"allowed size ({self.max_file_size_mb} MB)"
            )
