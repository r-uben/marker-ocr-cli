"""Utility functions for Marker OCR CLI.

Input discovery is owned by the shared ``ocr-output-contract`` package
(:func:`ocr_output_contract.iter_input_files`), which excludes the resolved
output root from the scan. This module keeps only the marker-specific helpers:
file-type checks, size formatting, page counting, logging setup, and
credential-safe error formatting.
"""

import logging
import os
import re
from pathlib import Path

logger = logging.getLogger(__name__)

# Supported input file extensions (lower-case, leading dot) handed to the
# contract's discovery primitive. Marker supports PDFs and standard raster images.
SUPPORTED_IMAGES = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tiff", ".tif"}
SUPPORTED_DOCUMENTS = {".pdf"}
SUPPORTED_EXTENSIONS = SUPPORTED_IMAGES | SUPPORTED_DOCUMENTS

_REDACTED = "***"
_USERINFO_RE = re.compile(r"(?P<scheme>[A-Za-z][A-Za-z0-9+.-]*://)[^/\s@]+@")
_AUTH_LINE_RE = re.compile(r"(?i)(?P<k>\b(?:proxy-)?authorization\b[\"']?\s*[=:]\s*)[^\r\n]*")
_BEARER_RE = re.compile(r"(?i)\b(?:bearer|basic)\s+[A-Za-z0-9._~+/=-]+")
_KV_RE = re.compile(
    r"(?i)(?P<k>\b(?:password|passwd|pwd|secret|token|api[_-]?key|apikey)\b"
    r"[\"']?\s*[=:]\s*)(?:\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'|[^\s\"',&;}]+)"
)
_KNOWN_TOKEN_RE = re.compile(
    r"\b(?:AIza[A-Za-z0-9_-]{20,}|sk-[A-Za-z0-9_-]{16,}|hf_[A-Za-z0-9]{16,})"
)
_SECRET_ENV_VARS = (
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "MISTRAL_API_KEY",
    "HF_TOKEN",
    "HUGGINGFACE_HUB_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
)


def setup_logging(level: str = "WARNING", verbose: bool = False) -> None:
    """Configure logging for the application."""
    log_level = logging.DEBUG if verbose else getattr(logging, level.upper(), logging.WARNING)
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def is_pdf_file(file_path: Path) -> bool:
    """Check if file is a PDF."""
    return file_path.suffix.lower() in SUPPORTED_DOCUMENTS


def is_image_file(file_path: Path) -> bool:
    """Check if file is a supported image."""
    return file_path.suffix.lower() in SUPPORTED_IMAGES


def is_supported_file(file_path: Path) -> bool:
    """Check if file type is supported (PDF or image)."""
    return file_path.suffix.lower() in SUPPORTED_EXTENSIONS


def redact_credentials(text: str, extra_secrets: tuple[str, ...] = ()) -> str:
    """Scrub API keys, tokens, auth headers, and URL credentials from text."""
    if not text:
        return text
    out = _USERINFO_RE.sub(r"\g<scheme>" + _REDACTED + "@", text)
    out = _AUTH_LINE_RE.sub(lambda m: m.group("k") + _REDACTED, out)
    out = _BEARER_RE.sub(lambda m: m.group(0).split()[0] + " " + _REDACTED, out)
    out = _KV_RE.sub(lambda m: m.group("k") + _REDACTED, out)
    out = _KNOWN_TOKEN_RE.sub(_REDACTED, out)
    secrets = [s for s in extra_secrets if s]
    for env_name in _SECRET_ENV_VARS:
        val = os.environ.get(env_name, "").strip()
        if val:
            secrets.append(val)
    for secret in sorted(set(secrets), key=len, reverse=True):
        out = out.replace(secret, _REDACTED)
    return out


def format_actionable_error(exc_or_msg: BaseException | str) -> str:
    """Format an error into a clean, single-line, credential-free stderr reason."""
    raw = str(exc_or_msg)
    cleaned = redact_credentials(raw)
    single_line = " ".join(line.strip() for line in cleaned.splitlines() if line.strip())
    return single_line or type(exc_or_msg).__name__


def format_file_size(size_bytes: int) -> str:
    """Format file size in human-readable format."""
    size = float(size_bytes)
    for unit in ["B", "KB", "MB", "GB"]:
        if size < 1024:
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


def get_pdf_page_count(pdf_path: Path) -> int:
    """Get page count of a PDF."""
    import pypdf

    reader = pypdf.PdfReader(pdf_path)
    return len(reader.pages)
