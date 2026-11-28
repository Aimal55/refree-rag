"""Download and verify source files declared in the source registry."""

from pathlib import Path

import httpx


def verify_pdf(path: Path) -> bool:
    """Verify a file begins with a PDF header."""

    if not path.is_file():
        return False
    with path.open("rb") as handle:
        return handle.read(5).startswith(b"%PDF-")


def download_source(url: str, destination: Path, timeout: float = 30.0) -> Path:
    """Download a URL to disk and verify that it is a PDF."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    with httpx.stream("GET", url, follow_redirects=True, timeout=timeout) as response:
        response.raise_for_status()
        with destination.open("wb") as handle:
            for chunk in response.iter_bytes():
                handle.write(chunk)
    if not verify_pdf(destination):
        raise ValueError(f"Downloaded file is not a PDF: {destination}")
    return destination
