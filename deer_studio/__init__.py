"""Deer Studio – local analysis of multisensor wildlife recordings."""

import os
from pathlib import Path

__version__ = "2.4.0"


def workspace_path(data_dir: str | Path | None = None) -> Path:
    """Prefer an explicit location, otherwise keep existing field recordings in place."""
    selected = data_dir or os.environ.get("CZU_STUDIO_DATA")
    if not selected:
        current = Path(".deer_studio")
        previous = Path(".validation_studio")
        selected = previous if (previous / "field").is_dir() and not (current / "field").exists() else current
    return Path(selected).expanduser().resolve()
