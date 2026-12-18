"""Small console helpers shared by the command-line entry points."""

from __future__ import annotations

import sys


def configure_console() -> None:
    """Prevent Windows code-page errors when printing byte-level tokens."""

    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="backslashreplace")
