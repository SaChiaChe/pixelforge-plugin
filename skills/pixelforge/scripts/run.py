#!/usr/bin/env python3
"""Cross-platform zero-path-assumption CLI wrapper for PixelForge plugin scripts."""
from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def _check_dependencies() -> None:
    missing: list[str] = []
    for mod, pkg in (("PIL", "pillow"), ("numpy", "numpy")):
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        pkgs = " ".join(missing)
        sys.stderr.write(
            f"[PixelForge] Missing Python dependencies: {pkgs}\n"
            f"Run with uv (zero setup):  uv run --with pillow --with numpy \"{Path(__file__).resolve()}\" ...\n"
            f"Or install once via pip:   pip install {pkgs}\n"
        )
        raise SystemExit(2)


def main() -> int:
    _check_dependencies()
    from pixelforge.cli import main as cli_main

    return cli_main()


if __name__ == "__main__":
    raise SystemExit(main())
