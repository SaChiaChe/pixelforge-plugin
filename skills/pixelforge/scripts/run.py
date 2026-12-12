#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "pillow>=10.0.0",
#   "numpy>=1.24.0",
# ]
# ///
"""Cross-platform self-bootstrapping CLI wrapper for PixelForge (PEP 723 + isolated cache venv)."""
from __future__ import annotations

import os
import platform
import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

_DEPS_REQUIRED_CMDS = {"convert", "patch", "slice"}
_MIN_PYTHON = (3, 10)


def managed_venv_dir() -> Path:
    """Return user-writable cache venv path outside the read-only plugin install dir."""
    override = os.environ.get("PIXELFORGE_VENV", "").strip()
    if override:
        return Path(override)
    sys_name = platform.system()
    if sys_name == "Windows":
        base = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local")))
        return base / "pixelforge" / "venv"
    if sys_name == "Darwin":
        return Path.home() / "Library" / "Caches" / "pixelforge" / "venv"
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg) if xdg else (Path.home() / ".cache")
    return base / "pixelforge" / "venv"


def managed_venv_python(venv_dir: Path | None = None) -> Path:
    vd = venv_dir or managed_venv_dir()
    if platform.system() == "Windows":
        return vd / "Scripts" / "python.exe"
    return vd / "bin" / "python"


def _deps_installed() -> bool:
    try:
        import PIL  # noqa: F401
        import numpy  # noqa: F401
        return True
    except ImportError:
        return False


def _first_subcommand(argv: list[str]) -> str:
    for tok in argv:
        if tok in ("-h", "--help"):
            return "--help"
        if not tok.startswith("-"):
            return tok
    return ""


def _ensure_managed_venv() -> Path:
    """Create & populate an isolated cache venv (immune to PEP 668 & read-only plugin dirs)."""
    vd = managed_venv_dir()
    vpy = managed_venv_python(vd)
    if not vpy.is_file():
        vd.parent.mkdir(parents=True, exist_ok=True)
        sys.stderr.write(f"[PixelForge] First-time setup: creating isolated runtime at {vd} ...\n")
        subprocess.run([sys.executable, "-m", "venv", str(vd)], check=True)
    # Check if deps exist in that venv already
    probe = subprocess.run(
        [str(vpy), "-c", "import PIL, numpy"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if probe.returncode != 0:
        sys.stderr.write("[PixelForge] Installing pillow & numpy into isolated cache venv (one-time) ...\n")
        subprocess.run(
            [str(vpy), "-m", "pip", "install", "--quiet", "--disable-pip-version-check", "pillow>=10.0.0", "numpy>=1.24.0"],
            check=True,
        )
    return vpy


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    cmd = _first_subcommand(args)

    if sys.version_info < _MIN_PYTHON:
        sys.stderr.write(
            f"[PixelForge] Python 3.10+ is required (current: {platform.python_version()} at {sys.executable}).\n"
            f"Tip: On Windows run with `python` (Python 3.10+) or `uv run`; on macOS install Python 3.11+ via Homebrew or `uv`.\n"
        )
        return 2

    # Explicit `setup` subcommand: create/verify isolated cache venv and exit cleanly
    if cmd == "setup":
        vpy = _ensure_managed_venv()
        print(f'{{"status": "ok", "venv_python": "{str(vpy).replace(chr(92), chr(92)*2)}"}}')
        return 0

    # Transparently re-exec inside the isolated managed venv ONLY when needed (and not already re-execed)
    if (
        cmd in _DEPS_REQUIRED_CMDS
        and not _deps_installed()
        and os.environ.get("PIXELFORGE_BOOTSTRAPPED") != "1"
    ):
        try:
            vpy = _ensure_managed_venv()
            env = dict(os.environ)
            env["PIXELFORGE_BOOTSTRAPPED"] = "1"
            proc = subprocess.run([str(vpy), str(Path(__file__).resolve()), *args], env=env)
            return int(proc.returncode)
        except Exception as exc:
            sys.stderr.write(
                f"[PixelForge] Auto-bootstrap failed: {exc}\n"
                f"Try running with uv (zero setup): uv run \"{Path(__file__).resolve()}\" {' '.join(args)}\n"
                f"Or create a venv manually and install: pillow numpy\n"
            )
            return 2

    from pixelforge.cli import main as cli_main

    return cli_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
