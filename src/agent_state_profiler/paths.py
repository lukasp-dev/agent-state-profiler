"""Locations shared by the profiler modules, all overridable through the environment.

    REPO_ROOT   the checkout this package runs from (configs/, web/, third_party/ live here)
    arena()     the patched MemoryArena checkout ($ASP_MEMORYARENA)
    out_dir()   the directory of the current run ($ASP_OUT)
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def arena() -> Path:
    """The patched MemoryArena checkout (scripts/setup/setup.sh prepares the default one)."""
    return Path(os.environ.get("ASP_MEMORYARENA", REPO_ROOT / "third_party" / "MemoryArena")).resolve()


def out_dir() -> Path:
    """Directory of the current run; every trace file and report is written here."""
    value = os.environ.get("ASP_OUT")
    if not value:
        raise RuntimeError("ASP_OUT is not set; point it at the run directory")
    return Path(value)
