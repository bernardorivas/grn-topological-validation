"""Reproduce the current article from the archived kinetic estimates."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "comparison"
OUTPUT = ROOT / "runs" / "article"
