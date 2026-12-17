"""Reproduce the v3 comparisons from the public fit archive."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = DATA / "v3"
OUTPUT = ROOT / "runs" / "v3"
