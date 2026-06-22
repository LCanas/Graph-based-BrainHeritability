#!/usr/bin/env python
"""Deprecated entry point — use ``synthetic_data/generate_synthetic.py``."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

TARGET = Path(__file__).resolve().parent.parent / "synthetic_data" / "generate_synthetic.py"
sys.argv[0] = str(TARGET)
runpy.run_path(str(TARGET), run_name="__main__")
