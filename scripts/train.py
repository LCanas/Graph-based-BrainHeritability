#!/usr/bin/env python
"""Deprecated entry point — use ``training_routine/train.py``."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

TARGET = Path(__file__).resolve().parent.parent / "training_routine" / "train.py"
sys.argv[0] = str(TARGET)
runpy.run_path(str(TARGET), run_name="__main__")
