#!/usr/bin/env python3
"""Assembly Analyzer CLI executable entrypoint."""

import sys
from pathlib import Path

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from asm_analyzer.cli import main

if __name__ == "__main__":
    sys.exit(main())
