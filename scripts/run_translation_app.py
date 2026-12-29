#!/usr/bin/env python3
"""Launch the Phase 11 English-to-Urdu Translator interface.

Run from the project root:
    .venv/bin/python scripts/run_translation_app.py

Options:
    --host    Bind address (default: 127.0.0.1)
    --port    Port (default: 8000)
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.server import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
