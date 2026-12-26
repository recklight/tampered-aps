"""The two studies of docs/plan.md: `tampering` is the main plan, `untouched` the second one.

Each has a settings file here. `predicting` locates the test scans and stores the answers,
`scoring` makes the tables from them.
"""

from __future__ import annotations

import json
from pathlib import Path


def settings(study: str) -> dict:
    return json.loads(Path(__file__).with_name(f"{study}.json").read_text(encoding="utf-8"))
