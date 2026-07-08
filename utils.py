"""
utils.py

Small shared helpers.
"""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from typing import Any


def report_to_dict(report: Any) -> dict:
    """Convert an analysis report dataclass (possibly nested) to a plain dict."""
    if is_dataclass(report):
        return asdict(report)
    raise TypeError("report_to_dict expects a dataclass instance")


def report_to_json(report: Any, indent: int = 2) -> str:
    return json.dumps(report_to_dict(report), indent=indent)
