"""YAML configuration loading with dotted-key overrides."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config" / "default.yaml"


def load_config(path: Optional[str] = None, overrides: Optional[Dict[str, Any]] = None) -> Dict:
    with open(path or DEFAULT_CONFIG) as f:
        cfg = yaml.safe_load(f)
    if overrides:
        cfg = apply_overrides(cfg, overrides)
    return cfg


def apply_overrides(cfg: Dict, overrides: Dict[str, Any]) -> Dict:
    """`{"tracker.use_doppler": False}` style overrides."""
    cfg = copy.deepcopy(cfg)
    for key, value in overrides.items():
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
    return cfg
