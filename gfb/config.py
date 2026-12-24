"""Read the run settings from config.toml.

The order is: command-line flag, then environment variable, then config.toml, then the
defaults below. The time windows, the grids and the metrics are not settings: they define
the benchmark, so they stay in the code (`gfb.data`, `gfb.models`, `gfb.evaluate`).
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

DEFAULTS = {
    "data": {"source": "elliptic", "root": "data/elliptic"},
    "run": {"models": "all", "seeds": 5, "out": ""},
}
SOURCES = ("elliptic", "synthetic")


def load_config(path: str | Path | None = None) -> dict:
    """Defaults, then the file (if any), then GFB_DATA_ROOT."""
    path = Path(path or os.environ.get("GFB_CONFIG") or "config.toml")
    config = {section: dict(values) for section, values in DEFAULTS.items()}
    if path.exists():
        with path.open("rb") as f:
            for section, values in tomllib.load(f).items():
                if section not in config:
                    raise ValueError(f"{path}: unknown section [{section}]")
                unknown = set(values) - set(config[section])
                if unknown:
                    raise ValueError(f"{path}: unknown keys {sorted(unknown)} in [{section}]")
                config[section].update(values)
    if root := os.environ.get("GFB_DATA_ROOT"):
        config["data"]["root"] = root
    if config["data"]["source"] not in SOURCES:
        raise ValueError(f"data.source must be one of {SOURCES}")
    if int(config["run"]["seeds"]) < 1:
        raise ValueError("run.seeds must be at least 1")
    return config
