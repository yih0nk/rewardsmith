"""The reward x-ray: every reward term at every step of the filmed rollout, for the board to
draw under the video. Reward hacking shows up here as a term that keeps paying while the
robot does the wrong thing, or as stretches where the terms sum below zero and the floor
makes them cost nothing.

xray.json holds:
  dt     seconds per step; step i is the video at (i + 1) * dt (frame 0 is the reset pose)
  terms  {name: [per-step value]}, each already multiplied by its scale
  paid   the reward PPO was given each step, after the floor and the dt factor
  floor  whether the step reward was clipped at zero (go1_spec.reward_floor)
"""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

XRAY_FILE = "xray.json"


def _rounded(values: Any) -> list[float]:
    return [float(f"{v:.4g}") for v in np.asarray(values, dtype=float).tolist()]


def write(
    out_dir: Path, names: Sequence[str], terms: np.ndarray, paid: np.ndarray, dt: float, floor: bool,
) -> Path:
    """terms is (steps, len(names)); paid is (steps,). Both are cut to the steps the video shows."""
    out_dir.mkdir(parents=True, exist_ok=True)
    terms = np.asarray(terms, dtype=float).reshape(len(paid), len(names))
    data = {
        "dt": float(dt),
        "terms": {name: _rounded(terms[:, j]) for j, name in enumerate(names)},
        "paid": _rounded(paid),
        "floor": bool(floor),
    }
    path = Path(out_dir) / XRAY_FILE
    path.write_text(json.dumps(data, separators=(",", ":")))
    return path


def read(out_dir: Path | None) -> dict[str, Any] | None:
    if out_dir is None:
        return None
    try:
        return json.loads((Path(out_dir) / XRAY_FILE).read_text())
    except (OSError, ValueError):
        return None

