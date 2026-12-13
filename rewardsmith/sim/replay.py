"""The filmed rollout as data, for the board's 3D replay: every body's pose at every frame,
and the shapes to draw on them. Forward kinematics runs here, so the browser only places
shapes.

replay.json holds:
  body   the robot (a bodies.BODIES key); its meshes are web/public/meshes/<body>.json
  dt     seconds between frames (every FRAME_STRIDE-th physics step)
  bodies body names, in frame order
  frames per frame, per body: x, y, z, then the rotation quaternion w, x, y, z
  geoms  what to draw: {"body", "type", "size", "pos", "quat", "rgba"} and "mesh" for meshes
"""

import json
from pathlib import Path
from typing import Any

import numpy as np

REPLAY_FILE = "replay.json"
FRAME_STRIDE = 2  # 25 frames a second at the Go1's 50 Hz control rate: smooth, and half the file

# mjtGeom names, by the name the board draws them under. MuJoCo loads only when a replay is
# written, so the server can read REPLAY_FILE without the sim extras.
TYPES = {"SPHERE": "sphere", "CAPSULE": "capsule", "ELLIPSOID": "ellipsoid", "CYLINDER": "cylinder", "BOX": "box",
         "MESH": "mesh"}
VISIBLE_GROUPS = (0, 1, 2)  # MuJoCo's default viewer shows these; group 3 is the collision shapes


def _r(values: Any, digits: int = 4) -> list[float]:
    return [round(float(v), digits) for v in np.asarray(values).ravel()]


def geoms(model: Any) -> list[dict[str, Any]]:
    """The visible shapes, each in its body's frame. The floor is left out: the board draws its own."""
    import mujoco

    types = {int(getattr(mujoco.mjtGeom, f"mjGEOM_{k}")): v for k, v in TYPES.items()}
    out = []
    for i in range(model.ngeom):
        kind = types.get(int(model.geom_type[i]))
        mat = int(model.geom_matid[i])
        rgba = model.mat_rgba[mat] if mat >= 0 else model.geom_rgba[i]  # a material's colour wins, as in MuJoCo's renderer
        if kind is None or int(model.geom_group[i]) not in VISIBLE_GROUPS or rgba[3] == 0:
            continue
        geom = {
            "body": int(model.geom_bodyid[i]),
            "type": kind,
            "size": _r(model.geom_size[i]),
            "pos": _r(model.geom_pos[i]),
            "quat": _r(model.geom_quat[i]),
            "rgba": _r(rgba, 3),
        }
        if kind == "mesh":
            geom["mesh"] = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, int(model.geom_dataid[i]))
        out.append(geom)
    return out


def poses(model: Any, qpos: np.ndarray, mocap_pos: np.ndarray, mocap_quat: np.ndarray) -> np.ndarray:
    """(frames, nbody, 7): every body's world position and quaternion for each qpos row."""
    import mujoco

    data = mujoco.MjData(model)
    if model.nmocap:
        data.mocap_pos[:] = np.asarray(mocap_pos).reshape(model.nmocap, 3)
        data.mocap_quat[:] = np.asarray(mocap_quat).reshape(model.nmocap, 4)
    out = np.empty((len(qpos), model.nbody, 7))
    for f, row in enumerate(qpos):
        data.qpos[:] = row
        mujoco.mj_kinematics(model, data)
        out[f, :, :3] = data.xpos
        out[f, :, 3:] = data.xquat
    return out


def write(
    out_dir: Path, model: Any, qpos: np.ndarray, dt: float, body: str,
    mocap_pos: np.ndarray | None = None, mocap_quat: np.ndarray | None = None,
) -> Path:
    """qpos is the video's rows (the reset pose, then one per step), as render_rollout gets them."""
    import mujoco

    frames = poses(model, np.asarray(qpos)[::FRAME_STRIDE],
                   mocap_pos if mocap_pos is not None else np.zeros((model.nmocap, 3)),
                   mocap_quat if mocap_quat is not None else np.tile([1.0, 0, 0, 0], (model.nmocap, 1)))
    data = {
        "body": body,
        "dt": float(dt) * FRAME_STRIDE,
        "bodies": [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or f"body{b}" for b in range(model.nbody)],
        "frames": [_r(f, 3) for f in frames],
        "geoms": geoms(model),
    }
    path = Path(out_dir) / REPLAY_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, separators=(",", ":")))
    return path
