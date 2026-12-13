"""Write web/public/meshes/<body>.json: each robot's visual meshes, simplified for the board's
3D replay. Run again only when a body's model changes.

    python scripts/export_meshes.py            # every body
    python scripts/export_meshes.py go1

The Go1's meshes have about 100,000 vertices; vertex clustering (merge every vertex in a
grid cell, drop the triangles that collapse) brings each to a few thousand, which reads
fine at the replay's size.
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from rewardsmith.sim.bodies import BODIES, get_body

OUT = Path(__file__).resolve().parent.parent / "web" / "public" / "meshes"
CELLS = 48  # grid cells along each mesh's longest side


def simplify(vert: np.ndarray, face: np.ndarray, cells: int = CELLS) -> tuple[np.ndarray, np.ndarray]:
    low = vert.min(axis=0)
    size = max(float((vert.max(axis=0) - low).max()), 1e-6) / cells
    keys = np.floor((vert - low) / size).astype(np.int64)
    _, cluster, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    cluster = cluster.ravel()
    merged = np.zeros((len(counts), 3))
    np.add.at(merged, cluster, vert)
    merged /= counts[:, None]
    tri = cluster[face]
    keep = (tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])
    tri = np.unique(tri[keep], axis=0)
    used, tri = np.unique(tri, return_inverse=True)
    return merged[used], tri.reshape(-1, 3)


def export(name: str) -> Path:
    env = get_body(name).make_env(
        "def reward(state, action, prev_action):\n    return {'zero': 0.0 * action[0]}\n", impl="jax",
    )
    model = env.mj_model
    meshes = {}
    for i in range(model.nmesh):
        adr, num = int(model.mesh_vertadr[i]), int(model.mesh_vertnum[i])
        fadr, fnum = int(model.mesh_faceadr[i]), int(model.mesh_facenum[i])
        vert = np.asarray(model.mesh_vert[adr:adr + num], dtype=float)
        face = np.asarray(model.mesh_face[fadr:fadr + fnum], dtype=np.int64)
        v, f = simplify(vert, face)
        meshes[mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, i)] = {
            "v": [round(float(x), 4) for x in v.ravel()], "f": [int(x) for x in f.ravel()],
        }
        print(f"{name} {meshes and list(meshes)[-1]}: {num} -> {len(v)} vertices, {fnum} -> {len(f)} faces")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.json"
    path.write_text(json.dumps(meshes, separators=(",", ":")))
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bodies", nargs="*", default=sorted(BODIES))
    for name in parser.parse_args().bodies:
        path = export(name)
        print(f"wrote {path} ({path.stat().st_size / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
