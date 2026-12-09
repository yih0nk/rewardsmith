"""Recorded runs for the no-GPU demo: real rewards, critiques, metrics and videos.

assets/samples/ holds a few conversations exported from a GPU pod by
scripts/make_samples.py. install() copies them into a db and artifacts folder, so
the board has real results to explore next to whatever the fake simulator makes.
"""

import json
import shutil
import sqlite3
from pathlib import Path

SAMPLES = Path(__file__).resolve().parent.parent / "assets" / "samples"
TABLES = ("conversations", "requests", "rounds", "candidates", "events", "stages")


def _insert(conn: sqlite3.Connection, table: str, row: dict, drop: tuple[str, ...] = ()) -> int:
    have = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
    cols = [c for c in row if c in have and c not in drop]
    marks = ", ".join("?" for _ in cols)
    cur = conn.execute(f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({marks})", [row[c] for c in cols])
    return cur.lastrowid


def install(conn: sqlite3.Connection, artifacts_dir: Path, samples: Path = SAMPLES) -> int:
    """Add the sample runs this db doesn't have yet; returns how many it added."""
    pack_file = samples / "runs.json"
    if not pack_file.is_file():
        return 0
    pack = json.loads(pack_file.read_text())
    have = {r["id"] for r in conn.execute("SELECT id FROM requests")}
    new = [r for r in pack["requests"] if r["id"] not in have]
    if not new:
        return 0
    ids = {r["id"] for r in new}
    conn.execute("BEGIN IMMEDIATE")
    try:
        for conv in pack["conversations"]:
            conn.execute("INSERT OR IGNORE INTO conversations (id, title, created_at) VALUES (?, ?, ?)",
                         (conv["id"], conv["title"], conv["created_at"]))
        # Rounds and candidates get fresh ids here, so every reference to one is rewritten.
        rounds: dict[int, int] = {}
        cands: dict[int, int] = {}
        for req in new:
            _insert(conn, "requests", {**req, "best_candidate_id": None, "target_candidate_id": None})
        for rnd in pack["rounds"]:
            if rnd["request_id"] in ids:
                rounds[rnd["id"]] = _insert(conn, "rounds", {**rnd, "best_candidate_id": None}, drop=("id",))
        for cand in pack["candidates"]:
            if cand["round_id"] in rounds:
                cands[cand["id"]] = _insert(conn, "candidates", {**cand, "round_id": rounds[cand["round_id"]]}, drop=("id",))
        for rnd in pack["rounds"]:
            if rnd["id"] in rounds:
                conn.execute("UPDATE rounds SET best_candidate_id = ? WHERE id = ?",
                             (cands.get(rnd["best_candidate_id"]), rounds[rnd["id"]]))
        for req in new:
            conn.execute("UPDATE requests SET best_candidate_id = ?, target_candidate_id = ? WHERE id = ?",
                         (cands.get(req["best_candidate_id"]), cands.get(req["target_candidate_id"]), req["id"]))
        for table in ("events", "stages"):
            for row in pack[table]:
                if row["request_id"] in ids:
                    _insert(conn, table, row, drop=("id",))
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    for rid in ids:
        if (samples / "artifacts" / rid).is_dir():
            shutil.copytree(samples / "artifacts" / rid, artifacts_dir / rid, dirs_exist_ok=True)
    return len(new)
