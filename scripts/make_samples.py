"""Build assets/samples/ from a real Rewardsmith home: the runs the no-GPU demo shows.

    python scripts/make_samples.py /path/to/home 5b84e1b9 9d26b109 --note "RTX 4090 · Oct 24, 2026"

Each id is a conversation (its follow-up turns come along). Writes runs.json (the
conversations' rows, verbatim) and, per candidate, progress.json and a small
rollout.mp4 (needs ffmpeg). rewardsmith/samples.py loads the pack into a db.
"""

import argparse
import json
import shutil
import sqlite3
import subprocess
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "assets" / "samples"
# 480x270 at 25 fps is about 150 KB for a 10 s rollout; the pod's 720p50 originals are about 4 MB.
FFMPEG = ["-vf", "scale=480:270,fps=25", "-c:v", "libx264", "-crf", "31", "-preset", "veryslow",
          "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an"]


def rows(conn: sqlite3.Connection, sql: str, *args: object) -> list[dict]:
    return [dict(r) for r in conn.execute(sql, args).fetchall()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("home", type=Path, help="a REWARDSMITH_HOME holding rewardsmith.db and artifacts/")
    parser.add_argument("conversations", nargs="+", help="conversation ids to export")
    parser.add_argument("--note", required=True, help="where the runs were recorded, shown on the board")
    args = parser.parse_args()

    conn = sqlite3.connect(f"file:{args.home / 'rewardsmith.db'}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    pack: dict[str, list[dict]] = {k: [] for k in ("conversations", "requests", "rounds", "candidates", "events", "stages")}
    shutil.rmtree(OUT, ignore_errors=True)
    for cid in args.conversations:
        pack["conversations"] += rows(conn, "SELECT * FROM conversations WHERE id = ?", cid)
        for req in rows(conn, "SELECT * FROM requests WHERE conversation_id = ? ORDER BY turn", cid):
            if req["status"] != "done":
                raise SystemExit(f"{req['id']} is {req['status']}; export finished runs only")
            rid = req["id"]
            pack["requests"].append({**req, "recorded": args.note})
            pack["events"] += rows(conn, "SELECT * FROM events WHERE request_id = ? ORDER BY id", rid)
            pack["stages"] += rows(conn, "SELECT * FROM stages WHERE request_id = ? ORDER BY id", rid)
            for rnd in rows(conn, "SELECT * FROM rounds WHERE request_id = ? ORDER BY n", rid):
                pack["rounds"].append(rnd)
                for cand in rows(conn, "SELECT * FROM candidates WHERE round_id = ? ORDER BY idx", rnd["id"]):
                    pack["candidates"].append(cand)
                    name = f"{rid}/r{rnd['n']}c{cand['idx']}"
                    src, dst = args.home / "artifacts" / name, OUT / "artifacts" / name
                    dst.mkdir(parents=True)
                    if (src / "progress.json").is_file():
                        shutil.copy(src / "progress.json", dst / "progress.json")
                    if cand["video_path"]:
                        subprocess.run(
                            ["ffmpeg", "-y", "-v", "error", "-i", str(args.home / "artifacts" / cand["video_path"]),
                             *FFMPEG, str(dst / "rollout.mp4")],
                            check=True,
                        )
                        print(name, (dst / "rollout.mp4").stat().st_size // 1024, "KB")
    (OUT / "runs.json").write_text(json.dumps(pack, indent=1) + "\n")
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
    print(f"{len(pack['requests'])} runs, {len(pack['candidates'])} candidates, {size / 1e6:.1f} MB in {OUT}")


if __name__ == "__main__":
    main()
