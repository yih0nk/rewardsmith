"""The recorded runs the no-GPU demo loads (rewardsmith/samples.py, assets/samples/)."""

import json

from rewardsmith import db, samples
from rewardsmith.sim import progress


def test_the_bundled_pack_loads_once_and_keeps_its_references(tmp_path):
    conn = db.connect(tmp_path / "rs.db")
    pack = json.loads((samples.SAMPLES / "runs.json").read_text())
    added = samples.install(conn, tmp_path / "artifacts")
    assert added == len(pack["requests"]) > 0
    assert samples.install(conn, tmp_path / "artifacts") == 0  # a second start adds nothing

    for want in pack["requests"]:
        req = db.get_request(conn, want["id"])
        assert req["status"] == "done" and req["recorded"]
        cands = [c for rnd in req["rounds"] for c in rnd["candidates"]]
        best = db.get_candidate(conn, req["best_candidate_id"])
        assert best["request_id"] == req["id"] and best["score"] == req["best_score"]
        for rnd in req["rounds"]:
            assert rnd["best_candidate_id"] in {c["id"] for c in rnd["candidates"]}
        for c in cands:
            if c["video_path"]:
                assert (tmp_path / "artifacts" / c["video_path"]).is_file()
        out_dir = progress.candidate_dir(tmp_path / "artifacts", req["id"], 1, 0)
        assert progress.read_progress(out_dir)["stage"] == "done"


def test_a_follow_up_still_points_at_the_candidate_it_refined(tmp_path):
    conn = db.connect(tmp_path / "rs.db")
    db.create_request(conn, "an earlier run, so ids shift")
    samples.install(conn, tmp_path / "artifacts")
    follow_ups = [r for r in db.list_requests(conn) if r["recorded"] and (r["turn"] or 1) > 1]
    assert follow_ups
    for req in follow_ups:
        target = db.get_candidate(conn, req["target_candidate_id"])
        assert db.conversation_of_candidate(conn, target["id"]) == req["conversation_id"]


def test_a_missing_pack_adds_nothing(tmp_path):
    assert samples.install(db.connect(tmp_path / "rs.db"), tmp_path / "artifacts", tmp_path / "none") == 0
