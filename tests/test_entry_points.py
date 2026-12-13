"""The commands people actually run, as processes: the worker must pick up a request and
finish it, the way scripts/demo.sh and the Runpod start script run it."""

import os
import subprocess
import sys
import time

from rewardsmith import db


def test_the_worker_process_finishes_a_fake_request(tmp_path):
    conn = db.connect(tmp_path / "rewardsmith.db")
    rid = db.create_request(conn, "walk backwards")
    env = {**os.environ, "REWARDSMITH_HOME": str(tmp_path), "REWARDSMITH_FAKE_SIM": "1", "REWARDSMITH_FAKE_LLM": "1",
           "REWARDSMITH_FAKE_PACE": "0"}
    worker = subprocess.Popen([sys.executable, "-m", "rewardsmith.orchestrator"], env=env, cwd=tmp_path,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and worker.poll() is None:
            if db.get_request(conn, rid)["status"] in ("done", "failed"):
                break
            time.sleep(0.2)
        assert worker.poll() is None, worker.communicate()[0][-2000:]  # it should still be waiting for work
        req = db.get_request(conn, rid)
        assert req["status"] == "done", req.get("error")
        assert req["best_score"] is not None
    finally:
        worker.terminate()
        worker.wait(timeout=10)


def test_a_task_and_an_edited_follow_up_through_the_api(tmp_path, monkeypatch):
    """What the board does, start to finish: queue a task, wait for it, edit its best reward and
    train that, all through HTTP, with the real worker process doing the work."""
    import importlib

    from fastapi.testclient import TestClient

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("REWARDSMITH_HOME", str(tmp_path))
    import rewardsmith.server as server

    importlib.reload(server)
    client = TestClient(server.app)
    env = {**os.environ, "REWARDSMITH_HOME": str(tmp_path), "REWARDSMITH_FAKE_SIM": "1", "REWARDSMITH_FAKE_LLM": "1",
           "REWARDSMITH_FAKE_PACE": "0"}
    worker = subprocess.Popen([sys.executable, "-m", "rewardsmith.orchestrator"], env=env, cwd=tmp_path,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    def finished(rid: str) -> dict:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and worker.poll() is None:
            detail = client.get(f"/api/requests/{rid}").json()
            if detail["status"] in ("done", "failed"):
                return detail
            time.sleep(0.2)
        raise AssertionError(worker.communicate()[0][-2000:] if worker.poll() is not None else "timed out")

    try:
        rid = client.post("/api/requests", json={"text": "walk backwards", "mode": "instant"}).json()["id"]
        first = finished(rid)
        assert first["status"] == "done"
        (best,) = first["rounds"][0]["candidates"]
        assert best["status"] == "scored" and best["xray_path"]  # the fake run writes an x-ray too
        assert client.get(f"/artifacts/{best['xray_path']}").json()["terms"]

        mine = best["reward_src"].replace("return {", "return {'mine': 0.0 * action[0], ", 1)
        turn = client.post(f"/api/conversations/{rid}/turns",
                           json={"own_reward": mine, "target_candidate_id": best["id"]})
        assert turn.status_code == 201
        second = finished(turn.json()["id"])
        assert second["status"] == "done" and second["turn"] == 2
        (yours,) = second["rounds"][0]["candidates"]
        assert (yours["reward_src"], yours["idea"], yours["status"]) == (mine, "Your edit", "scored")

        conv, = [c for c in client.get("/api/conversations").json() if c["id"] == rid]
        assert [t["id"] for t in conv["turns"]] == [rid, turn.json()["id"]]
    finally:
        worker.terminate()
        worker.wait(timeout=10)
