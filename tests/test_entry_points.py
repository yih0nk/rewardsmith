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
