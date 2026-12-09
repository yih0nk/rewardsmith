"""REWARDSMITH_FAKE_PACE: a fake run takes time, so the live board has something to show."""

import threading
import time

from rewardsmith.sim import progress
from rewardsmith.sim.fake import FakeSimulator

SOURCE = "def reward(state, action, prev_action):\n    return {'task': 0.0}\n"


def test_a_paced_run_shows_progress_while_it_trains(tmp_path, monkeypatch):
    monkeypatch.setenv("REWARDSMITH_FAKE_PACE", "0.6")
    seen = []
    run = threading.Thread(target=FakeSimulator().run, args=(SOURCE, tmp_path))
    run.start()
    while run.is_alive():
        seen.append((progress.read_progress(tmp_path) or {}).get("stage"))
        time.sleep(0.02)
    assert "training" in seen and progress.read_progress(tmp_path)["stage"] == "done"


def test_a_paced_round_trains_its_candidates_side_by_side(tmp_path, monkeypatch):
    monkeypatch.setenv("REWARDSMITH_FAKE_PACE", "0.4")
    done = []
    start = time.monotonic()
    results = FakeSimulator().run_many(
        [(SOURCE + f"# {i}\n", tmp_path / str(i)) for i in range(4)], on_done=lambda i, r: done.append(i)
    )
    assert time.monotonic() - start < 1.2  # four in a row would take 1.6 s
    assert sorted(done) == [0, 1, 2, 3] and all(r.metrics["fell"] == 0.0 for r in results)


def test_fake_runs_are_instant_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv("REWARDSMITH_FAKE_PACE", raising=False)
    start = time.monotonic()
    FakeSimulator().run(SOURCE, tmp_path)
    assert time.monotonic() - start < 0.3
