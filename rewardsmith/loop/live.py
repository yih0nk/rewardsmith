"""The live coach, wired to the board and to early drafts."""

import logging
import sqlite3
import threading
from pathlib import Path
from typing import Any
from collections.abc import Sequence

from .. import db
from ..agents.base import Attempt, Coach
from ..coaching import ACTED, ADVISORY, LAST_RUNNER, QUOTA, STOP_VERDICTS, TOO_EARLY, Call, LiveCoach
from .drafts import _EarlyDrafts
from .state import _locked

log = logging.getLogger("rewardsmith.worker")


def _live_coach(
    conn: sqlite3.Connection, lock: threading.Lock, rid: str, round_n: int, coach: Coach, request: str,
    ready: list[tuple[int, str, Path]], spec: list[dict[str, Any]] | None,
    early: _EarlyDrafts | None, history: Sequence[Attempt], stops: bool = True,
) -> LiveCoach:
    """The round's LiveCoach, wired to the board (coach events) and to early drafts."""
    idx = [int(out_dir.name.rsplit("c", 1)[1]) for _, _, out_dir in ready]  # job -> candidate idx

    def on_note(call: Call, action: str) -> None:
        obs = call.observation
        assert obs is not None
        after = {ACTED: " Stopping it.", TOO_EARLY: " (Too early to stop it.)",
                 LAST_RUNNER: " (Kept: it is the last one still training.)",
                 QUOTA: " (Kept: half the round always finishes.)",
                 ADVISORY: " (Advice only: the coach doesn't stop runs.)"}.get(action, "")
        message = f"Candidate {idx[call.idx] + 1} at {call.steps / 1e6:.1f}M steps: {obs.note}{after}"
        _locked(lock, db.log_event, conn, rid, "coach", message, round_n=round_n, candidate=idx[call.idx])
        if obs.verdict in STOP_VERDICTS and obs.diagnosis:
            # Kept whether or not the run was stopped: the editor reads it when it revises this reward.
            _locked(lock, db.log_event, conn, rid, "coach_fix",
                    f"At {call.steps / 1e6:.1f}M steps ({obs.verdict}): {obs.diagnosis}",
                    round_n=round_n, candidate=idx[call.idx])

    def on_stop(i: int, call: Call, metrics: dict[str, Any]) -> None:
        obs = call.observation
        if early is None or obs is None:
            return
        critique = (
            f"Live training coach, stopping this reward at {call.steps:,} training steps ({obs.verdict}). "
            f"What it saw: {obs.note}\nWhat to change: {obs.diagnosis}"
        )
        if early.start(ready[i][1], critique, metrics, history):
            _locked(lock, db.log_event, conn, rid, "coach",
                    f"Drafting a fix for candidate {idx[i] + 1} for round {round_n + 1} while the others train",
                    round_n=round_n, candidate=idx[i])

    return LiveCoach(coach, request, [(src, out_dir) for _, src, out_dir in ready], spec=spec,
                     on_note=on_note, on_stop=on_stop, stops=stops)

def _log_coach_stats(conn: sqlite3.Connection, lock: threading.Lock, rid: str, round_n: int, live: LiveCoach) -> None:
    st = live.stats()
    log.info("request %s round %d coach: %s", rid, round_n, st)
    if not st["calls"]:
        return
    latency = f", median {st['median_latency_s']:.1f} s" if st["median_latency_s"] is not None else ""
    _locked(lock, db.log_event, conn, rid, "coach",
            f"Coach: {st['calls']} looks{latency}, {st['stopped']} stopped, ${st['cost_usd']:.4f}", round_n=round_n)
