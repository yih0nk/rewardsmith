"""What the worker keeps between rounds and the exceptions that stop a run."""

import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import db, ranking
from ..agents.base import Attempt
from ..sim import progress as sim_progress


@dataclass
class Best:
    candidate_id: int
    source: str
    score: float
    critique: str
    metrics: dict[str, Any]
    passed: bool = True  # the success check held (True when there is no check)
    check: dict[str, Any] | None = None  # checker.evaluate's result, for the margins
    out_dir: Path | None = None  # where it trained: its progress.json has the per-term curve

    def rank(self) -> ranking.Key:
        """Passing the check first, then the critic's band, then the check margins (ranking.py)."""
        return ranking.key(self.passed, self.score, self.check)

@dataclass
class FollowUp:
    """What a follow-up turn's first round starts from (prepare_turn)."""
    parent: Best  # the candidate to refine; its critique carries the coach's and the user's notes
    history: list[Attempt]  # the editor's history: every earlier turn's scored candidates
    init_params: Path | None = None  # the parent's latest policy, when the simulator can continue it
    own: str | None = None  # the user's edit of the parent's reward: round 1 trains just this

class Paused(Exception):
    """A pause was requested and the run reached a round boundary."""

class Cancelled(Exception):
    """A cancel was requested and the run reached a checkpoint."""

class Refused(Exception):
    """The scene writer judged the request impossible for this robot; nothing was trained."""

    def __init__(self, feasibility: dict[str, Any]):
        super().__init__(feasibility.get("reason") or "refused")
        self.feasibility = feasibility

def _checkpoint(conn: sqlite3.Connection, rid: str, *, round_boundary: bool) -> None:
    """Act on a pending pause or cancel. Cancel stops at any checkpoint; pause only between
    rounds, so a resumed run never has a half-finished round to pick up."""
    control = db.control_of(conn, rid)
    if control == "cancel":
        raise Cancelled
    if control == "pause" and round_boundary:
        raise Paused

def _locked(lock: threading.Lock, fn: Any, *args: Any, **kwargs: Any) -> Any:
    with lock:
        return fn(*args, **kwargs)

def _resume_state(
    conn: sqlite3.Connection, rid: str, artifacts_dir: Path | None = None,
) -> tuple[int, Best | None, list[Best], list[Attempt]]:
    """(first round to run, best so far, every scored candidate best first, the editor's
    history), from the rounds already in the database. A fresh request starts at round 1
    with nothing."""
    req = db.get_request(conn, rid)
    rounds = req["rounds"]
    history = [
        Attempt(r["n"], c["idx"], c["score"], c["critique"] or "", req.get("turn") or 1)
        for r in rounds for c in r["candidates"] if c["status"] == "scored"
    ]
    ranked = [
        Best(c["id"], c["reward_src"], c["score"], c["critique"] or "", c["metrics"] or {},
             (c.get("check_result") or {}).get("pass", True), c.get("check_result"),
             sim_progress.candidate_dir(artifacts_dir, rid, r["n"], c["idx"]) if artifacts_dir else None)
        for r in rounds for c in r["candidates"] if c["status"] == "scored"
    ]
    ranked.sort(key=lambda b: b.rank(), reverse=True)  # stable: on a tie the earlier candidate stays ahead
    return len(rounds) + 1, (ranked[0] if ranked else None), ranked, history

def _describe(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"

def _task(req: dict[str, Any]) -> str:
    """What the agents work toward: a follow-up's task (the behavior plus the user's notes), else the text."""
    return req.get("task") or req["text"]

def _relative(path: Path | None, root: Path) -> str | None:
    if path is None:
        return None
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)
