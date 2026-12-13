"""The critic's side of a round: each candidate is scored the moment its run ends."""

import logging
import sqlite3
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any
from collections.abc import Sequence

from .. import config, db, ranking
from ..agents import checker as check_spec
from ..agents.base import Critic
from ..sim.base import RunResult, Stopped
from .state import Best, _describe, _relative

log = logging.getLogger("rewardsmith.worker")


def _coach_section(fixes: Sequence[str]) -> str:
    """The coach's mid-training diagnoses of a reward, as a critique section for the editor."""
    if not fixes:
        return ""
    return ("\n\nWhat the live training coach said to change in this reward, while it trained:\n"
            + "\n".join(f"- {f}" for f in fixes))

def _log_pick(conn: sqlite3.Connection, rid: str, cids: list[int], order: list[Best]) -> None:
    """Say on the board why this round's first beat its second, when the critic's score alone didn't."""
    if len(order) < 2 or order[0].score > order[1].score:
        return
    first, second = order[0], order[1]
    db.log_event(conn, rid, "round",
                 f"Candidate {cids.index(first.candidate_id) + 1} ranks above candidate "
                 f"{cids.index(second.candidate_id) + 1} ({first.score:g} vs {second.score:g} from the critic): "
                 f"{ranking.why(first.rank(), second.rank())}")

class _Judge:
    """The critic for one round, one candidate at a time: each run is recorded and sent to
    the critic the moment it ends (run_many's on_done), and its score lands on the board as
    soon as the critic answers, while the rest of the round still trains."""

    def __init__(
        self, conn: sqlite3.Connection, lock: threading.Lock, rid: str, round_n: int, critic: Critic,
        request: str, spec: list[dict[str, Any]] | None, check_error: str | None, artifacts_dir: Path,
        cids: list[int], sources: list[str],
    ):
        self.conn, self.lock, self.rid, self.round_n = conn, lock, rid, round_n
        self.critic, self.request, self.spec, self.check_error = critic, request, spec, check_error
        self.artifacts_dir, self.cids, self.sources = artifacts_dir, cids, sources
        self._seen: set[int] = set()
        self._trained: dict[int, tuple[int, str, RunResult, dict[str, Any] | None]] = {}
        self._reviews: dict[int, Future] = {}
        self._stage: int | None = None
        self._pool = ThreadPoolExecutor(max_workers=max(1, len(cids)), thread_name_prefix="critic")

    def on_done(self, i: int, result: Any) -> None:
        if i in self._seen:
            return
        self._seen.add(i)
        cid = self.cids[i]
        with self.lock:
            if isinstance(result, str):  # a crashed run shouldn't stop the round
                db.set_candidate(self.conn, cid, status="failed", error=result)
                return
            if isinstance(result, Stopped):  # the coach cut it short; no video, so no critic
                db.set_candidate(self.conn, cid, status="stopped", metrics=result.metrics, error=result.reason)
                return
            video = _relative(result.video_path, self.artifacts_dir)
            check = check_spec.evaluate(self.spec, result.metrics) if self.spec else None
            if check is not None and self.check_error:
                check.update({"pass": False, "verified": False, "error": self.check_error})
            db.set_candidate(self.conn, cid, status="trained", metrics=result.metrics, video_path=video, check_result=check)
            if db.control_of(self.conn, self.rid) == "cancel":
                return  # the run stops at the next checkpoint: no Claude calls for it
            if self._stage is None:
                self._stage = db.start_stage(self.conn, self.rid, "judging", self.round_n)
        self._trained[i] = (cid, self.sources[i], result, check)
        self._reviews[i] = self._pool.submit(self._review, cid, result, check)

    def finish(self, results: Sequence[Any]) -> None:
        """Record whatever on_done hasn't seen (simulators without it report only here)."""
        for i, result in enumerate(results):
            self.on_done(i, result)

    def wait(self) -> tuple[list[tuple[int, str, RunResult, dict[str, Any] | None]], list[Any]]:
        """Every trained candidate in job order, with its Review or the exception the critic raised."""
        order = sorted(self._trained)
        reviews = [self._reviews[i].result() for i in order]
        if self._stage is not None:
            with self.lock:
                db.end_stage(self.conn, self._stage)
            self._stage = None
        return [self._trained[i] for i in order], reviews

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
        if self._stage is not None:  # an error or a cancel left the stage open
            with self.lock:
                db.end_stage(self.conn, self._stage)
            self._stage = None

    def _review(self, cid: int, result: RunResult, check: dict[str, Any] | None) -> Any:
        review = _safe_review(self.critic, self.request, result, check)
        with self.lock:
            if isinstance(review, Exception):  # one failed API call shouldn't cost the rest of the run
                error = f"The critic could not score this run: {_describe(review)}"
                db.set_candidate(self.conn, cid, status="failed", error=error)
            else:
                db.set_candidate(
                    self.conn, cid, status="scored", score=review.score, critique=review.critique,
                    reward_hacking=int(getattr(review, "reward_hacking", False)),
                )
        return review

def _safe_review(critic: Critic, text: str, result: Any, check: dict[str, Any] | None):
    """_review, but a failure comes back as the exception instead of raising: the calls run
    in a thread pool, where one raise would cost the whole round."""
    try:
        return _review(critic, text, result, check)
    except Exception as exc:
        log.exception("critic failed")
        return exc

def _review(critic: Critic, text: str, result: Any, check: dict[str, Any] | None):
    return critic.review(text, result, check)

def _succeeded(best: Best, settings: config.Settings) -> bool:
    return best.passed and best.score >= settings.success_score
