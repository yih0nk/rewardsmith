"""Getting reward drafts: written, revised, gated, and where each one trains from."""

import ast
import logging
import sqlite3
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any
from collections.abc import Sequence

from .. import db
from ..agents.base import Attempt, Draft, Editor, Rival, Writer
from ..sim import progress as sim_progress
from ..sim import checkpoints
from ..sim.base import Simulator
from ..sim.scene import SceneSpec
from .state import Best, _describe

log = logging.getLogger("rewardsmith.worker")


GATE_RETRIES = 2

def _start_from(
    trained: dict[str, Path], parent: str | None, best: Best | None, steps: int | None = None,
) -> tuple[dict, ...]:
    """A revision's job options: train on from its parent's policy, else the best one so far,
    for `steps` more steps when given (a mode's continue budget; else the simulator's).

    The scene is fixed for the whole request, so these checkpoints fit the env as they are.
    Returns () when neither has a checkpoint: the simulator's default start.
    """
    for source in (parent, best.source if best else None):
        found = checkpoints.latest(trained[source]) if source in trained else None
        if found is not None:
            return ({"init_params": str(found), **({"steps": steps} if steps else {})},)
    return ()

class _EarlyDrafts:
    """Next-round drafts started mid-round: when the coach stops a candidate, the editor
    revises its reward with the coach's diagnosis right away, so those drafts are ready
    when the round ends. At most `limit` a round, so the round's best still get revised."""

    def __init__(self, editor: Editor, text: str, env_doc: str, limit: int):
        self.editor, self.text, self.env_doc, self.limit = editor, text, env_doc, limit
        self._futures: list[Future] = []
        self._pool = ThreadPoolExecutor(max_workers=max(1, limit), thread_name_prefix="early-draft")

    def start(self, source: str, critique: str, metrics: dict[str, Any], history: Sequence[Attempt]) -> bool:
        """Start one revision of source. False when this round already has its share."""
        if len(self._futures) >= self.limit:
            return False
        def draft() -> list[Draft]:
            drafts = self.editor.revise(self.text, self.env_doc, source, critique, metrics, 1, history=list(history))
            return [replace(_as_draft(d), parent=source) for d in drafts[:1]]

        self._futures.append(self._pool.submit(draft))
        return True

    def collect(self, on_idea: Any = None) -> list[Draft]:
        """The finished drafts (waiting for any still being written). A failed one is skipped."""
        futures, self._futures = self._futures, []
        drafts: list[Draft] = []
        for future in futures:
            try:
                drafts += future.result()
            except Exception:
                log.exception("an early draft failed; the round writes that slot normally")
        if on_idea is not None:
            for i, d in enumerate(drafts):
                if d.idea:
                    on_idea(i, d.idea)
        return drafts

    def close(self) -> None:
        self._futures = []
        self._pool.shutdown(wait=False, cancel_futures=True)

def _offset(on_idea: Any, by: int) -> Any:
    """on_idea for drafts numbered after the first `by`."""
    return None if on_idea is None else (lambda i, idea: on_idea(by + i, idea))

def _as_draft(item: Draft | str | tuple[str, str | None]) -> Draft:
    """Writers may return plain sources and editors (source, diff) pairs; both become Drafts."""
    if isinstance(item, Draft):
        return _unswapped(item)
    if isinstance(item, str):
        return Draft(item)
    return Draft(item[0], item[1])

def _parses(text: str | None) -> bool:
    try:
        ast.parse(text or "")
    except SyntaxError:
        return False
    return True

def _unswapped(draft: Draft) -> Draft:
    """A draft whose idea holds the code and whose source holds the prose, put right.

    Opus 5.5 at medium effort filled every candidate this way round on a live request
    (the idea streamed as code); the gate then spent a fix call per candidate on prose.
    """
    if draft.idea and "def reward" in draft.idea and not _parses(draft.source) and _parses(draft.idea):
        return replace(draft, source=draft.idea, idea=draft.source)
    return draft

def _revise(
    editor: Editor,
    text: str,
    env_doc: str,
    parents: list[Best],
    k: int,
    history: Sequence[Attempt] = (),
    on_idea: Any = None,
    rivals: Sequence[Best] = (),
) -> list[Draft]:
    """Revise each parent into its share of the k drafts, all editor calls at once.

    The editor also gets how the parent's run trained (its per-term curve) and the best other
    reward in rivals, so a revision can borrow from the runner-up.

    Revising the top two, not just the best, keeps a runner-up with a different
    idea alive: one lucky critic score shouldn't decide the whole search.
    """
    shares = [k // len(parents) + (i < k % len(parents)) for i in range(len(parents))]
    jobs = [(p, n) for p, n in zip(parents, shares) if n]
    # Draft numbers run across parents, so parent j's ideas start at the drafts before it.
    offsets = [sum(n for _, n in jobs[:j]) for j in range(len(jobs))]

    def revise(j: int) -> list[Draft]:
        parent, n = jobs[j]
        other = next((b for b in rivals if b.source != parent.source), None)
        drafts = editor.revise(
            text, env_doc, parent.source, parent.critique, parent.metrics, n, history=list(history),
            on_idea=None if on_idea is None else (lambda i, idea: on_idea(offsets[j] + i, idea)),
            trends=sim_progress.term_trends(parent.out_dir),
            rival=Rival(other.score, other.source, other.critique) if other is not None else None,
        )
        return [replace(_as_draft(d), parent=parent.source) for d in drafts]

    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        return [draft for drafts in pool.map(revise, range(len(jobs))) for draft in drafts]

def _idea_events(conn: sqlite3.Connection, rid: str):
    """on_idea for writers and editors: log each streamed idea as an "idea" event."""
    lock = threading.Lock()  # the editor streams from its thread pool

    def on_idea(i: int, idea: str) -> None:
        with lock:
            db.log_event(conn, rid, "idea", f"Candidate {i + 1}: {idea}")

    return on_idea

def _pass_gate(
    conn: sqlite3.Connection,
    lock: threading.Lock,
    rid: str,
    idx: int,
    cid: int,
    src: str,
    writer: Writer,
    env_doc: str,
    sim: Simulator,
    scene: SceneSpec | None = None,
) -> str | None:
    """Return a source that compiles, asking the writer to fix errors, or None.

    Every failed attempt is logged as a "gate" event, so we can show what Claude
    got wrong and how it fixed it, even when the retry passes.
    """
    for attempt in range(GATE_RETRIES + 1):
        error = sim.gate(src, scene)
        if error is not None:
            with lock:
                # idx + 1: the board numbers candidates from 1.
                db.log_event(conn, rid, "gate", f"Candidate {idx + 1}, attempt {attempt + 1} failed: {error}")
        if error is None:
            if attempt:
                with lock:
                    db.set_candidate(conn, cid, reward_src=src)
            return src
        if attempt == GATE_RETRIES:
            break
        try:
            src = writer.fix(src, error, env_doc)
        except Exception as exc:  # a failed fix loses this candidate, not the round
            log.exception("request %s: writer.fix failed on candidate %d", rid, cid)
            error = f"{error}\n\nThe writer could not fix it: {_describe(exc)}"
            break
    with lock:
        db.set_candidate(conn, cid, status="gate_failed", error=error)
    return None
