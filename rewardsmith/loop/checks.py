"""The request's scene and success check, settled before anything trains."""

import logging
import sqlite3
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

from .. import db
from ..agents import checker as check_spec
from ..agents.base import Checker, Scener
from ..sim import scene as scene_spec
from ..sim.base import Simulator
from ..sim.scene import SceneError, SceneSpec
from .state import _describe, _task

log = logging.getLogger("rewardsmith.worker")


SCENE_RETRIES = 2

def _make_scene(conn: sqlite3.Connection, req: dict[str, Any], scener: Scener | None) -> SceneSpec:
    """The request's scene: the one it came with, else the scene writer's, else the plain floor.

    Rejected specs go back to the scene writer with the validator's errors, like
    the reward gate. Every attempt is logged as a "scene" event.
    """
    rid, text = req["id"], _task(req)
    if req.get("scene") is not None:
        scene = scene_spec.parse(req["scene"])
        db.log_event(conn, rid, "scene", f"Using the scene the request came with. {scene.summary()}")
        return scene
    if scener is None:
        return scene_spec.EMPTY

    try:
        spec = scener.make(text)
        for attempt in range(SCENE_RETRIES + 1):
            try:
                scene = scene_spec.parse(spec)
                break
            except SceneError as exc:
                db.log_event(conn, rid, "scene", f"Scene attempt {attempt + 1} rejected: {exc}")
                if attempt == SCENE_RETRIES:
                    db.log_event(conn, rid, "scene", "Falling back to the plain flat floor")
                    scene = scene_spec.EMPTY
                    break
                spec = scener.fix(text, spec, str(exc))
    except Exception as exc:  # the scene writer's Claude call failed: don't lose the request
        log.exception("scene writer failed for %s", rid)
        db.log_event(conn, rid, "scene", f"Could not write the scene ({_describe(exc)}); using the plain flat floor")
        scene = scene_spec.EMPTY
    db.set_request(conn, rid, scene=scene.to_dict())
    db.log_event(conn, rid, "scene", scene.summary())
    return scene

class _Staged:
    """Records a stage around every call on an agent (see db.stage).

    Used for the scene writer and the checker, so their code here stays as it is.
    """

    def __init__(self, inner: Any, conn: sqlite3.Connection, rid: str, name: str):
        self._inner, self._conn, self._rid, self._name = inner, conn, rid, name

    def __getattr__(self, attr: str) -> Any:
        fn = getattr(self._inner, attr)
        if not callable(fn):
            return fn

        def call(*args: Any, **kwargs: Any) -> Any:
            with db.stage(self._conn, self._rid, self._name):
                return fn(*args, **kwargs)

        return call

def _staged(agent: Any, conn: sqlite3.Connection, rid: str, name: str) -> Any:
    return None if agent is None else _Staged(agent, conn, rid, name)

def _start_success_spec(req: dict[str, Any], checker: Checker | None, scene: SceneSpec) -> Future | None:
    """Start writing a new success check in the background, or None if there is nothing to write.
    The thread only calls Claude and validates; _success_spec stores the result."""
    if req.get("success_spec") or checker is None:
        return None
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        return pool.submit(_write_spec, checker, _task(req), scene)
    finally:
        pool.shutdown(wait=False)

def _write_spec(checker: Checker, text: str, scene: SceneSpec | None) -> list[dict[str, Any]]:
    spec = checker.write_spec(text, scene=scene) if scene and not scene.is_empty else checker.write_spec(text)
    return check_spec.validate_for_scene(spec, text, scene)

def _settle_spec(
    conn: sqlite3.Connection, req: dict[str, Any], checker: Checker | None, scene: SceneSpec, sim: Simulator,
    pending: Future | None = None,
) -> tuple[list[dict[str, Any]] | None, str | None]:
    """The request's check and its error, stored, and handed to the simulator to measure."""
    spec = _success_spec(conn, req, checker, scene, pending)
    check_error = db.get_request(conn, req["id"]).get("success_check_error")
    sim.set_evaluation_spec(spec if not check_error else None)
    return spec, check_error

def _success_spec(
    conn: sqlite3.Connection, req: dict[str, Any], checker: Checker | None, scene: SceneSpec | None = None,
    pending: Future | None = None,
) -> list[dict[str, Any]] | None:
    """The request's success check, stored for good before any candidate trains: pending's
    result when it was started early, else written now. If it doesn't validate, a scene with a
    goal or a fixed target gets its default check; otherwise it falls back to "don't fall over"."""
    rid = req["id"]
    if req.get("success_spec"):
        if (req.get("turn") or 1) > 1 and not req.get("scene_changed"):
            # A follow-up keeps its parent's check, validated against the parent's task: the
            # note ("get behind the ball before pushing") would read as a new task.
            return req["success_spec"]
        # Keep stored specs immutable, but do not certify an old locomotion-only
        # check as proof of a scene objective after an upgrade.
        try:
            check_spec.validate_for_scene(req["success_spec"], _task(req), scene)
        except check_spec.SpecError as exc:
            db.set_request(conn, rid, success_check_error=_describe(exc))
        return req["success_spec"]
    if checker is None:
        return None
    try:
        spec = pending.result() if pending is not None else _write_spec(checker, _task(req), scene)
    except Exception as exc:
        # A scene with a goal or a fixed target implies its check; use that when Claude's didn't
        # validate, rather than "don't fall". Not when Claude said the task can't be measured.
        default = (check_spec.default_scene_check(scene)
                   if isinstance(exc, check_spec.SpecError) and not str(exc).startswith("Unsupported") else None)
        if default is not None:
            log.warning("success check for %s rejected (%s); using the scene's default", rid, exc)
            db.log_event(conn, rid, "check", f"The written check was rejected ({exc}); using the scene's default")
            spec = default
        else:
            log.exception("success check for %s failed", rid)
            db.log_event(conn, rid, "check", f"Could not write the success check ({type(exc).__name__}); using: don't fall")
            spec = [check_spec.NO_FALL]
            db.set_request(conn, rid, success_check_error=_describe(exc))
    db.set_success_spec(conn, rid, spec)
    db.log_event(conn, rid, "check", "Success check: " + ", ".join(f"{c['metric']} {c['op']} {c['value']:g}" for c in spec))
    return spec
