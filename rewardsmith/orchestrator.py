"""The worker: claims a request and runs write -> gate -> train -> critique rounds.

Before round 1: the scene writer turns the request into a scene spec (objects,
terrain), unless the request came with one. The spec shapes the env notes, so
every reward is written against that scene's features.
Round 1: the writer drafts K rewards from the request.
Round 2+: the editor revises the best reward so far, using the critic's notes.

While a round trains, the live coach (coaching.py) watches each candidate's evals,
comments on the board and stops candidates that are going nowhere. A stopped
candidate's fix is drafted right away, so part of the next round is written before
this one ends. Each candidate is judged by the critic as soon as its own run ends.

A run can be paused (it stops at the next round boundary and later resumes from the
database) or cancelled (it stops at the next checkpoint). See _checkpoint.

Each request is one turn of a conversation. A follow-up turn (prepare_turn) refines
one candidate of an earlier turn: same scene and check, no scene or checker call, and
round 1 is the editor revising that candidate with its critique, the coach's notes and
the user's note. Its mode (modes.py) sets K, rounds, models and the training budget.

Every request runs on one body (sim/bodies). A new task on Auto gets one from the body
router (agents/router.py) before anything else, when there is more than one to pick
from; follow-ups run on their conversation's body (route_body).

This file is the round loop; its parts are in rewardsmith/loop/: the scene and check
(checks.py), drafting and the gate (drafts.py), the critic (judge.py), the live coach
(live.py), follow-up turns (turns.py) and building the agents (assembly.py).
"""

import json
import logging
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any
from collections.abc import Iterator

from . import config, db, modes
from .agents.base import Attempt, Checker, Coach, Critic, Draft, Editor, Scener, Writer
from .agents.editor import unified_diff
from .sim import scene as scene_spec
from .sim.base import Simulator
from .loop.assembly import (  # noqa: F401  (build*, prewarm and route_body are the worker's public API)
    build, build_agents, build_checker, build_coach, build_reader, build_router, build_scener, describe_run, prewarm,
    route_body,
)
from .loop.checks import _make_scene, _settle_spec, _staged, _start_success_spec
from .loop.drafts import _EarlyDrafts, _as_draft, _idea_events, _offset, _pass_gate, _revise, _start_from
from .loop.judge import _coach_section, _Judge, _log_pick, _succeeded
from .loop.live import _live_coach, _log_coach_stats
from .loop.state import Best, Cancelled, FollowUp, Paused, Refused, _checkpoint, _describe, _resume_state, _task
from .loop.turns import YOUR_EDIT, label, prepare_turn  # noqa: F401

log = logging.getLogger("rewardsmith.worker")


def run_request(
    conn: sqlite3.Connection,
    settings: config.Settings,
    req: dict[str, Any],
    writer: Writer,
    editor: Editor,
    critic: Critic,
    sim: Simulator,
    *,
    checker: Checker | None = None,
    scener: Scener | None = None,
    coach: Coach | None = None,
    follow_up: FollowUp | None = None,
) -> Best | None:
    """follow_up: round 1 revises its parent instead of writing from scratch (see prepare_turn)."""
    rid = req["id"]
    text = _task(req)  # a follow-up's task carries the user's notes
    k = settings.candidates_per_round
    # A resumed run picks up after its last finished round, with the same scene and check.
    # ranked: every scored candidate, best first; history: the same, in the order they were scored.
    start, best, ranked, history = _resume_state(conn, rid, settings.artifacts_dir)
    if follow_up is not None and not history:  # later rounds of a follow-up still see the earlier turns
        history = list(follow_up.history)
    sim.warm_up(k)  # round 1's training processes warm up during the scene and check calls too
    scener, checker = _staged(scener, conn, rid, "scene"), _staged(checker, conn, rid, "check")
    if start > 1:
        db.log_event(conn, rid, "control", f"Resuming at round {start}")
        scene = scene_spec.parse(req["scene"]) if req.get("scene") is not None else scene_spec.EMPTY
    else:
        scene = _make_scene(conn, req, scener)
    message = sim.plan_request(text, scene)  # per-request steps and stock terms (sim/budget.py)
    if message is not None:  # describe() names the stock terms the plan picked
        steps = getattr(sim, "steps", None)
        if req.get("training_steps") is not None and hasattr(sim, "steps"):
            sim.steps = req["training_steps"]  # type: ignore[attr-defined]
            message += f"; user selected {req['training_steps'] / 1e6:g}M steps per candidate"
        elif settings.max_steps and hasattr(sim, "steps") and (steps is None or steps > settings.max_steps):
            sim.steps = settings.max_steps  # type: ignore[attr-defined]
            message += f"; this mode caps it at {settings.max_steps / 1e6:g}M steps"
        db.log_event(conn, rid, "plan", message)
    env_doc = sim.describe(scene)
    # The critic sees the frames; naming the objects helps it judge them.
    critic_request = text if not scene.objects else f"{text}\n\nScene: {scene.summary()}"
    # A new check needs the scene, and is written while round 1's rewards are written and
    # gated; it is settled before anything trains, so the target can't move once results come in.
    pending_spec = _start_success_spec(req, checker, scene)
    spec, check_error = (None, None) if pending_spec else _settle_spec(conn, req, checker, scene, sim)
    # Next-round drafts the editor started while a round still trained (see _EarlyDrafts).
    early = _EarlyDrafts(editor, text, env_doc, max(0, k // 2))

    # source -> out_dir of every candidate that trained, stopped ones too: their params_<steps>.pkl
    # let a revision train on from its parent's weights (_start_from), including the coach's early drafts.
    trained_dirs: dict[str, Path] = {}
    if follow_up is not None and follow_up.init_params is not None:
        # A follow-up's first round revises its target, so it trains on from the target's policy.
        trained_dirs[follow_up.parent.source] = follow_up.init_params.parent
    for n in range(start, settings.max_rounds + 1):
        try:
            _checkpoint(conn, rid, round_boundary=True)
        except (Paused, Cancelled):  # the processes warm_up started would outlive the run
            sim.close_warm_pool()
            early.close()
            raise
        round_id = db.add_round(conn, rid, n)
        db.log_event(conn, rid, "round", f"Round {n} started")
        try:
            sim.warm_up(k)  # start the training processes while Claude writes

            try:
                on_idea = _idea_events(conn, rid)  # each idea goes on the board while Claude still writes
                with db.stage(conn, rid, "writing", n):
                    drafts = early.collect(on_idea)  # already written while the last round trained
                    rest, on_rest = k - len(drafts), _offset(on_idea, len(drafts))
                    if best is None and follow_up is not None and follow_up.own is not None:
                        parent = follow_up.parent.source  # the user's edit, alone: it is what they want to see
                        drafts = [Draft(follow_up.own, unified_diff(parent, follow_up.own), YOUR_EDIT, parent)]
                    elif rest and best is None and follow_up is not None:
                        drafts += _revise(editor, text, env_doc, [follow_up.parent], rest, follow_up.history, on_rest)
                    elif rest and best is None:
                        drafts += [_as_draft(d) for d in writer.write(text, env_doc, rest, on_idea=on_rest)]
                    elif rest:
                        drafts += _revise(editor, text, env_doc, ranked[: settings.carry_top], rest, history, on_rest,
                                          rivals=ranked)
            except Exception as exc:
                if best is None:  # nothing to show yet: let the worker fail the request
                    raise
                # A later round failing to draft shouldn't throw away the rounds that worked.
                log.exception("request %s: drafting round %d failed", rid, n)
                db.finish_round(conn, round_id, None)
                db.log_event(conn, rid, "error", f"Stopped before round {n}: {_describe(exc)}")
                break

            # Gate every draft first, then train the survivors together: on the GPU,
            # sim.run_many trains them side by side, which hides most of the JIT time.
            # Each draft is gated in its own thread, so one draft's writer.fix call to
            # Claude overlaps the others' gates. (The simulator may still run the GPU
            # part of its gates one at a time; PlaygroundSimulator does.)
            cids = [db.add_candidate(conn, round_id, idx, d.source, d.diff, d.idea) for idx, d in enumerate(drafts)]
            lock = threading.Lock()  # the threads share conn
            with db.stage(conn, rid, "compiling", n), ThreadPoolExecutor(max_workers=max(1, len(drafts))) as pool:
                gated = list(pool.map(
                    lambda i: _pass_gate(conn, lock, rid, i, cids[i], drafts[i].source, writer, env_doc, sim, scene),
                    range(len(drafts)),
                ))
            for d, cid, src in zip(drafts, cids, gated):
                if src is not None and src != d.source and d.diff is not None and d.parent is not None:
                    db.set_candidate(conn, cid, diff=unified_diff(d.parent, src))  # the gate's fix changed it
            ready: list[tuple[int, str, Path]] = [
                (cid, src, settings.artifacts_dir / rid / f"r{n}c{idx}")
                for idx, (cid, src) in enumerate(zip(cids, gated))
                if src is not None
            ]
            if pending_spec is not None:
                spec, check_error = _settle_spec(conn, req, checker, scene, sim, pending_spec)
                pending_spec = None
            _checkpoint(conn, rid, round_boundary=False)  # before the GPU time
            if ready:
                db.log_event(conn, rid, "train", f"Training {len(ready)} candidate(s)")
            for cid, _, _ in ready:  # so the board can tell "waiting" from "training"
                db.set_candidate(conn, cid, status="training")
            parents = {cid: d.parent for d, cid in zip(drafts, cids)}
            out_dirs = {cid: out_dir for cid, _, out_dir in ready}
            jobs: list[tuple[Any, ...]] = [
                (src, out_dir, *(_start_from(trained_dirs, parents[cid], best, settings.continue_steps)
                                 if settings.continue_rounds else ()))
                for cid, src, out_dir in ready
            ]
            # Each candidate is judged the moment its run ends, while the others still train.
            judge = _Judge(conn, lock, rid, n, critic, critic_request, spec, check_error, settings.artifacts_dir,
                           [cid for cid, _, _ in ready], [src for _, src, _ in ready])
            live = None
            if coach is not None and jobs:
                live = _live_coach(conn, lock, rid, n, coach, critic_request, ready, spec if not check_error else None,
                                   early if n < settings.max_rounds else None, history, settings.coach_stops)
            # "training" covers each candidate's render too; progress.json has the per-candidate stage.
            try:
                with db.stage(conn, rid, "training", n):
                    results = sim.run_many(jobs, scene, cull=live, on_done=judge.on_done) if jobs else []
                judge.finish(results)  # any job run_many didn't report as it ended
                for (_, src, out_dir), result in zip(ready, results):
                    if not isinstance(result, str):
                        trained_dirs[src] = out_dir
                if live is not None:
                    _log_coach_stats(conn, lock, rid, n, live)
                _checkpoint(conn, rid, round_boundary=False)  # before waiting on the critic's Claude calls
                trained, reviews = judge.wait()
            finally:
                if live is not None:
                    live.close()
                judge.close()

            round_best: Best | None = None
            for (cid, src, result, check), review in zip(trained, reviews):
                if isinstance(review, Exception):  # _Judge already marked it failed
                    continue
                fixes = db.coach_fixes(conn, rid, n, cids.index(cid))
                scored = Best(cid, src, review.score, review.critique + _coach_section(fixes), result.metrics,
                              check["pass"] if check else True, check, out_dirs.get(cid))
                ranked.append(scored)
                history.append(Attempt(n, cids.index(cid), review.score, review.critique, req.get("turn") or 1))
                if round_best is None or scored.rank() > round_best.rank():
                    round_best = scored
            # Passing runs first, then by score. Stable: on a tie the earlier candidate stays ahead.
            ranked.sort(key=lambda b: b.rank(), reverse=True)
            _log_pick(conn, rid, cids, [b for b in ranked if b.candidate_id in cids])

            db.finish_round(conn, round_id, round_best.candidate_id if round_best else None)
            if round_best and (best is None or round_best.rank() > best.rank()):
                best = round_best
                db.set_request(conn, rid, best_score=best.score, best_candidate_id=best.candidate_id)
            db.log_event(conn, rid, "round", f"Round {n} done, best score {best.score if best else 'n/a'}")

            if best and n >= settings.min_rounds and _succeeded(best, settings):
                break
        finally:
            sim.close_warm_pool()

    early.close()  # drafts for a round that won't run
    db.set_request(conn, rid, succeeded=int(best is not None and _succeeded(best, settings)))
    return best


@contextmanager
def training_budget(sim: Simulator, mode: modes.Mode) -> Iterator[None]:
    """Apply a mode's step budget and robustness scoring to the simulator for one run, and put
    them back after. A simulator with a per-request plan (sim.steps) is capped in run_request
    (settings.max_steps); one without gets the budget through the PPO override every training
    process reads (REWARDSMITH_PPO_OVERRIDES)."""
    saved: dict[str, Any] = {}
    key, env_before = "REWARDSMITH_PPO_OVERRIDES", os.environ.get("REWARDSMITH_PPO_OVERRIDES")
    if hasattr(sim, "robustness") and not mode.robustness:
        saved["robustness"] = sim.robustness
        sim.robustness = False  # type: ignore[attr-defined]
    if hasattr(sim, "steps"):
        saved["steps"] = sim.steps  # plan_request and the cap change it per request
    elif mode.steps and hasattr(sim, "preset"):
        os.environ[key] = json.dumps({**json.loads(env_before or "{}"), "num_timesteps": mode.steps})
    try:
        yield
    finally:
        for attr, value in saved.items():
            setattr(sim, attr, value)
        if env_before is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = env_before


def run_turn(
    conn: sqlite3.Connection, settings: config.Settings, req: dict[str, Any], sim: Simulator, *,
    reader: Any = None, router: Any = None,
) -> Best | None:
    """One request with its own mode, model and body: per-request agents, budget and coach."""
    mode = modes.of(req)
    run_settings = modes.settings_for(settings, req)
    scene_settings = replace(settings, model=modes.scene_model(settings, req))
    body = route_body(conn, scene_settings, req, router)
    if reader is not None:  # built once per worker: it names the robot in its prompts
        reader.body = body
    writer, editor, critic = build_agents(run_settings, mode.effort, body)
    req, follow_up = prepare_turn(conn, run_settings, req, reader)
    # Instant runs without the coach unless the request asked for one.
    coach = build_coach(settings, req, body) if mode.coach or req.get("coach") else None
    db.log_event(conn, req["id"], "mode", describe_run(run_settings, req, coach))
    with training_budget(sim, mode), on_body(sim, body):
        return run_request(
            conn, run_settings, req, writer, editor, critic, sim,
            checker=build_checker(scene_settings, body), scener=build_scener(scene_settings, body), coach=coach,
            follow_up=follow_up,
        )


@contextmanager
def on_body(sim: Simulator, body: str) -> Iterator[None]:
    """Train on body for one request, then put the simulator's previous body back. set_body
    also picks the body's walker and mode, so it runs before plan_request and describe."""
    before = getattr(sim, "body", None)
    sim.set_body(body)
    try:
        yield
    finally:
        sim.set_body(before)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    config.load_dotenv()
    settings = config.load()
    conn = db.connect(settings.db_path)
    for rid in db.fail_interrupted(conn):
        log.warning("request %s was cut off by a worker restart; marked failed", rid)
    _, _, _, sim = build(settings)
    reader = build_reader(settings)
    router = build_router(replace(settings, model=modes.SONNET))
    log.info(
        "worker up (fake_sim=%s, fake_llm=%s, coach=%s)", settings.fake_sim, settings.fake_llm, settings.coach,
    )

    while True:
        req = db.claim_next_request(conn)
        if req is None:
            prewarm(sim, settings)
            time.sleep(2)
            continue
        log.info("running %s: %s", req["id"], req["text"])
        try:
            best = run_turn(conn, settings, req, sim, reader=reader, router=router)
            db.set_request(conn, req["id"], status="done", control=None)  # a late pause has nothing left to pause
            db.log_event(conn, req["id"], "done", f"Finished, best score {best.score if best else 'n/a'}")
        except Paused:
            rounds_done = len(db.get_request(conn, req["id"])["rounds"])
            log.info("request %s paused after round %d", req["id"], rounds_done)
            db.finish_paused(conn, req["id"], rounds_done)
        except Cancelled:
            log.info("request %s cancelled", req["id"])
            db.finish_cancelled(conn, req["id"])
        except Refused as exc:
            log.info("request %s refused: %s", req["id"], exc)
            db.set_request(conn, req["id"], status="refused", control=None)
        except Exception as exc:
            log.exception("request %s failed", req["id"])
            db.fail_request(conn, req["id"], _describe(exc))


if __name__ == "__main__":
    main()
