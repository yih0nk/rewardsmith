"""Follow-up turns: which candidate a follow-up refines and what the editor is told."""

import logging
import re
import sqlite3
from pathlib import Path
from typing import Any

from .. import config, db, ranking
from ..agents.base import Attempt
from ..sim import progress as sim_progress
from ..sim import scene as scene_spec
from ..sim import checkpoints
from .judge import _coach_section
from .state import Best, FollowUp, _describe

log = logging.getLogger("rewardsmith.worker")


# Notes that only ask for more of the same: the editor improves on what the critic saw.
KEEP_GOING = re.compile(r"^\s*(keep going|continue|keep training|more|again|go on|improve( it)?)[.!]*\s*$", re.I)
OWN_NOTE = "Try my edit to the reward"  # a follow-up that trains the user's own reward, with no note of theirs
YOUR_EDIT = "Your edit"  # that reward's idea on the board, which names the user as its author

def _latest_params(out_dir: Path) -> Path | None:
    """A run's latest saved policy (params_<steps>.pkl), or None."""
    return checkpoints.latest(out_dir) if out_dir.is_dir() else None

def label(cand: dict[str, Any]) -> str:
    """How the board names a candidate: "Round 2 · Candidate 3", with its turn after turn 1."""
    name = f"Round {cand['round_n']} · Candidate {cand['idx'] + 1}"
    return name if (cand.get("turn") or 1) == 1 else f"Turn {cand['turn']} · {name}"

def _rank(cand: dict[str, Any]) -> tuple[Any, ...]:
    """How a follow-up picks its target: ranking.key's order, with two tie-breaks of its own.

    Runs that fail the task are all capped at 4 by the critic, so among them the one that meets
    more of the check wins, then the one closest to passing (the margins), and on a full tie the
    latest: it carries the last turn's fixes and has a saved policy to train on from. Taking the
    earliest made every "keep going" revise the same turn-1 run again, from scratch.
    """
    check = cand.get("check_result") or {}
    met = sum(1 for clause in check.get("clauses") or () if clause.get("pass"))
    passed, band, worst, mean, score = ranking.key(check.get("pass", True), cand["score"], check)
    return (passed, band, met, worst, mean, score, cand.get("turn") or 1, cand["round_n"], cand["idx"])

def prepare_turn(
    conn: sqlite3.Connection, settings: config.Settings, req: dict[str, Any], reader: Any = None,
) -> tuple[dict[str, Any], FollowUp | None]:
    """Set up a follow-up turn before it runs: pick the candidate it refines (the one the user
    chose, else the conversation's best), carry over that turn's scene and success check unless
    the note changes the scene, and write the turn's task. Returns the request as stored now
    and the FollowUp for run_request, or (req, None) for a first turn or a resumed one.

    reader: a follow-up reader (agents/followup.py) that says whether a note changes the scene.
    """
    rid = req["id"]
    if (req.get("turn") or 1) == 1 or db.get_request(conn, rid)["rounds"]:
        return req, None  # a first turn, or a follow-up resuming after its first round
    note = req["text"].strip()
    own = req.get("own_reward")
    keep_going = not note or bool(KEEP_GOING.match(note)) or (own is not None and note == OWN_NOTE)
    target = db.get_candidate(conn, req["target_candidate_id"]) if req.get("target_candidate_id") else None
    if target is None:
        scored = [c for c in db.scored_candidates(conn, req["conversation_id"]) if c["request_id"] != rid]
        target = max(scored, key=_rank) if scored else None
    if target is None or target["status"] != "scored":
        # Nothing to refine yet: a fresh turn on the task plus the note, with its own scene and check.
        first = db.get_request(conn, req["conversation_id"]) or req
        base = first.get("task") or first["text"]
        db.set_request(conn, rid, task=base if keep_going else f"{base}\nThe user's follow-up: {note}")
        db.log_event(conn, rid, "followup", "Nothing in this task has a score yet, so Claude writes new rewards with your note.")
        return db.get_request(conn, rid), None

    parent_req = db.get_request(conn, target["request_id"])
    base = parent_req.get("task") or parent_req["text"]
    task = base if keep_going else f"{base}\nThe user's follow-up: {note}"
    scene = scene_spec.parse(parent_req["scene"]) if parent_req.get("scene") is not None else scene_spec.EMPTY
    changed, why = False, ""
    if not keep_going and reader is not None:
        try:
            changed, why = reader.changes_scene(base, scene.summary(), note)
        except Exception as exc:  # the scene stays; a note about the world still reaches the editor
            log.exception("follow-up reader failed for %s", rid)
            db.log_event(conn, rid, "followup", f"Could not tell whether your note changes the scene ({_describe(exc)}); keeping it.")
    fields: dict[str, Any] = {"task": task, "target_candidate_id": target["id"], "scene_changed": int(changed)}
    if not changed:
        fields["scene"] = scene.to_dict()
        fields["success_check_error"] = parent_req.get("success_check_error")
    db.set_request(conn, rid, **fields)
    if not changed and parent_req.get("success_spec"):
        db.set_success_spec(conn, rid, parent_req["success_spec"])

    init_params = None
    if not changed:
        init_params = _latest_params(
            sim_progress.candidate_dir(settings.artifacts_dir, target["request_id"], target["round_n"], target["idx"])
        )
    what = "Training your edit of its reward" if own else "Keep going" if keep_going else f"“{note}”"
    db.log_event(conn, rid, "followup", f"Refining {label(target)} (score {target['score']:g}). {what}.")
    if changed:
        db.log_event(conn, rid, "followup", f"Your note changes the scene: {why} Writing a new scene and success check; "
                                            "training starts from scratch.")
    else:
        db.log_event(conn, rid, "followup", "Same scene and success check as before. " + (
            f"Training continues from its policy ({init_params.name})." if init_params is not None
            else "Training starts from scratch: that run saved no policy to train on from."))

    coach = db.coach_notes(conn, target["request_id"], target["round_n"], target["idx"])
    critique = target["critique"] or ""
    if coach:
        critique += "\n\nThe live training coach's notes on this run:\n" + "\n".join(f"- {c}" for c in coach)
    critique += _coach_section(db.coach_fixes(conn, target["request_id"], target["round_n"], target["idx"]))
    critique += (
        "\n\nThe user asked to keep going: fix what the critic saw and keep what already works." if keep_going
        else f"\n\nThe user watched this run and asks: “{note}”. Do what they ask first, and keep what already works."
    )
    parent = Best(target["id"], target["reward_src"], target["score"], critique, target["metrics"] or {},
                  (target.get("check_result") or {}).get("pass", True), target.get("check_result"),
                  sim_progress.candidate_dir(settings.artifacts_dir, target["request_id"], target["round_n"], target["idx"]))
    # Every turn's attempts so far, oldest first, so the editor doesn't retry what an earlier turn tried.
    history = [
        Attempt(c["round_n"], c["idx"], c["score"], c["critique"] or "", c.get("turn") or 1)
        for c in db.scored_candidates(conn, req["conversation_id"]) if c["request_id"] != rid
    ]
    return db.get_request(conn, rid), FollowUp(parent, history, init_params, own)
