"""Building a request's agents and simulator, and picking its body."""

import logging
import sqlite3
from typing import Any

from .. import config, db, modes
from ..agents.base import Checker, Coach, Critic, Editor, Scener, Writer
from ..agents.router import cards as body_cards
from ..sim import bodies
from ..sim.base import Simulator
from .state import Refused, _describe, _task

log = logging.getLogger("rewardsmith.worker")


def describe_run(settings: config.Settings, req: dict[str, Any], coach: Coach | None) -> str:
    """One line for the board: the message's mode, model and search size."""
    mode = modes.of(req)
    steps = f", {mode.steps / 1e6:g}M steps each" if mode.steps else ""
    rounds = (f"{settings.max_rounds} round" if settings.max_rounds == 1
              else f"{settings.min_rounds}–{settings.max_rounds} rounds")
    return (f"{mode.name.capitalize()} · {settings.model}: {settings.candidates_per_round} reward(s) a round, "
            f"{rounds}{steps}, live coach {'on' if coach is not None else 'off'}")

def build_router(settings: config.Settings) -> Any:
    """Picks a body for a request on Auto (agents/router.py)."""
    if settings.fake_llm:
        from ..agents.router import FakeRouter

        return FakeRouter()
    import anthropic

    from ..agents.router import ClaudeRouter

    return ClaudeRouter(anthropic.Anthropic(), settings.model)

def route_body(conn: sqlite3.Connection, settings: config.Settings, req: dict[str, Any], router: Any = None) -> str:
    """The request's body, stored on it: the one the user picked, the conversation's for a
    follow-up, else the router's pick for the task. With one body registered there is
    nothing to pick: it is used without a Claude call. Raises Refused when no body can
    do the task."""
    rid = req["id"]
    body = req.get("body") or ((req.get("turn") or 1) > 1 and db.conversation_body(conn, req["conversation_id"])) or None
    if body is None and len(bodies.BODIES) > 1:
        try:
            with db.stage(conn, rid, "body"):
                pick = (router or build_router(settings)).pick(_task(req), body_cards(bodies.BODIES))
        except Exception as exc:  # the router's Claude call failed: don't lose the request
            log.exception("body router failed for %s", rid)
            pick = {"body": bodies.DEFAULT_BODY, "reason": f"couldn't choose a body ({_describe(exc)}), so the default"}
        if pick["body"] is None:
            reason = pick["reason"] or "No available robot can do this"
            db.set_request(conn, rid, body_reason=reason)
            db.log_event(conn, rid, "refusal", f"Can't train this: {reason}."
                         + (f" Try instead: {pick['suggestion']}" if pick.get("suggestion") else ""))
            raise Refused({"verdict": "refuse", "reason": f"{reason}.", "simplification": "",
                           "suggestion": pick.get("suggestion", "")})
        body = pick["body"]
        db.set_request(conn, rid, body=body, body_reason=pick["reason"])
        db.log_event(conn, rid, "body", f"Using the {bodies.get_body(body).title}: {pick['reason']}")
    body = body or bodies.DEFAULT_BODY
    if req.get("body") != body:
        db.set_request(conn, rid, body=body)
    return body

def build_scener(settings: config.Settings, body: str | None = None) -> Scener:
    if settings.fake_llm:
        from ..agents.fake import FakeScener

        return FakeScener()
    import anthropic

    from ..agents.scener import ClaudeScener

    return ClaudeScener(anthropic.Anthropic(), settings.model, body=body)

def build_agents(
    settings: config.Settings, effort: str = "high", body: str | None = None,
) -> tuple[Writer, Editor, Critic]:
    """The writer, editor and critic on settings.model (a request's mode and model, see modes.py),
    for one body (None: the Go1)."""
    if settings.fake_llm:
        from ..agents.fake import FakeCritic, FakeEditor, FakeWriter

        return FakeWriter(), FakeEditor(), FakeCritic()
    import anthropic

    from ..agents.critic import ClaudeCritic
    from ..agents.editor import ClaudeEditor
    from ..agents.writer import ClaudeWriter

    client = anthropic.Anthropic()
    return (ClaudeWriter(client, settings.model, effort, body=body), ClaudeEditor(client, settings.model, effort, body=body),
            ClaudeCritic(client, settings.model, effort, body=body))

def build_reader(settings: config.Settings) -> Any:
    """Reads follow-up notes for scene changes (agents/followup.py)."""
    if settings.fake_llm:
        from ..agents.followup import FakeFollowupReader

        return FakeFollowupReader()
    import anthropic

    from ..agents.followup import ClaudeFollowupReader

    return ClaudeFollowupReader(anthropic.Anthropic())

def build(settings: config.Settings) -> tuple[Writer, Editor, Critic, Simulator]:
    writer, editor, critic = build_agents(settings)
    if settings.fake_sim:
        from ..sim.fake import FakeSimulator

        sim: Simulator = FakeSimulator()
    else:
        from ..sim.playground import PlaygroundSimulator

        sim = PlaygroundSimulator()  # the robot: REWARDSMITH_BODY (default go1)
    return writer, editor, critic, sim

def build_coach(settings: config.Settings, req: dict[str, Any] | None = None, body: str | None = None) -> Coach | None:
    """The live coach for a request: its own choice ("off" or a model), else the worker's setting.
    Offline (fake LLM) any choice but "off" gets the fake coach."""
    model = (req or {}).get("coach") or settings.coach
    if model == "off":
        return None
    if settings.fake_llm:
        from ..agents.fake import FakeCoach

        return FakeCoach()
    import anthropic

    from ..agents.coach import ClaudeCoach

    return ClaudeCoach(anthropic.Anthropic(), model, body=body)

def build_checker(settings: config.Settings, body: str | None = None) -> Checker:
    if settings.fake_llm:
        from ..agents.fake import FakeChecker

        return FakeChecker()
    import anthropic

    from ..agents.checker import ClaudeChecker

    return ClaudeChecker(anthropic.Anthropic(), settings.model, body=body)

def prewarm(sim: Simulator, settings: config.Settings) -> None:
    """Start the next request's training processes while the worker waits for one.

    Their imports and env build (~20 s) used to sit between Claude's reward and the code
    check; warmed while idle, the first gate runs on a ready process. Sized for the
    largest round any mode runs; run_many closes the ones a smaller round doesn't use.
    Each job gets the request's settings (steps, mode) when it is handed over, not now.
    """
    sim.warm_up(modes.largest_round(settings))
