"""Reward revision between rounds: Claude rewrites the best rewards with the critique,
the run's term curves and the runner-up beside them, and every change is a diff."""

import difflib
import json
import logging
from typing import Any
from collections.abc import Sequence

import anthropic

from .base import Attempt, Draft, Rival
from .claude import ask_json
from .references import reference
from .stream import IdeaStream, OnIdea
from .writer import WRITE_SCHEMA, system_for

log = logging.getLogger("rewardsmith.editor")


def unified_diff(old: str, new: str) -> str:
    return "".join(
        difflib.unified_diff(
            old.splitlines(keepends=True), new.splitlines(keepends=True), "reward.py (before)", "reward.py (after)"
        )
    )


MAX_HISTORY = 12
MAX_CRITIQUE = 500


def format_history(history: Sequence[Attempt]) -> str:
    lines = []
    for a in list(history)[-MAX_HISTORY:]:
        critique = a.critique if len(a.critique) <= MAX_CRITIQUE else a.critique[:MAX_CRITIQUE] + "..."
        where = f"Turn {a.turn}, round {a.round}" if a.turn > 1 else f"Round {a.round}"
        lines.append(f"- {where}, candidate {a.idx}, score {a.score:.1f}: {critique}")
    return "\n".join(lines)


def trend_section(trends: str) -> str:
    """The prompt section on how the run trained, or "" without a curve."""
    if not trends:
        return ""
    return (
        "How that run trained, eval by eval. Read it before the critique: a term that is large from "
        "the first evals while the behavior numbers stay flat is being farmed; a task term that "
        "never grows is too weak or unreachable; a behavior that improves and then falls back "
        f"points at the term that grew as it fell.\n{trends}\n\n"
    )


def rival_section(rival: Rival | None) -> str:
    """The prompt section with the search's next-best reward, or "" without one."""
    if rival is None:
        return ""
    critique = rival.critique if len(rival.critique) <= MAX_CRITIQUE else rival.critique[:MAX_CRITIQUE] + "..."
    return (
        f"Another reward from this search, scored {rival.score:.1f}. Take what it does better than the "
        f"reward above; don't copy what the critic faulted:\n```python\n{rival.source}\n```\n"
        f"What the critic said about it: {critique}\n\n"
    )


class ClaudeEditor:
    def __init__(self, client: anthropic.Anthropic, model: str, effort: str = "high", body: str | None = None):
        self.client, self.model, self.effort = client, model, effort
        self.system = system_for(body)

    def revise(
        self,
        request: str,
        env_doc: str,
        best_source: str,
        critique: str,
        metrics: dict[str, Any],
        k: int,
        history: Sequence[Attempt] = (),
        on_idea: OnIdea | None = None,
        trends: str = "",
        rival: Rival | None = None,
    ) -> list[Draft]:
        """on_idea(i, idea) is called as each revision's idea streams in. trends is how the
        run's terms moved over training; rival is the next-best reward of the search."""
        earlier = (
            f"Earlier attempts and what the critic said (don't repeat what failed):\n{format_history(history)}\n\n"
            if history
            else ""
        )
        prompt = (
            f"Environment notes:\n{env_doc}\n\n"
            f"Behavior the user wants: {request}\n\n"
            f"{reference(request, env_doc)}"
            f"Best reward so far:\n```python\n{best_source}\n```\n\n"
            f"Metrics from its rollout:\n{json.dumps(metrics, indent=2)}\n\n"
            f"{trend_section(trends)}"
            f"Critic's notes after watching the video:\n{critique}\n\n"
            f"{rival_section(rival)}"
            f"{earlier}"
            f"Write {k} revised reward modules that fix what the critic saw. If the critique names the "
            "phase where the task fails, change the terms for that phase first. "
            "Each idea should say what you changed and why."
        )
        out = ask_json(
            self.client, self.model, self.system, [{"type": "text", "text": prompt}], WRITE_SCHEMA, effort=self.effort,
            on_text=IdeaStream(on_idea) if on_idea else None,
        )
        return [Draft(c["source"], unified_diff(best_source, c["source"]), c["idea"]) for c in out["candidates"]][:k]
