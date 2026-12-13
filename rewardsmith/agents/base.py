from dataclasses import dataclass, field
from typing import Any, Protocol
from collections.abc import Callable, Sequence

from ..sim.base import RunResult
from ..sim.scene import SceneSpec

# Every reward a writer or editor produces must define exactly this function.
REWARD_CONTRACT = '''\
import jax
import jax.numpy as jnp

def reward(state, action, prev_action) -> dict[str, jax.Array]:
    """Return named reward terms as scalars. The trainer sums them.
    Use only jax / jnp and the fields described in the environment notes."""
'''


@dataclass
class Draft:
    """A candidate reward from a writer or editor. Plain strings (writer) and
    (source, diff) pairs (editor) are still accepted wherever a Draft is."""

    source: str
    diff: str | None = None  # against the reward it revises; None for first drafts
    idea: str | None = None  # what this candidate tries, in the agent's words, for the board
    parent: str | None = field(default=None, repr=False)  # the source it revises; set by the orchestrator


@dataclass
class Attempt:
    """A scored candidate from an earlier round, so revisions don't repeat old mistakes."""

    round: int
    idx: int
    score: float
    critique: str
    turn: int = 1  # the conversation turn it ran in; a follow-up's editor sees every turn's attempts


@dataclass
class Rival:
    """Another scored reward from the same search, shown to the editor beside the one it revises."""

    score: float
    source: str
    critique: str


@dataclass
class Review:
    score: float  # 0 to 10: how well the rollout matches the request
    critique: str  # what went wrong and what to change
    reward_hacking: bool = False  # the critic's verdict, stored for the board and hall of fame


@dataclass
class Observation:
    """The live coach's read of one candidate at one eval (see agents/coach.py)."""

    verdict: str  # continue | revise | kill
    note: str  # one plain-English line for the board
    diagnosis: str  # for the editor: what to change in the reward and why
    latency_s: float = 0.0
    cost_usd: float = 0.0


# on_idea(i, idea): called as candidate i's one-line idea streams in, so the board shows it early.
OnIdea = Callable[[int, str], None]


class Writer(Protocol):
    def write(self, request: str, env_doc: str, k: int, on_idea: OnIdea | None = None) -> list[Draft] | list[str]: ...

    def fix(self, source: str, error: str, env_doc: str) -> str: ...


class Editor(Protocol):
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
    ) -> list[Draft] | list[tuple[str, str]]:
        """Return k revisions, each with its diff against best_source. trends is how the run's
        terms moved (sim.progress.term_trends); rival is the search's next-best reward."""
        ...


class Critic(Protocol):
    def review(self, request: str, result: RunResult, check: dict[str, Any] | None = None) -> Review:
        """check is checker.evaluate()'s result for this run, when the request has a success spec."""
        ...


class Checker(Protocol):
    def write_spec(self, request: str, scene: SceneSpec | None = None) -> list[dict[str, Any]]:
        """A validated success spec (see checker.py), written before any training."""
        ...


class Scener(Protocol):
    """Turns a request into a scene spec dict (see sim/scene.py), before any reward is written."""

    def make(self, request: str) -> dict[str, Any]: ...

    def fix(self, request: str, spec: dict[str, Any], error: str) -> dict[str, Any]: ...


class Coach(Protocol):
    def observe(
        self,
        request: str,
        source: str,
        curve: Sequence[dict[str, Any]],
        total_steps: int,
        spec: list[dict[str, Any]] | None = None,
        frames: Sequence[bytes] = (),
    ) -> Observation:
        """curve: the candidate's progress.json curve so far (eval 0 is the untrained policy)."""
        ...
