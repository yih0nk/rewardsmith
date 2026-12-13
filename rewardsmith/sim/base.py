from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol
from collections.abc import Callable

from .scene import SceneSpec


ROLLOUT_STEPS = 500  # 10 seconds at the Go1 control rate; shared by video and evaluations.


@dataclass
class RunResult:
    metrics: dict[str, Any]
    frames: list[bytes] = field(default_factory=list)  # PNG bytes, in time order, for the critic
    video_path: Path | None = None  # mp4 under the artifacts dir, for the board
    reward_curve: list[float] = field(default_factory=list)  # eval episode reward over training


@dataclass
class Stopped:
    """A job the live coach stopped mid-training. metrics are from its last eval."""

    reason: str
    metrics: dict[str, Any]
    reward_curve: list[float] = field(default_factory=list)


# (source, out_dir) or (source, out_dir, {"init_params": checkpoint path, "steps": n})
Job = tuple[str, Path] | tuple[str, Path, dict[str, Any]]

# Called by run_many about twice a second with the indices of the jobs still training.
# Returns {job index: reason} for the jobs to stop now (see coaching.LiveCoach).
Cull = Callable[[set[int]], dict[int, str]]

# Called by run_many the moment a job ends, with its index and what run_many will return for it,
# so the caller can start on one result (the critic) while the other jobs still train.
OnDone = Callable[[int, "RunResult | Stopped | str"], None]


class Simulator(Protocol):
    """scene (optional everywhere) is the request's scene spec; None means the plain flat floor."""

    def describe(self, scene: SceneSpec | None = None) -> str:
        """Notes for the reward writer: what `state`, `action` and `prev_action` hold."""
        ...

    def gate(self, source: str, scene: SceneSpec | None = None) -> str | None:
        """Compile and smoke-test a reward module. Return an error message, or None if it passes."""
        ...

    def run(self, source: str, out_dir: Path, scene: SceneSpec | None = None, **start: Any) -> RunResult:
        """Train a policy on this reward, roll it out, render, and measure.

        start may hold init_params (a checkpoint path to train from) and steps.
        """
        ...

    def run_many(
        self, jobs: list[Job], scene: SceneSpec | None = None, cull: Cull | None = None,
        on_done: OnDone | None = None,
    ) -> list["RunResult | Stopped | str"]:
        """Run several (source, out_dir[, start]) jobs. Same order as jobs; a failed job gives its error text.

        start is {"init_params": path, "steps": n}, either optional (see run).
        With cull, all jobs train at once and the ones it names are stopped early.
        on_done, if given, hears about each job as it ends (optional for simulators).
        """
        ...

    # SimulatorBase gives every simulator these as no-ops.
    def warm_up(self, n: int) -> None: ...

    def close_warm_pool(self) -> None: ...

    def plan_request(self, text: str, scene: SceneSpec | None = None) -> str | None: ...

    def set_evaluation_spec(self, spec: list[dict[str, Any]] | None) -> None: ...

    def set_body(self, name: str | None) -> None: ...


class SimulatorBase:
    """No-op defaults for the parts of a Simulator only some simulators need, so the worker can
    call them on any simulator. PlaygroundSimulator overrides all of them."""

    def warm_up(self, n: int) -> None:
        """Start n training processes ahead of the next round."""

    def close_warm_pool(self) -> None:
        """Release processes warm_up started that no round used."""

    def plan_request(self, text: str, scene: SceneSpec | None = None) -> str | None:
        """Pick per-request training settings; return a line for the log, or None for no plan."""
        return None

    def set_evaluation_spec(self, spec: list[dict[str, Any]] | None) -> None:
        """The success check the rollout evaluation should measure."""

    def set_body(self, name: str | None) -> None:
        """Train the next request on this body (None: the default)."""


def run_sequentially(
    sim: Simulator, jobs: list[Job], scene: SceneSpec | None = None, on_done: OnDone | None = None
) -> list[RunResult | str]:
    """run_many for simulators that train one job at a time."""
    results: list[RunResult | str] = []
    for i, (source, out_dir, *start) in enumerate(jobs):
        try:
            results.append(sim.run(source, out_dir, scene, **(start[0] if start else {})))
        except Exception as exc:
            results.append(f"{type(exc).__name__}: {exc}")
        if on_done:
            on_done(i, results[-1])
    return results
