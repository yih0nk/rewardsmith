"""The benchmark cases: each team-plan behavior with a fixed success check.

Each check is a success spec (see agents/checker.py) written here, before any run, from
the metrics the rollout reports: forward, lateral and yaw velocity (and their absolute
values), base_height, upright, fell, and the pose metrics (feet off the floor, how long
they are held off, pitch and roll; sim/pose.py). Where a check stands in for the team
plan's original measurement, `proxy` says how. One behavior still can't be checked: `limp`
needs one foot's contact on its own, which no metric reports yet. It has no spec, and the
report lists it as unmeasured instead of failed.

Thresholds are the team plan's first guesses; tune them against the stock robot.
"""

from dataclasses import dataclass
from typing import Any

from ..sim.go1_spec import STANDING_HEIGHT

NO_FALL = {"metric": "fell", "op": "<", "value": 0.5}


@dataclass(frozen=True)
class Case:
    slug: str
    prompt: str  # the request text, word for word
    spec: tuple[dict[str, Any], ...] | None  # None: no metric can check it yet
    proxy: str = ""  # how the spec differs from the team plan's check, if it does
    reference: bool = False  # not one of the 8 behaviors: the hand-written-reward comparison


def _spec(*clauses: dict[str, Any]) -> tuple[dict[str, Any], ...]:
    return (*clauses, NO_FALL)


def _c(metric: str, op: str, value: float) -> dict[str, Any]:
    return {"metric": metric, "op": op, "value": value}


CASES: tuple[Case, ...] = (
    Case("walk_backwards", "walk backwards", _spec(_c("forward_velocity", "<", -0.3))),
    Case(
        "walk_left",
        "walk sideways to the left",
        _spec(_c("lateral_velocity", ">", 0.3), _c("abs_forward_velocity", "<", 0.15)),
    ),
    Case(
        "spin",
        "spin in place",
        _spec(
            _c("abs_yaw_rate", ">", 1.0),
            _c("abs_forward_velocity", "<", 0.15),
            _c("abs_lateral_velocity", "<", 0.15),
        ),
        proxy="low mean forward and sideways speed stands in for base drift under 0.5 m",
    ),
    Case(
        "run_fast",
        "run forward as fast as you can",
        _spec(_c("forward_velocity", ">", 1.0)),
        proxy="one rollout not falling stands in for a fall rate under 10%",
    ),
    Case(
        "crouch_walk",
        "walk forward while crouching low",
        _spec(_c("base_height", "<", round(0.7 * STANDING_HEIGHT, 3)), _c("forward_velocity", ">", 0.2)),
    ),
    Case("limp", "walk forward without using the front right leg", None, proxy="needs a per-foot contact metric"),
    Case(
        "pronk",
        "hop with all four feet leaving the ground together",
        _spec(_c("front_feet_off", ">=", 0.25), _c("rear_feet_off", ">=", 0.25), _c("feet_off_mean", ">=", 1.5),
              _c("upright", ">=", 0.8)),
        proxy="both front and both rear feet off the floor a quarter of the time each stands in for "
        "all four off together over 20% of the time",
    ),
    Case(
        "hind_stand",
        "stand up on the hind legs",
        # The height rules out sitting on the rump with the front legs up, which has the same pitch.
        _spec(_c("front_feet_off", ">=", 0.6), _c("pitch_deg", ">=", 45.0), _c("base_height", ">=", 0.3),
              _c("front_off_held_s", ">=", 2.0)),
    ),
    # Compared against examples/rewards/walk_forward.py, the team's hand-written reward,
    # whose regression baseline is in regression/baseline.json.
    Case("walk_forward", "walk forward", _spec(_c("forward_velocity", ">", 0.3)), reference=True),
)

BY_SLUG = {c.slug: c for c in CASES}
