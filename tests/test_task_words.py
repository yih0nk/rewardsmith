"""The keyword rules that read a request (checker.py, budget.py), against phrases that fooled them."""

import pytest

from rewardsmith.agents import checker
from rewardsmith.sim import budget
from rewardsmith.sim.scene import EMPTY


@pytest.mark.parametrize("text", [
    "walk sideways to the left", "run to the right", "move to its left", "walk backwards to the rear",
    "go to one side", "walk diagonally to the front", "trot forward", "spin in place",
])
def test_a_direction_is_not_a_place_to_reach(text):
    assert not checker.requires_reach(text)


@pytest.mark.parametrize("text", [
    "walk to the ball", "walk slowly to the ball", "go to the box on the left", "head towards the cone",
    "run to the red zone", "approach the ball", "walk to the left box",
])
def test_going_to_an_object_still_needs_reaching(text):
    assert checker.requires_reach(text)


def test_walk_sideways_gets_a_check_it_can_pass():
    spec = [{"metric": "lateral_velocity", "op": ">", "value": 0.3}, {"metric": "fell", "op": "<", "value": 0.5}]
    assert checker.validate_for_scene(spec, "walk sideways to the left", EMPTY) == [
        {**c, "value": float(c["value"])} for c in spec]


@pytest.mark.parametrize("text,still", [
    ("walk to the box and stop", True), ("stand still", True),
    ("run forward without stopping", False), ("walk in circles and never stop", False), ("keep going, don't stop", False),
])
def test_stop_only_counts_when_it_is_asked_for(text, still):
    assert ("stand_still" in checker.required_actions(text)) is still


@pytest.mark.parametrize("text", [
    "begin walking forward", "push the bowling ball to the zone", "walk to the box situated on the left",
    "walk forward, hopefully fast", "walk next to the wall",
])
def test_ordinary_words_do_not_start_a_pose_run(text):
    assert budget.plan(text, EMPTY).family == "gait"


@pytest.mark.parametrize("text", [
    "sit down", "hop on the spot", "jumping jacks", "stand on your hind legs", "bow to the crowd", "beg like a dog",
    "do a flip", "wave a front paw", "crawl under the bar",
])
def test_pose_words_still_do(text):
    assert budget.plan(text, EMPTY).family == "pose"


def test_next_to_is_a_place_not_a_second_step():
    assert budget.plan("stand next to the wall", EMPTY).kind == "simple"
    assert budget.plan("walk forward, next turn around", EMPTY).kind == "complex"


def test_the_fake_checker_measures_sideways_walking_sideways():
    from rewardsmith.agents.fake import FakeChecker

    left = FakeChecker().write_spec("walk sideways to the left")
    assert {"metric": "lateral_velocity", "op": ">", "value": 0.3} in left
    assert {"metric": "lateral_velocity", "op": "<", "value": -0.3} in FakeChecker().write_spec("walk sideways to the right")
