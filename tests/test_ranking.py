from rewardsmith import ranking
from rewardsmith.agents import checker

WALK = [{"metric": "forward_velocity", "op": ">=", "value": 0.3}, {"metric": "fell", "op": "<", "value": 0.5}]


def _check(speed: float, fell: float = 0.0) -> dict:
    return checker.evaluate(WALK, {"forward_velocity": speed, "fell": fell})


def test_clause_margin_is_a_signed_fraction_of_the_threshold():
    clauses = _check(0.45)["clauses"]
    assert clauses[0]["margin"] == 0.5  # 0.15 over a 0.3 threshold
    assert clauses[1]["margin"] == 1.0  # never fell, against < 0.5
    assert _check(0.15)["clauses"][0]["margin"] == -0.5
    assert checker.evaluate(WALK, {})["clauses"][0]["margin"] is None


def test_margin_is_clipped_and_scaled_for_a_zero_threshold():
    assert _check(3.0)["clauses"][0]["margin"] == 3.0
    spec = [{"metric": "forward_velocity", "op": "<", "value": 0.0}]
    # A threshold of 0 has no scale of its own: 5% of the metric's 6 m/s range stands in.
    assert checker.evaluate(spec, {"forward_velocity": -0.15})["clauses"][0]["margin"] == 0.5


def test_tied_critic_scores_are_split_by_the_measurements():
    # The rough-terrain round: every run got 7.0 while the speed doubled.
    slow, fast = ranking.key(True, 7.0, _check(0.49)), ranking.key(True, 7.0, _check(0.96))
    assert fast > slow
    assert ranking.why(fast, slow) == "it clears the success check by more"


def test_one_critic_point_inside_a_band_does_not_outrank_a_clear_margin():
    assert ranking.key(True, 7.0, _check(0.96)) > ranking.key(True, 8.0, _check(0.31))


def test_band_and_pass_still_come_first():
    assert ranking.key(True, 5.0, _check(0.31)) > ranking.key(False, 9.0, _check(0.29))
    assert ranking.key(True, 7.0, _check(0.31)) > ranking.key(True, 6.0, _check(3.0))
    assert ranking.key(True, 4.0, _check(0.31, fell=1.0)) < ranking.key(True, 5.0, _check(0.31))
    assert ranking.band(4.0) == 0 and ranking.band(5.0) == 1 and ranking.band(7.0) == 2


def test_without_a_check_the_score_decides_inside_a_band():
    assert ranking.key(True, 8.0) > ranking.key(True, 7.0)
    assert ranking.margins({"pass": True, "clauses": [{"metric": "fell", "pass": True}]}) == (0.0, 0.0)


def test_among_failures_the_run_closest_to_passing_wins():
    assert ranking.key(False, 4.0, _check(0.25)) > ranking.key(False, 4.0, _check(0.05))


def test_a_round_of_tied_scores_picks_the_run_that_clears_the_check_by_most(tmp_path):
    from dataclasses import replace

    from rewardsmith import config, db
    from rewardsmith.agents.base import Review
    from rewardsmith.agents.fake import FakeCritic, FakeEditor, FakeWriter
    from rewardsmith.orchestrator import run_request
    from rewardsmith.sim.fake import FakeSimulator

    speeds = iter([0.4, 0.9, 0.6])

    class SpeedSimulator(FakeSimulator):
        def run(self, source, out_dir, scene=None, **start):
            result = super().run(source, out_dir, scene, **start)
            return replace(result, metrics={**result.metrics, "forward_velocity": next(speeds), "fell": 0.0})

    class FlatCritic(FakeCritic):
        def review(self, request, result, check=None):
            return Review(7.0, "does it reliably")

    s = config.Settings(
        db_path=tmp_path / "t.db", artifacts_dir=tmp_path / "artifacts", model="claude-opus-5-5",
        env_name="Go1JoystickFlatTerrain", candidates_per_round=3, max_rounds=1, min_rounds=1,
        success_score=8, fake_sim=True, fake_llm=True,
    )
    conn = db.connect(s.db_path)
    rid = db.create_request(conn, "walk forward")
    db.set_success_spec(conn, rid, WALK)
    req = db.claim_next_request(conn)

    best = run_request(conn, s, req, FakeWriter(), FakeEditor(), FlatCritic(), SpeedSimulator())

    detail = db.get_request(conn, rid)
    candidates = detail["rounds"][0]["candidates"]
    assert [c["score"] for c in candidates] == [7.0, 7.0, 7.0]
    assert best is not None and best.candidate_id == candidates[1]["id"] == detail["best_candidate_id"]
    assert any("it clears the success check by more" in e["message"] for e in detail["events"]), [e["message"] for e in detail["events"]]
