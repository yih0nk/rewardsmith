"""What the editor is shown beside the critique: the run's per-term curve and the runner-up."""

from pathlib import Path

from rewardsmith import config, db
from rewardsmith.agents.base import Rival
from rewardsmith.agents.editor import rival_section, trend_section
from rewardsmith.agents.fake import FakeCritic, FakeEditor, FakeWriter
from rewardsmith.orchestrator import run_request
from rewardsmith.sim import progress
from rewardsmith.sim.fake import FakeSimulator


def _curve(out_dir: Path, points: list[dict]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    progress.write_atomic(out_dir / progress.PROGRESS_FILE, {"stage": "done", "curve": points})


def test_term_trends_lists_each_term_over_the_evals_largest_first(tmp_path):
    _curve(tmp_path, [
        {"steps": 0, "episode_reward": 1.0, "terms": {"task": 0.0, "upright": 200.0}, "behavior": {"forward_velocity": 0.0}},
        {"steps": 2_600_000, "episode_reward": 40.0, "terms": {"task": 5.0, "upright": 900.0},
         "behavior": {"forward_velocity": 0.01}},
        {"steps": 5_200_000, "episode_reward": 41.0, "terms": {"task": 6.0, "upright": 950.0, "late": None},
         "behavior": {"forward_velocity": 0.02}},
    ])
    text = progress.term_trends(tmp_path)
    lines = text.splitlines()
    assert lines[0] == "Steps at each eval: 0.0M > 2.6M > 5.2M (the first is before training)."
    assert "- upright: 200 > 900 > 950" in lines and "- task: 0 > 5 > 6" in lines
    assert lines.index("- upright: 200 > 900 > 950") < lines.index("- task: 0 > 5 > 6")  # the farmed term leads
    assert "- late: ? > ? > ?" in lines  # a term a point didn't report, or reported as NaN
    assert "- forward_velocity: 0 > 0.01 > 0.02" in lines


def test_term_trends_is_empty_without_a_curve(tmp_path):
    assert progress.term_trends(tmp_path) == "" and progress.term_trends(None) == ""
    _curve(tmp_path, [{"steps": 0, "episode_reward": 0.0}])
    assert progress.term_trends(tmp_path) == ""  # one point is no trend


def test_prompt_sections_are_empty_without_context():
    assert trend_section("") == "" and rival_section(None) == ""
    assert "- task: 0 > 5" in trend_section("- task: 0 > 5")
    section = rival_section(Rival(6.5, "def reward(): ...", "x" * 900))
    assert "scored 6.5" in section and "def reward(): ..." in section and "x" * 501 not in section


def test_the_editor_gets_the_parents_curve_and_the_runner_up(tmp_path):
    seen: list[dict] = []

    class WatchingEditor(FakeEditor):
        def revise(self, request, env_doc, best_source, critique, metrics, k, history=(), on_idea=None, trends="",
                   rival=None):
            seen.append({"source": best_source, "trends": trends, "rival": rival})
            return super().revise(request, env_doc, best_source, critique, metrics, k, on_idea=on_idea)

    s = config.Settings(
        db_path=tmp_path / "t.db", artifacts_dir=tmp_path / "artifacts", model="claude-opus-5-5",
        env_name="Go1JoystickFlatTerrain", candidates_per_round=2, max_rounds=2, min_rounds=2,
        success_score=99, fake_sim=True, fake_llm=True,
    )
    conn = db.connect(s.db_path)
    db.create_request(conn, "walk backwards")
    run_request(conn, s, db.claim_next_request(conn), FakeWriter(), WatchingEditor(), FakeCritic(), FakeSimulator())

    assert len(seen) == 2  # round 2 revises the top two of round 1
    for call in seen:
        assert call["trends"].startswith("Steps at each eval:") and "Reward terms" in call["trends"]
        assert call["rival"] is not None and call["rival"].source != call["source"]
    assert {seen[0]["rival"].source, seen[1]["rival"].source} == {seen[0]["source"], seen[1]["source"]}
