import json
from pathlib import Path

import pytest

pytest.importorskip("mujoco_playground")

import numpy as np  # noqa: E402
import jax  # noqa: E402

from rewardsmith.sim import evaluation, go1, render, replay, robustness, scene, xray  # noqa: E402
from rewardsmith.sim.train import TrainResult  # noqa: E402

ROOT = Path(__file__).parent.parent / "examples"
STEPS = 12


def _noisy(params, deterministic):
    assert deterministic is False  # the trained gait is the sampled one
    return lambda obs, key: (0.3 * obs["state"][..., :12] + 0.2 * jax.random.normal(key, obs["state"].shape[:-1] + (12,)), {})


@pytest.fixture(scope="module")
def ball_env():
    spec = scene.parse(json.loads((ROOT / "scenes" / "red_ball.json").read_text()))
    return go1.make_env((ROOT / "rewards" / "walk_to_ball.py").read_text(), impl="jax", scene=spec)


def _no_render(monkeypatch):
    calls = []

    def render_rollout(env, qpos, out_dir, **kw):
        calls.append((qpos, kw))
        return out_dir / render.VIDEO_FILE, [b"png"]

    monkeypatch.setattr(render, "render_rollout", render_rollout)
    return calls


def test_one_batch_reproduces_the_separate_video_and_robustness_rollouts(ball_env, tmp_path, monkeypatch):
    result = TrainResult(make_inference_fn=_noisy, params=None)
    qpos_ref, summary_ref, mocap_ref, _ = render._rollout(ball_env, result, STEPS, evaluation.VIDEO_SEED)
    (tmp_path / "ref").mkdir()
    robust_ref = robustness.evaluate(ball_env, result, summary_ref, tmp_path / "ref", steps=STEPS)
    rows_ref = json.loads((tmp_path / "ref" / "robustness.json").read_text())["rollouts"]
    calls = _no_render(monkeypatch)

    (tmp_path / "new").mkdir()
    video, frames, metrics, robust = evaluation.evaluate(
        ball_env, result, tmp_path / "new", steps=STEPS,
        success_spec=[{"metric": "reach:ball", "op": ">=", "value": 0.8}])

    assert video == tmp_path / "new" / render.VIDEO_FILE and frames == [b"png"]
    [(qpos, kw)] = calls
    np.testing.assert_allclose(qpos, qpos_ref, atol=1e-4)  # the same video, frame for frame
    np.testing.assert_allclose(kw["mocap_pos"], mocap_ref, atol=1e-5)
    for key, value in summary_ref.items():
        assert metrics[key] == pytest.approx(value, abs=1e-4)
    assert set(metrics) >= {"target_reached", "target_start_dist", "target_min_dist", "target_fell"}
    assert 1.4 < metrics["target_start_dist"] < 3.1
    assert metrics["reach:ball"] == metrics["target_reached"]
    evidence = json.loads((tmp_path / "new" / "scene_evaluation.json").read_text())
    assert len(evidence["episodes"]) == evaluation.TARGET_ENVS
    assert {k: v for k, v in robust.items() if k != "robust_s"} == {k: v for k, v in robust_ref.items() if k != "robust_s"}
    rows = json.loads((tmp_path / "new" / "robustness.json").read_text())["rollouts"]
    assert [r["name"] for r in rows] == [r["name"] for r in rows_ref]
    for row, ref in zip(rows, rows_ref):
        for key in ("forward_velocity", "yaw_rate", "base_height", "fell", "rollout_steps", "mass_kg", "floor_friction"):
            assert row[key] == pytest.approx(ref[key], abs=1e-4), (row["name"], key)


def test_without_robustness_or_a_target_only_the_video_env_runs(tmp_path, monkeypatch):
    env = go1.make_env((ROOT / "rewards" / "walk_backwards.py").read_text(), impl="jax")
    batches = []
    real = robustness.run_batch
    monkeypatch.setattr(robustness, "run_batch", lambda *a, **k: batches.append(len(a[4])) or real(*a, **k))
    _no_render(monkeypatch)

    _, _, metrics, robust = evaluation.evaluate(
        env, TrainResult(make_inference_fn=_noisy, params=None), tmp_path, robust=False, steps=STEPS
    )

    assert batches == [1] and robust == {}
    assert "target_reached" not in metrics and metrics["rollout_steps"] <= STEPS
    assert not (tmp_path / "robustness.json").exists()


@pytest.mark.parametrize("floor", ["1", "0"])
def test_the_xray_adds_up_to_the_reward_ppo_was_paid(tmp_path, monkeypatch, floor):
    monkeypatch.setenv("REWARDSMITH_REWARD_FLOOR", floor)
    env = go1.make_env((ROOT / "rewards" / "walk_backwards.py").read_text(), impl="jax")
    _no_render(monkeypatch)

    _, _, metrics, _ = evaluation.evaluate(
        env, TrainResult(make_inference_fn=_noisy, params=None), tmp_path, robust=False, steps=STEPS
    )

    data = xray.read(tmp_path)
    assert set(data["terms"]) == set(robustness.term_names(env)) and data["dt"] == env.dt
    assert data["floor"] is (floor == "1")
    steps = len(data["paid"])
    assert steps == metrics["rollout_steps"] and all(len(v) == steps for v in data["terms"].values())
    summed = np.sum([data["terms"][k] for k in data["terms"]], axis=0) * env.dt
    expected = np.clip(summed, 0.0 if floor == "1" else -1e4, 1e4)
    np.testing.assert_allclose(data["paid"], expected, rtol=1e-3, atol=1e-5)


def test_the_replay_places_every_body_where_the_video_shows_it(ball_env, tmp_path, monkeypatch):
    calls = _no_render(monkeypatch)
    evaluation.evaluate(ball_env, TrainResult(make_inference_fn=_noisy, params=None), tmp_path, robust=False,
                        steps=STEPS)
    [(qpos, kw)] = calls

    data = json.loads((tmp_path / replay.REPLAY_FILE).read_text())
    assert data["body"] == "go1" and data["dt"] == pytest.approx(ball_env.dt * replay.FRAME_STRIDE)
    assert len(data["frames"]) == len(qpos[::replay.FRAME_STRIDE])
    nbody = ball_env.mj_model.nbody
    assert len(data["bodies"]) == nbody and all(len(f) == nbody * 7 for f in data["frames"])
    trunk = data["bodies"].index("trunk")
    for f, row in zip(data["frames"], qpos[::replay.FRAME_STRIDE]):
        np.testing.assert_allclose(f[trunk * 7: trunk * 7 + 3], row[:3], atol=2e-3)  # the free joint is the trunk
    kinds = {g["type"] for g in data["geoms"]}
    assert "mesh" in kinds and "sphere" in kinds  # the robot's meshes and the ball
    [ball] = [g for g in data["geoms"] if g["type"] == "sphere"]
    assert ball["rgba"][:3] != [0.5, 0.5, 0.5]  # the scene's colour, from the ball's material
    assert all(g["mesh"] in json.loads((ROOT.parent / "web" / "public" / "meshes" / "go1.json").read_text())
               for g in data["geoms"] if g["type"] == "mesh")
