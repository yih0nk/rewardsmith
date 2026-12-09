from pathlib import Path

import pytest

pytest.importorskip("mujoco_playground")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from rewardsmith.sim import go1  # noqa: E402
from rewardsmith.sim.go1_spec import FEATURES, describe  # noqa: E402

WALK_BACKWARDS = (Path(__file__).parent.parent / "examples" / "rewards" / "walk_backwards.py").read_text()


@pytest.fixture(scope="module")
def env():
    return go1.make_env(WALK_BACKWARDS)


def test_terms_come_from_the_reward(env):
    assert env.term_names == ("backward", "no_sideways", "no_spin", "smooth", "upright")


def test_reset_and_step_use_generated_terms(env):
    state = jax.jit(env.reset)(jax.random.PRNGKey(0))
    assert jnp.all(state.info["command"] == 0)  # no joystick command
    step = jax.jit(env.step)
    for _ in range(3):
        state = step(state, jnp.zeros(env.action_size))
    assert jnp.isfinite(state.reward)
    assert {f"reward/{t}" for t in env.term_names} <= set(state.metrics)
    assert "reward/tracking_lin_vel" not in state.metrics


def test_features_match_the_spec(env):
    state = jax.jit(env.reset)(jax.random.PRNGKey(1))
    contact = jnp.zeros(4, dtype=bool)
    feats = env.features(state.data, state.info, contact)
    assert set(feats) == {f.name for f in FEATURES}
    for f in FEATURES:
        assert jnp.shape(feats[f.name]) == f.shape, f.name
    assert 0.2 < float(feats["base_height"]) < 0.35


def test_describe_lists_every_feature():
    text = describe()
    assert all(f'state["{f.name}"]' in text for f in FEATURES)


@pytest.mark.parametrize(
    "source, message",
    [
        ("def nope(:", "SyntaxError"),
        ("def other(): pass", "named reward"),
        ("def reward(s, a, p):\n    return {}", "non-empty dict"),
        ("import jax.numpy as jnp\ndef reward(s, a, p):\n    return {'x': s['joint_pos']}", "scalar"),
        ("def reward(s, a, p):\n    return {'x': s['missing']}", "raised"),
    ],
)
def test_bad_rewards_raise_reward_error(source, message):
    with pytest.raises(go1.RewardError, match=message):
        go1.make_env(source)


# Scenes: objects add features, observations and per-episode placement.

from rewardsmith.sim import scene as scene_mod  # noqa: E402
from rewardsmith.sim.go1_spec import features_for  # noqa: E402

WALK_TO_BALL = (Path(__file__).parent.parent / "examples" / "rewards" / "walk_to_ball.py").read_text()
SCENE = scene_mod.parse({
    "objects": [
        {"name": "ball", "kind": "ball", "color": "red", "size": [0.15], "distance": [1.5, 3.0], "bearing": [-90, 90]},
        {"name": "crate", "kind": "box", "color": "blue", "size": [0.4, 0.4, 0.3], "distance": [2.0, 2.5],
         "bearing": 180, "movable": True, "mass": 2.0},
        {"name": "goal", "kind": "zone", "color": "green", "size": [0.5], "distance": 3.0, "bearing": -90},
    ],
    "target": "ball",
})


@pytest.fixture(scope="module")
def scene_env():
    return go1.make_env(WALK_TO_BALL, scene=SCENE)


@pytest.fixture(scope="module")
def scene_states(scene_env):
    reset = jax.jit(jax.vmap(scene_env.reset))
    return reset(jax.random.split(jax.random.PRNGKey(3), 16))


@pytest.fixture(scope="module")
def scene_state(scene_env):
    # Warp includes shared/empty work buffers that cannot be unbatched with x[0].
    return jax.jit(scene_env.reset)(jax.random.PRNGKey(3))


def test_scene_features_match_the_spec(scene_env, scene_state):
    state = scene_state
    feats = scene_env.features(state.data, state.info, jnp.zeros(4, dtype=bool))
    expected = features_for(SCENE)
    assert set(feats) == {f.name for f in expected}
    for f in expected:
        assert jnp.shape(feats[f.name]) == f.shape, f.name
    assert "crate_vel" in feats and "ball_vel" not in feats  # velocity only for movable objects
    assert jnp.allclose(feats["target_dist"], feats["ball_dist"])
    assert jnp.shape(feats["joint_pos"]) == (12,)  # the crate's free joint stays out of the robot's slice


def test_objects_are_placed_afresh_within_their_ranges(scene_env, scene_states):
    feats = jax.vmap(lambda d: scene_env.scene_features(d))(scene_states.data)
    dist = feats["ball_dist"]  # from the base, which starts where the ranges are measured from
    assert jnp.all((dist > 1.5 - 0.01) & (dist < 3.0 + 0.01))
    assert jnp.all(jnp.abs(feats["ball_heading_err"]) <= jnp.pi / 2 + 0.01)
    assert jnp.all(jnp.abs(jnp.abs(feats["crate_heading_err"]) - jnp.pi) < 0.01)  # straight behind
    assert float(jnp.std(feats["ball_pos"][:, 0])) > 0.1  # a different spot each episode
    assert jnp.allclose(feats["goal_dist"], 3.0, atol=0.01)


def test_scene_adds_to_the_observation(env, scene_env, scene_states):
    plain = jax.jit(env.reset)(jax.random.PRNGKey(0))
    per_object = 5 * 3 + 2  # rel x, y, dist, cos, sin each; crate also has velocity
    assert scene_states.obs["state"].shape[-1] == plain.obs["state"].shape[-1] + per_object  # no time: see go1.py
    assert scene_states.obs["privileged_state"].shape[-1] == plain.obs["privileged_state"].shape[-1] + per_object


def test_scene_env_steps_with_finite_rewards(scene_env, scene_state):
    state = scene_state
    step = jax.jit(scene_env.step)
    for _ in range(3):
        state = step(state, jnp.zeros(scene_env.action_size))
    assert jnp.isfinite(state.reward)
    assert float(state.data.time) > 0
    feats = scene_env.features(state.data, state.info, jnp.zeros(4, dtype=bool))
    assert float(feats["time"]) == pytest.approx(3 * scene_env.dt, rel=1e-3)


def test_rough_terrain_scene_builds():
    rough = scene_mod.parse({"terrain": "rough"})
    env = go1.make_env(WALK_BACKWARDS, scene=rough)
    assert env.mj_model.geom("floor").type == 1  # mjGEOM_HFIELD
    assert env._config.njmax > 40
    # No objects, so no mocap bodies: reset and step must still work, with the plain observation.
    state = jax.jit(env.step)(jax.jit(env.reset)(jax.random.PRNGKey(0)), jnp.zeros(env.action_size))
    assert jnp.isfinite(state.reward)
    plain = jax.jit(go1.make_env(WALK_BACKWARDS).reset)(jax.random.PRNGKey(0))
    assert state.obs["state"].shape == plain.obs["state"].shape


def test_reward_reading_a_missing_object_is_refused():
    source = "def reward(s, a, p):\n    return {'x': s['cube_dist']}"
    with pytest.raises(go1.RewardError, match="cube_dist"):
        go1.make_env(source, scene=SCENE)


def test_behavior_metrics_are_reported_at_reset_and_step_only_when_asked():
    plain = jax.jit(go1.make_env(WALK_BACKWARDS, impl="jax").reset)(jax.random.PRNGKey(0))
    assert not any(k.startswith("behavior/") for k in plain.metrics)  # default training is unchanged

    env = go1.make_env(WALK_BACKWARDS, impl="jax", behavior_metrics=True)
    state = jax.jit(env.reset)(jax.random.PRNGKey(0))
    names = {"forward_velocity", "lateral_velocity", "yaw_rate", "base_height", "upright"}
    assert {f"behavior/{n}" for n in names} <= set(state.metrics)
    state = jax.jit(env.step)(state, jnp.zeros(env.action_size))
    assert float(state.metrics["behavior/upright"]) > 0.9  # standing at the start


PUSH_SCENE = scene_mod.parse((Path(__file__).parent.parent / "examples" / "scenes" / "ball_to_zone.json").read_text())
PUSH_TO_ZONE = (Path(__file__).parent.parent / "examples" / "rewards" / "push_to_zone.py").read_text()


def test_goal_features_measure_the_object_against_the_goal():
    env = go1.make_env(PUSH_TO_ZONE, scene=PUSH_SCENE)
    state = jax.jit(env.reset)(jax.random.PRNGKey(5))
    # Roll the ball toward the goal at 1 m/s and check the features agree.
    ball, goal = state.data.xpos[env._placed[0].body_id], state.data.xpos[env._placed[1].body_id]
    gap = goal[:2] - ball[:2]
    dof = env._placed[0].dof_adr
    data = state.data.replace(qvel=state.data.qvel.at[dof:dof + 2].set(gap / jnp.linalg.norm(gap)))
    feats = env.features(data, state.info, jnp.zeros(4, dtype=bool))
    assert set(feats) == {f.name for f in features_for(PUSH_SCENE)}
    assert float(feats["target_to_goal_dist"]) == pytest.approx(float(jnp.linalg.norm(gap)), rel=1e-4)
    assert float(feats["target_to_goal_speed"]) == pytest.approx(1.0, rel=1e-4)
    rel = feats["target_to_goal_rel"][:2]  # in the heading frame: same length, rotated
    assert float(jnp.linalg.norm(rel)) == pytest.approx(float(jnp.linalg.norm(gap)), rel=1e-4)
    assert jnp.allclose(rel, feats["goal_rel_pos"][:2] - feats["ball_rel_pos"][:2], atol=1e-4)


def test_behavior_metrics_track_the_scene_task():
    env = go1.make_env(PUSH_TO_ZONE, scene=PUSH_SCENE, behavior_metrics=True)
    state = jax.jit(env.reset)(jax.random.PRNGKey(0))
    assert {"behavior/target_dist", "behavior/target_to_goal_dist"} <= set(state.metrics)


def test_a_robot_standing_under_sampled_action_noise_counts_as_standing_still(env):
    """Zero-mean action noise (what a sampled rollout adds) jitters the base; that is still standing still."""
    import numpy as np

    from rewardsmith.sim import outcomes, scene_eval
    from rewardsmith.sim.scene import EMPTY

    observe = scene_eval.observer(env)

    def rollout(key):
        def step(state, k):
            state = env.step(state, 0.1 * jax.random.normal(k, (env.action_size,)))
            o = observe(state)
            return state, {name: o[name] for name in ("base", "up", "speed", "yaw_rate", "done")}

        return jax.lax.scan(step, env.reset(key), jax.random.split(key, 250))[1]

    samples = jax.jit(rollout)(jax.random.PRNGKey(0))
    rows = [{name: np.asarray(v)[t].tolist() for name, v in samples.items()} for t in range(250)]
    start, frames = rows[49], rows[50:]  # after the reset drop settles
    # Single steps break the old per-step limits, which is why the check could never pass.
    assert max(f["speed"] for f in frames) > 0.1 and max(abs(f["yaw_rate"]) for f in frames) > 0.2
    rates, _ = outcomes.evaluate(EMPTY, [{"start": start, "frames": frames}], env.dt, ["stand_still"])
    assert rates["stand_still"] == 1.0
