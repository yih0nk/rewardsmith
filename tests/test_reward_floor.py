"""The floor on a step's reward (clipped below at 0), and the switch that removes it."""

import pytest

pytest.importorskip("mujoco_playground")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from rewardsmith.sim import go1, go1_spec  # noqa: E402

# Pays +1 for every metre per second of rising and charges the same for falling: with the floor
# the charge never lands, so bobbing up and down earns reward each cycle.
PROGRESS_ONLY = '''
import jax.numpy as jnp

def reward(state, action, prev_action):
    return {"rise": 50.0 * state["base_lin_vel"][2], "debt": jnp.float32(-1.0)}
'''


def _rewards(monkeypatch, floor: str) -> list[float]:
    monkeypatch.setenv("REWARDSMITH_REWARD_FLOOR", floor)
    env = go1.make_env(PROGRESS_ONLY, impl="jax")
    state = jax.jit(env.reset)(jax.random.PRNGKey(0))
    step = jax.jit(env.step)
    out = []
    for i in range(25):  # legs pushed down then pulled up: the base rises and falls
        state = step(state, jnp.full(env.action_size, 1.0 if (i // 5) % 2 else -1.0))
        out.append(float(state.reward))
    return out


def test_with_the_floor_a_falling_step_costs_nothing(monkeypatch):
    rewards = _rewards(monkeypatch, "1")
    assert min(rewards) == 0.0 and max(rewards) > 0.0


def test_without_the_floor_the_same_steps_are_charged(monkeypatch):
    floored, signed = _rewards(monkeypatch, "1"), _rewards(monkeypatch, "0")
    assert min(signed) < 0.0
    # Same physics, so every step the floor let through is unchanged; only the clipped ones differ.
    for kept, raw in zip(floored, signed):
        assert kept == pytest.approx(max(raw, 0.0), abs=1e-6)
    assert sum(signed) < sum(floored)


def test_the_writer_is_told_which_rule_applies(monkeypatch):
    monkeypatch.delenv("REWARDSMITH_REWARD_FLOOR", raising=False)
    assert go1_spec.reward_floor()
    notes = go1_spec.describe()
    assert "clipped below at 0" in notes and "going back and forth" in notes
    monkeypatch.setenv("REWARDSMITH_REWARD_FLOOR", "0")
    assert not go1_spec.reward_floor()
    notes = go1_spec.describe()
    assert "kept signed" in notes and "clipped below at 0" not in notes
