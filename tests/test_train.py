from pathlib import Path

import pytest

pytest.importorskip("mujoco_playground")

from brax.training import acting  # noqa: E402

from rewardsmith.sim import go1, train  # noqa: E402

WALK_BACKWARDS = (Path(__file__).parent.parent / "examples" / "rewards" / "walk_backwards.py").read_text()


def test_the_evaluator_compiles_once(monkeypatch):
    """brax used to recompile the 1000-step eval rollout after the first eval (train._unpmap_plain)."""
    made = []

    class Recording(acting.Evaluator):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            made.append(self)

    monkeypatch.setattr(acting, "Evaluator", Recording)
    result = train.train(go1.make_env(WALK_BACKWARDS, impl="jax"), "smoke")

    assert len(result.curve) == 3  # the initial eval plus two more
    [evaluator] = made
    assert evaluator._generate_eval_unroll._cache_size() == 1
    assert train.ppo._unpmap is train._BRAX_UNPMAP  # brax is left as we found it


@pytest.mark.parametrize("env, expected", [({}, True), ({"REWARDSMITH_XLA_AUTOTUNE": "1"}, False)])
def test_xla_gpu_autotuning_is_off_unless_asked_for(env, expected):
    import os
    import subprocess
    import sys

    code = "import os; import rewardsmith.sim.playground; print(os.environ.get('XLA_FLAGS', ''))"
    child_env = {k: v for k, v in os.environ.items() if k not in ("XLA_FLAGS", "REWARDSMITH_XLA_AUTOTUNE")}
    out = subprocess.run([sys.executable, "-c", code], env={**child_env, **env}, capture_output=True, text=True, check=True)
    assert ("--xla_gpu_autotune_level=0" in out.stdout) == expected


@pytest.mark.parametrize("steps, between", [(10_000_000, 320), (5_000_000, 160), (3_000_000, 100), (20_000_000, 620)])
def test_steps_between_forced_resets_follow_the_step_budget(steps, between):
    """brax's epoch size sets it. All but 20M are shorter than the 500-step check (docs/known-issues.md)."""
    assert train.steps_between_resets(train.ppo_kwargs("round", {"num_timesteps": steps})) == between


def test_without_forced_resets_a_robot_runs_the_whole_episode():
    kwargs = train.ppo_kwargs("round", {"num_resets_per_eval": 0})
    assert train.steps_between_resets(kwargs) == kwargs["episode_length"] == 1000
