"""PPO training for a Go1Env, with timing and a per-term reward curve.

Presets trade quality for time. "smoke" is for a laptop CPU, "round" for one
search round on the GPU, "final" for the winning reward. Tune "round" from the
measured run time: it sets how many candidates and rounds fit in the weekend.
"""

import functools
import json
import math
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import jax_compat  # noqa: F401  (must come before brax's PPO trainer)
import jax
import jax.numpy as jnp
import numpy as np
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo
from mujoco_playground import wrapper
from mujoco_playground.config import locomotion_params

from . import checkpoints
from .bodies import get_body
from .go1 import Go1Env

# Overrides on top of Playground's tuned PPO config for the body's env (the Go1 joystick's by default).
# brax requires batch_size * num_minibatches to be a multiple of num_envs.
PRESETS: dict[str, dict[str, Any]] = {
    "smoke": dict(
        num_timesteps=60_000, num_envs=32, batch_size=32, num_minibatches=4, unroll_length=10,
        num_updates_per_batch=2, episode_length=200, num_evals=3, num_eval_envs=16, num_resets_per_eval=0,
    ),
    # On the 4090 the walk-backwards reward was at 94% of its final score by 6.5M steps.
    # brax rounds the step count up to whole eval blocks, and Playground's
    # num_resets_per_eval=10 (tuned for 100M+ steps) made those blocks 6.55M, so
    # 10M became 13.1M, and every robot was reset after just 40 steps. With one
    # reset per eval it is 10.5M steps and the same final reward (scripts/bench_train.py).
    "round": dict(num_timesteps=10_000_000, num_evals=5, num_eval_envs=128, num_resets_per_eval=1),
    "final": dict(num_timesteps=100_000_000, num_evals=10),
}


@dataclass
class CurvePoint:
    steps: int
    wall_s: float
    episode_reward: float
    terms: dict[str, float]
    # Go1Env.behavior() averaged over each eval episode, plus its mean length in steps
    # (below 1000 means some robots fell). Comparable across rewards.
    behavior: dict[str, float] = field(default_factory=dict)


@dataclass
class TrainResult:
    make_inference_fn: Callable[..., Any]
    params: Any
    curve: list[CurvePoint] = field(default_factory=list)
    compile_s: float = 0.0  # start to first eval, mostly JIT
    train_s: float = 0.0  # total wall time
    num_timesteps: int = 0
    randomized: bool = False  # trained on domain-randomized robots

    @property
    def steps_per_s(self) -> float:
        run = self.train_s - self.compile_s
        return self.num_timesteps / run if run > 0 else 0.0

    @property
    def reward_curve(self) -> list[float]:
        return [p.episode_reward for p in self.curve]


def playground_ppo_config(env_name: str) -> Any:
    """Playground's tuned brax PPO config for a locomotion or manipulation env."""
    from mujoco_playground._src import manipulation

    if env_name in manipulation.ALL_ENVS:
        from mujoco_playground.config import manipulation_params

        return manipulation_params.brax_ppo_config(env_name)
    return locomotion_params.brax_ppo_config(env_name)


def ppo_kwargs(
    preset: str = "round", overrides: Mapping[str, Any] | None = None, body: str | None = None
) -> dict[str, Any]:
    """Playground's tuned config for the body's env, then the preset, then the body's own overrides."""
    b = get_body(body)
    cfg = playground_ppo_config(b.base_env)
    kwargs = {k: v for k, v in cfg.items() if k != "network_factory"}
    kwargs.update(PRESETS[preset])
    kwargs.update(b.ppo_overrides())
    kwargs.update(json.loads(os.environ.get("REWARDSMITH_PPO_OVERRIDES") or "{}"))  # for tuning runs
    kwargs.update(overrides or {})
    if (kwargs["batch_size"] * kwargs["num_minibatches"]) % kwargs["num_envs"]:
        raise ValueError("batch_size * num_minibatches must be a multiple of num_envs")
    kwargs["network_factory"] = functools.partial(
        ppo_networks.make_ppo_networks, **dict(cfg.network_factory)
    )
    return kwargs


def steps_between_resets(kwargs: Mapping[str, Any]) -> int:
    """Control steps each training robot runs before brax resets every one of them.

    brax trains in epochs and, with num_resets_per_eval > 0, hard-resets all envs after
    each. A policy never trains on a moment later in an episode than this, so it should
    cover the 10 s the success check runs (base.ROLLOUT_STEPS); see docs/known-issues.md.
    With num_resets_per_eval = 0 robots only reset when they fall or the episode ends.
    """
    if not kwargs.get("num_resets_per_eval"):
        return int(kwargs["episode_length"])
    per_update = kwargs["batch_size"] * kwargs["unroll_length"] * kwargs["num_minibatches"] * kwargs.get("action_repeat", 1)
    epochs = max(kwargs["num_evals"] - 1, 1) * kwargs["num_resets_per_eval"]
    updates = math.ceil(kwargs["num_timesteps"] / (epochs * per_update))
    return min(int(kwargs["episode_length"]), updates * per_update // kwargs["num_envs"])


def randomizer(body: str | None = None) -> Callable[..., Any]:
    """The body's domain randomizer (bodies.Body.randomizer; the Go1's is bodies.legged.legged_randomizer).
    Called as randomizer()(mjx_model, rngs) -> (batched model, in_axes)."""
    from .bodies import get_body

    return get_body(body).randomizer()


_BRAX_UNPMAP = ppo._unpmap


class _PmapShardedJax:
    """The jax module, except device_put_replicated returns what brax's training pmap would.

    brax's PPO places its first training state with device_put_replicated, but every
    later state comes out of the training pmap, with a different sharding (and with
    weak types stripped), so the training epoch compiled twice. An identity pmap over
    the same axis name gives the first state the same sharding and types.
    """

    def __getattr__(self, name: str) -> Any:
        return getattr(jax, name)

    @staticmethod
    def device_put_replicated(x: Any, devices: Any) -> Any:
        placed = jax.device_put_replicated(x, devices)
        return jax.pmap(ppo._strip_weak_type, axis_name=ppo._PMAP_AXIS_NAME)(placed)


def _unpmap_plain(tree: Any) -> Any:
    """brax's _unpmap, but the arrays come back on one device with no mesh sharding.

    The evaluator is a jit whose cache key includes its inputs' shardings. Params
    taken from the training pmap carry its mesh axis and the first ones did not, so
    the 1000-step eval rollout compiled twice (11-14 s each on the 4090).
    """
    # A host round trip drops the sharding; device_put alone keeps it in the type.
    # The params are about 1.6 MB, copied once per eval.
    return jax.tree_util.tree_map(lambda x: jnp.asarray(np.asarray(x.addressable_shards[0].data.squeeze(0))), tree)


def train(
    env: Go1Env,
    preset: str = "round",
    overrides: Mapping[str, Any] | None = None,
    seed: int = 0,
    on_progress: Callable[[CurvePoint], None] | None = None,
    randomize: bool = False,
    init_params: Any = None,
    checkpoint_dir: Path | None = None,
    restore_value: bool = True,
    init_noise: float | None = None,
    body: str | None = None,
) -> TrainResult:
    """Train a policy on env, built by the body called body (PPO config and randomizer).
    randomize=True gives every env its own randomized robot.

    brax also randomizes its eval envs then, so the curve is measured on randomized robots.

    init_params (a params tuple or a checkpoint path) starts PPO from those weights
    instead of random ones, fitted to this env's observations (checkpoints.fit);
    restore_value=False keeps a fresh value network, and init_noise resets the policy's
    exploration noise to that std (checkpoints.reset_noise). The step count still starts
    at 0: num_timesteps is how many more steps to train. With checkpoint_dir, the
    params are saved there at every eval as params_<steps>.pkl.
    """
    kwargs = ppo_kwargs(preset, overrides, body)
    if init_params is not None:
        if isinstance(init_params, (str, Path)):
            init_params = checkpoints.load(Path(init_params))
        init_params = fit_params(env, init_params, body)
        kwargs["restore_params"] = checkpoints.reset_noise(init_params, init_noise) if init_noise else init_params
        kwargs["restore_value_fn"] = restore_value
    if checkpoint_dir is not None:
        kwargs["policy_params_fn"] = lambda steps, _make_policy, params: checkpoints.save(
            checkpoints.step_path(checkpoint_dir, steps), params
        )
    start = time.perf_counter()
    curve: list[CurvePoint] = []

    def progress(steps: int, metrics: Mapping[str, Any]) -> None:
        point = CurvePoint(
            steps=int(steps),
            wall_s=time.perf_counter() - start,
            episode_reward=float(metrics["eval/episode_reward"]),
            terms=_eval_group(metrics, "eval/episode_reward/"),
            behavior=_behavior(metrics),
        )
        curve.append(point)
        if on_progress:
            on_progress(point)

    # Stop brax compiling the training epoch and the evaluator twice each (see above).
    # ppo.train's only use of jax.device_put_replicated is placing the first state.
    ppo.jax, ppo._unpmap = _PmapShardedJax(), _unpmap_plain
    try:
        make_inference_fn, params, _ = ppo.train(
            environment=env,
            wrap_env_fn=wrapper.wrap_for_brax_training,
            randomization_fn=randomizer(body) if randomize else None,
            progress_fn=progress,
            seed=seed,
            **kwargs,
        )
    finally:
        ppo.jax, ppo._unpmap = jax, _BRAX_UNPMAP
    total = time.perf_counter() - start
    return TrainResult(
        make_inference_fn=make_inference_fn,
        params=params,
        curve=curve,
        compile_s=curve[0].wall_s if curve else 0.0,
        train_s=total,
        num_timesteps=int(kwargs["num_timesteps"]),
        randomized=randomize,
    )


def fit_params(env: Any, params: Any, body: str | None = None) -> Any:
    """params fitted to env's observation sizes (see checkpoints.fit)."""
    factory = playground_ppo_config(get_body(body).base_env).network_factory
    sizes = {k: int(v[-1]) for k, v in env.observation_size.items()}
    return checkpoints.fit(params, sizes, {"policy": factory.policy_obs_key, "value": factory.value_obs_key})


def _eval_group(metrics: Mapping[str, Any], prefix: str) -> dict[str, float]:
    return {k[len(prefix):]: float(v) for k, v in metrics.items() if k.startswith(prefix) and not k.endswith("_std")}


def _behavior(metrics: Mapping[str, Any]) -> dict[str, float]:
    """Per-step means of the behavior metrics; brax reports their per-episode sums."""
    length = float(metrics.get("eval/avg_episode_length", 0.0))
    sums = _eval_group(metrics, "eval/episode_behavior/")
    out = {k: v / length for k, v in sums.items()} if length > 0 else {}
    if sums:
        out["episode_length"] = length
    return out
