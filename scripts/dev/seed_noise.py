"""How much of a candidate's result is luck? Train one reward on several seeds and compare.

The worker trains every candidate once, on seed 0, and ranks them on that single run. This
trains the same reward on N seeds and prints each run's rollout metrics, their spread, and how
that spread compares with a threshold you care about, so you can tell whether "0.6 m/s beat
0.5 m/s" means the reward was better or the seed was.

    .venv/bin/python scripts/dev/seed_noise.py examples/rewards/walk_backwards.py --preset smoke --seeds 2
    .venv/bin/python scripts/dev/seed_noise.py examples/rewards/push_to_zone.py \
        --scene examples/scenes/ball_to_zone.json --preset round --timesteps 5000000 --seeds 4

On an RTX 4090 a 5M-step run is about 2 minutes, so 4 seeds is about 8 minutes (about $0.10).
"""

import argparse
import json
import statistics
import tempfile
from pathlib import Path

from rewardsmith.sim import evaluation, go1, scene, train

SKIP = ("compile_s", "train_s", "eval_s", "rollout_steps")


def spread(runs: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """Per metric: mean, standard deviation, lowest and highest across the runs."""
    out = {}
    for key in sorted(set.intersection(*(set(r) for r in runs))):
        values = [float(r[key]) for r in runs]
        if key in SKIP or key.startswith("term_"):
            continue
        out[key] = {"mean": statistics.fmean(values), "sd": statistics.pstdev(values),
                    "min": min(values), "max": max(values)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("reward", type=Path)
    ap.add_argument("--preset", default="smoke", choices=sorted(train.PRESETS))
    ap.add_argument("--timesteps", type=int, help="override num_timesteps")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--scene", type=Path, help="scene spec JSON (default: plain flat floor)")
    ap.add_argument("--impl", help="jax or warp (default: warp on a CUDA GPU, jax elsewhere)")
    ap.add_argument("--out", type=Path, help="write the full result as JSON here")
    args = ap.parse_args()

    spec = scene.parse(args.scene.read_text()) if args.scene else None
    env = go1.make_env(args.reward.read_text(), impl=args.impl, scene=spec)
    overrides = {"num_timesteps": args.timesteps} if args.timesteps else None
    runs: list[dict[str, float]] = []
    for seed in range(args.seeds):
        result = train.train(env, args.preset, overrides, seed=seed)
        with tempfile.TemporaryDirectory() as tmp:
            _, _, metrics, _ = evaluation.evaluate(env, result, Path(tmp), robust=False)
        metrics["episode_reward"] = result.reward_curve[-1] if result.curve else float("nan")
        runs.append(metrics)
        print(f"seed {seed}: " + "  ".join(
            f"{k}={v:.3g}" for k, v in sorted(metrics.items()) if k not in SKIP and not k.startswith("term_")))

    table = spread(runs)
    print("\nAcross seeds (same reward, same budget):")
    for key, s in table.items():
        print(f"  {key:22s} mean {s['mean']:8.3g}  sd {s['sd']:8.3g}  range {s['min']:.3g} to {s['max']:.3g}")
    print("\nA difference between two candidates smaller than about two sd is within seed noise.")
    if args.out:
        args.out.write_text(json.dumps({"runs": runs, "spread": table}, indent=2))


if __name__ == "__main__":
    main()
