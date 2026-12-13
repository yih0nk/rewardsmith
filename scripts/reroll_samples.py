"""Re-run the sample runs' saved policies on the CPU, so the demo has their x-ray and 3D replay.

    MUJOCO_GL=cgl python scripts/reroll_samples.py ~/rewardsmith-pod-backup/rs_live

For each candidate in assets/samples whose trained policy the home still has
(params_<steps>.pkl), rebuild its env as the worker did (same reward, scene, mode and
stock terms), roll the policy out once, and write that one rollout's xray.json, replay.json
and a new rollout.mp4, so the strips, the replay and the video line up. The CPU's physics differ slightly
from the GPU's, so the robot's path is close to the recorded one but not identical; the
critic's score and notes are still those of the GPU run. When the CPU run ends a second or
more before the recorded video (an unstable pose that falls sooner), the sample keeps its
GPU video and gets no x-ray or replay.
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks

from rewardsmith.sim import checkpoints, evaluation, replay, scene as scene_mod, xray
from rewardsmith.sim.bodies import get_body
from rewardsmith.sim.playground import PlaygroundSimulator
from rewardsmith.sim.train import TrainResult, playground_ppo_config

SAMPLES = Path(__file__).resolve().parent.parent / "assets" / "samples"
FFMPEG = ["-vf", "scale=480:270,fps=25", "-c:v", "libx264", "-crf", "31", "-preset", "veryslow",
          "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an"]  # as make_samples.py


def policy(env, params, body: str) -> TrainResult:
    """The trained policy from its checkpoint, with the network the worker trained it with."""
    factory = playground_ppo_config(get_body(body).base_env).network_factory
    sizes = {k: (n,) for k, n in checkpoints.obs_sizes(params).items()}
    nets = ppo_networks.make_ppo_networks(
        sizes, env.action_size, preprocess_observations_fn=running_statistics.normalize, **dict(factory),
    )
    return TrainResult(make_inference_fn=ppo_networks.make_inference_fn(nets), params=params)


def duration(video: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(video)],
                         capture_output=True, text=True, check=True)
    return float(out.stdout)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("home", type=Path, help="the REWARDSMITH_HOME the samples were exported from")
    args = parser.parse_args()

    pack = json.loads((SAMPLES / "runs.json").read_text())
    requests = {r["id"]: r for r in pack["requests"]}
    rounds = {r["id"]: r for r in pack["rounds"]}
    sim = PlaygroundSimulator(preset="smoke", impl="jax")
    for cand in pack["candidates"]:
        rnd = rounds[cand["round_id"]]
        req = requests[rnd["request_id"]]
        name = f"{req['id']}/r{rnd['n']}c{cand['idx']}"
        found = checkpoints.latest(args.home / "artifacts" / name)
        if found is None or not cand["video_path"]:
            continue
        body = req.get("body") or "go1"
        scene = scene_mod.parse(json.loads(req["scene"])) if req.get("scene") else scene_mod.EMPTY
        sim.set_body(body)
        plan = sim.plan_request(req.get("task") or req["text"], scene)  # the mode and stock terms it trained with
        env = get_body(body).make_env(cand["reward_src"], impl="jax", scene=scene, **sim.env_options)
        params = jax.tree_util.tree_map(jnp.asarray, checkpoints.load(found))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            evaluation.evaluate(env, policy(env, params, body), out, robust=False, body=body)
            dst = SAMPLES / "artifacts" / name
            seconds = len(xray.read(out)["paid"]) * env.dt
            if seconds < duration(dst / "rollout.mp4") - 1:
                print(f"{name}: the CPU run ends at {seconds:.1f} s, before the recorded video; kept as is")
                continue
            for name_ in (xray.XRAY_FILE, replay.REPLAY_FILE):
                (dst / name_).write_text((out / name_).read_text())
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(out / "rollout.mp4"), *FFMPEG,
                            str(dst / "rollout.mp4")], check=True)
        print(f"{name}: {found.name}, {plan}")


if __name__ == "__main__":
    main()
