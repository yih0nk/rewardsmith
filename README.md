<p align="center">
  <img src="assets/RewardSmith.png" alt="RewardSmith logo: a pixel-art robot dog between square brackets" width="220">
</p>

<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/title-dark.svg">
    <img src="assets/title-light.svg" alt="RewardSmith" height="56">
  </picture>
</h1>

<p align="center">
  <strong>Describe a behavior in plain English. Get a trained robot.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-128A08?style=flat-square&labelColor=0D0F0D" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/JAX-Brax%20PPO-128A08?style=flat-square&labelColor=0D0F0D" alt="JAX and Brax PPO">
  <img src="https://img.shields.io/badge/MuJoCo-Playground%20%2B%20Warp-128A08?style=flat-square&labelColor=0D0F0D" alt="MuJoCo Playground and Warp">
  <img src="https://img.shields.io/badge/Claude-Opus%20%7C%20Sonnet%20%7C%20Haiku-128A08?style=flat-square&labelColor=0D0F0D" alt="Claude">
  <img src="https://img.shields.io/badge/license-MIT-128A08?style=flat-square&labelColor=0D0F0D" alt="MIT license">
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#on-the-board">On the board</a> ·
  <a href="#deploying-on-runpod">Deploying</a>
</p>

<p align="center">
  <img src="assets/demo/hop.gif" alt="A simulated Go1 robot dog hopping with all four feet off the ground" width="270">
  <img src="assets/demo/ball-to-target.gif" alt="The robot dog pushing an orange ball into a green target zone" width="270">
  <img src="assets/demo/trot.gif" alt="The robot dog trotting fast" width="270">
</p>

<p align="center">
  <em>Real rollouts from one sentence each: "hop with all four feet leaving the ground at the same time",<br>
  "make robot move ball to a target destination", "trot forward as fast as you can without falling".</em>
</p>

---

## Overview

Rewardsmith turns a sentence like *"make the robot dog walk backwards"* into a
trained policy for a simulated robot. It writes the reward function, trains the
robot on a GPU, watches the rollout video, and rewrites its own reward until the
robot does what was asked.

- **Reward functions written for you.** Claude drafts candidate rewards as Python,
  each one returning named terms you can inspect.
- **Two robots.** A Unitree Go1 quadruped and a Unitree G1 humanoid. Pick one, or
  leave it on Auto and a router chooses the body the task needs.
- **Success is measured, not guessed.** Before training, a checker writes a fixed
  pass/fail check over rollout metrics. A candidate succeeds only if that check
  passes *and* the critic's score clears the bar. See [success checks](docs/success-checks.md).
- **Scene-aware.** Requests can include objects and terrain ("push the box into
  the zone"). The scene is written first, and every reward and check is written against it.
- **Conversational.** Follow-ups such as *"lift your feet higher"* or *"keep going"*
  revise the best reward and continue training from its policy.

Built from scratch at **Cal Hacks 13.0** (October 23–25, 2026).

## How it works

| Stage | Model | What it does |
|---|---|---|
| **Body router** | Claude | When the robot is left on Auto, picks the body whose capabilities the task needs. |
| **Scene writer** | Claude | Turns the request into a scene spec (objects, terrain), unless one was supplied. |
| **Checker** | Claude | Writes a success check over rollout metrics that can't change once training starts. |
| **Writer** | Claude | Drafts *K* candidate reward functions for the first round. |
| **Editor** | Claude | On follow-ups and later rounds, revises the best rewards and shows the diff. |
| **Gate** | — | Compiles each reward and runs a short rollout; errors go back to Claude. |
| **Training** | — | PPO (Brax) in MuJoCo Playground, starting from a pretrained walker for the chosen robot. |
| **Live coach** | Claude Haiku | Watches training curves and comments on the board while candidates train. |
| **Check + critic** | Claude | Runs the success check; the critic watches rollout frames and scores 0–10. |

Each message runs in one of two modes ([`modes.py`](rewardsmith/modes.py)). A new task
defaults to **Effort**, a follow-up to **Instant**. You can also set the training steps per
candidate (1–100M) on any message.

| Mode | Rewards per round | Model | Training steps | Live coach | Target time (RTX 4090) |
|---|---|---|---|---|---|
| **Instant** | 1 | Claude Sonnet 5.5 | 3M | Off | Under 2 minutes |
| **Effort** | 4, trained side by side | Claude Opus 5.5 | 5M | On | Under 5 minutes |

[docs/architecture.md](docs/architecture.md) covers the processes, the loop and the files each run leaves.

## On the board

Every candidate's video, check results, critique, reward code and diff appear as they arrive. Also:

- **Reward x-ray.** Under the video, one strip per reward term, step by step, with a cursor that
  follows playback. You can see *what the reward paid for* at the moment the robot does something
  odd, which is where reward hacking shows.
- **3D replay.** Switch the video to 3D and orbit the same rollout, slowed down if you like. The
  x-ray follows it.
- **Edit and train.** Open any scored candidate's reward, change it, and train your version as a
  follow-up. The critic scores it alongside Claude's.
- **Scene map.** As soon as the scene is written, a map from above shows where each object can
  start, before anything trains.

## Quick start

No GPU and no API key needed. With Python 3.10+ and Node 18+:

```sh
git clone https://github.com/yih0nk/rewardsmith.git && cd rewardsmith
bash scripts/demo.sh
```

This installs into `.venv`, builds the board and opens it at `http://localhost:8000`.
The demo has two kinds of runs, and the board labels which is which:

- **Recorded runs.** Three conversations trained on an RTX 4090 during the hackathon,
  with their real reward code, diffs, metrics, critiques and rollout videos: a hop and
  a ball push that passed, and a hind-leg stand that never did. They live in
  [`assets/samples/`](assets/samples/).
- **New tasks.** Anything you type runs the whole loop with a fake simulator and a
  fake LLM: canned rewards, synthetic metrics, no video, about 25 seconds. It shows how
  the loop and the live board behave, not what a robot would learn.

### Developing

To work on the code, run the three processes yourself (fake mode is the default):

```sh
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
cp .env.example .env                     # FAKE_SIM=1 and FAKE_LLM=1 by default

.venv/bin/rewardsmith-server             # API on :8000
.venv/bin/rewardsmith-worker             # in a second terminal
cd web && npm install && npm run dev     # board on :5173
```

To use real Claude calls with the fake simulator, set `REWARDSMITH_FAKE_LLM=0` and
`ANTHROPIC_API_KEY`. Every setting is in [docs/configuration.md](docs/configuration.md).

```sh
.venv/bin/python -m pytest -q            # about 20 s; simulator tests skip without MuJoCo
(cd web && npm test)
uvx ruff check .
```

With the `sim` extra installed, the MuJoCo and PPO tests run too, on the CPU if there is
no GPU: about 5 minutes on a laptop. CI runs all three on every push.

## Deploying on Runpod

The fresh-pod runbook, step by step with timings, is in [docs/deploy.md](docs/deploy.md).
In short, on an RTX 4090 pod with HTTP port `8000` exposed:

```sh
bash scripts/runpod_setup.sh      # prints `jax backend: gpu`
bash scripts/pod/build_web.sh     # installs Node and builds web/dist
# add ANTHROPIC_API_KEY=... to .env
bash scripts/pod/start_live.sh    # server and worker, real simulator and Claude
```

Then open `https://<pod-id>-8000.proxy.runpod.net`. To measure quality, see the
[benchmark and regression suite](docs/benchmark.md).

## Reward contract

Every generated reward is a Python module defining:

```python
def reward(state, action, prev_action) -> dict[str, jax.Array]:
    ...
```

It returns named terms. The trainer sums them, and the board shows each one
separately, which makes reward hacking easy to spot.

## Project structure

| Path | Contents |
|---|---|
| [`rewardsmith/orchestrator.py`](rewardsmith/orchestrator.py), [`loop/`](rewardsmith/loop/) | The worker: scene, check, write, gate, train, critique |
| [`rewardsmith/agents/`](rewardsmith/agents/) | Every Claude call, and offline fakes for each |
| [`rewardsmith/sim/`](rewardsmith/sim/) | Environments, reward injection, training, rendering, metrics |
| [`rewardsmith/server.py`](rewardsmith/server.py), [`db.py`](rewardsmith/db.py) | REST API and SQLite storage |
| [`web/`](web/) | The board (React + Vite) |
| [`assets/`](assets/) | Pretrained walkers and the demo's recorded runs |
| [`scripts/`](scripts/) | Setup, benchmark and standalone tools ([index](scripts/README.md)) |
| [`docs/`](docs/) | [Architecture](docs/architecture.md), [configuration](docs/configuration.md), [success checks](docs/success-checks.md), [robot bodies](docs/bodies.md), [warm starts](docs/warm-start.md), [deployment](docs/deploy.md), [known issues](docs/known-issues.md) |

## Status

A hackathon project, not maintained as a product. On a single RTX 4090 at the
hackathon, three requests passed both their success check and the critic: a hop, a
fast trot and pushing a ball to a target. Walking sideways and on rough terrain scored
7 to 8 from the critic but missed their checks. A hind-leg stand and stopping a ball
inside its goal were never learned. It has not run on a GPU since.
[docs/known-issues.md](docs/known-issues.md) lists what is wrong or unproven and why.

## Team

Built at Cal Hacks 13.0 by Yihan Hong, Corey Dai, Jiacheng Liang and Joshua Zhang.

## License

Released under the [MIT License](LICENSE).
