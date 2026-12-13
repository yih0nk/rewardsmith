# Architecture

Three processes share one SQLite database and one folder of files:

```
browser ── HTTP ──> server (FastAPI)  ──┐
                    serves web/dist      ├── rewardsmith.db   (requests, rounds, candidates, events)
                                         │
                    worker (orchestrator)┘── artifacts/<request>/r<round>c<candidate>/
                      └─ one training process per candidate, sharing the GPU
```

- **Server** ([`server.py`](../rewardsmith/server.py)): the REST API the board polls, and the built board.
  It never trains or calls Claude; it writes requests and reads results.
- **Worker** ([`orchestrator.py`](../rewardsmith/orchestrator.py)): claims the oldest queued request
  and runs it to the end. One request at a time.
- **Training processes** ([`sim/parallel.py`](../rewardsmith/sim/parallel.py),
  [`sim/run_one.py`](../rewardsmith/sim/run_one.py)): one per candidate, so a round's rewards train
  side by side and a crash in one doesn't take the worker down.

## One request

```
body router ─> scene writer ─> checker ─┐
                                        ├─> round 1: writer drafts K rewards
                                        │     gate each (compile + short rollout; errors go back to Claude)
                                        │     train the survivors together, live coach watching
                                        │     render + measure + critic, each as soon as its run ends
                                        └─> round 2..N: editor revises the best, trains on from their policies
```

The success check is written before anything trains and never changes, so a run can't move its
own target. A run stops early when a candidate passes the check and the critic's score clears
`REWARDSMITH_SUCCESS_SCORE` (after `REWARDSMITH_MIN_ROUNDS`). Pause takes effect between rounds,
so a resumed run never picks up half a round; cancel also stops a round before its training starts.

A follow-up is another request in the same conversation. Its first round revises one earlier
candidate (the one the user picked, else the best) with the user's note, on the same scene and
check, training on from that candidate's policy. If the user edited the reward themselves, that
round trains their version alone.

## Where the code is

| Module | What it does |
|---|---|
| [`orchestrator.py`](../rewardsmith/orchestrator.py) | The round loop (`run_request`) and the worker's main loop. |
| [`loop/assembly.py`](../rewardsmith/loop/assembly.py) | Builds a request's agents and simulator, and picks its body. |
| [`loop/checks.py`](../rewardsmith/loop/checks.py) | The scene and success check, settled before anything trains. |
| [`loop/drafts.py`](../rewardsmith/loop/drafts.py) | Drafts: written, revised, gated, and which policy each trains on from. |
| [`loop/judge.py`](../rewardsmith/loop/judge.py) | Scores each candidate the moment its run ends. |
| [`loop/live.py`](../rewardsmith/loop/live.py) | The live coach, wired to the board and to early drafts. |
| [`loop/turns.py`](../rewardsmith/loop/turns.py) | Follow-ups: which candidate a turn refines and what the editor is told. |
| [`loop/state.py`](../rewardsmith/loop/state.py) | What carries between rounds, and the exceptions that stop a run. |
| [`agents/`](../rewardsmith/agents/) | Every Claude call (router, scener, checker, writer, editor, coach, critic) and the fakes that stand in for them. |
| [`sim/playground.py`](../rewardsmith/sim/playground.py) | The real simulator: builds the env, trains, evaluates. [`sim/fake.py`](../rewardsmith/sim/fake.py) is the laptop stand-in. |
| [`sim/go1.py`](../rewardsmith/sim/go1.py), [`sim/g1.py`](../rewardsmith/sim/g1.py) | The robots' environments, with the generated reward plugged in. |
| [`sim/evaluation.py`](../rewardsmith/sim/evaluation.py) | Every rollout after training in one batch: video, metrics, robustness, x-ray, replay. |
| [`ranking.py`](../rewardsmith/ranking.py) | Orders scored candidates: the check first, then the critic's band, then margins. |
| [`modes.py`](../rewardsmith/modes.py) | Instant and Effort. |
| [`db.py`](../rewardsmith/db.py) | The schema and every query. New columns go in `ADDED_COLUMNS`, so old databases migrate. |

## What a candidate leaves on disk

Each candidate's folder, `artifacts/<request>/r<round>c<idx>/`, holds:

| File | Written by | Read by |
|---|---|---|
| `reward.py`, `scene.json` | the worker, before training | the training process |
| `result.json`, `train.log` | the training process | the worker; `train.log` is for debugging |
| `params_<steps>.pkl` | training | follow-ups (train on from it), export |
| `progress.json` | the training process | the board's live progress and learning curve |
| `rollout.mp4`, `frames/` | `sim/render.py` | the board; the critic sees the frames |
| `xray.json` | `sim/xray.py` | the board's reward x-ray: every term at every step of the video |
| `replay.json` | `sim/replay.py` | the board's 3D replay: every body's pose at every frame |
| `scene_evaluation.json` | `sim/scene_eval.py` | the success check, per episode |

The robots' simplified meshes for the 3D replay are in `web/public/meshes/`, made by
[`scripts/export_meshes.py`](../scripts/export_meshes.py).
