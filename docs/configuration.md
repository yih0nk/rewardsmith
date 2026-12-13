# Configuration

The server and worker read `.env` from the folder they start in; exported variables win.
[`.env.example`](../.env.example) has the few most people change. A flag is on when it is `1`.
`tests/test_configuration.py` fails if the code reads a variable this page doesn't list.

## The basics

| Variable | Default | What it does |
|---|---|---|
| `ANTHROPIC_API_KEY` | — | Claude API key. Needed when `REWARDSMITH_FAKE_LLM=0`. |
| `REWARDSMITH_FAKE_SIM` | `1` | `1` fakes training and metrics, so the loop and board run on a laptop. `0` trains with MuJoCo Playground. |
| `REWARDSMITH_FAKE_LLM` | `1` | `1` uses canned rewards, checks and critiques. `0` calls Claude. |
| `REWARDSMITH_FAKE_PACE` | `0` | Seconds a fake candidate takes to "train", so the live board has something to show. The demo uses `20`. |
| `REWARDSMITH_HOME` | `.rewardsmith` | Folder for the SQLite database and every run's files. |
| `REWARDSMITH_DB` | `<home>/rewardsmith.db` | The database, if it should live elsewhere. |
| `REWARDSMITH_ARTIFACTS` | `<home>/artifacts` | Each candidate's video, checkpoints, x-ray and replay. |

## The search

[`rewardsmith/modes.py`](../rewardsmith/modes.py) sets most of these per message (Instant or Effort);
these are the worker's defaults underneath.

| Variable | Default | What it does |
|---|---|---|
| `REWARDSMITH_MODEL` | `claude-opus-5-5` | The writer, editor and critic's model when a message doesn't pick one. |
| `REWARDSMITH_K` | `4` | Candidate rewards per round. |
| `REWARDSMITH_ROUNDS` | `5` | Most rounds a request runs. |
| `REWARDSMITH_MIN_ROUNDS` | `2` | A run stops early on success only after this many rounds. |
| `REWARDSMITH_SUCCESS_SCORE` | `8` | Critic score (0–10) at which a run stops early. `11` runs every round. |
| `REWARDSMITH_CARRY` | `2` | How many of the best candidates the editor revises each round. |
| `REWARDSMITH_CONTINUE` | `1` | `1` trains a revision on from its parent's policy instead of from the walker. |
| `REWARDSMITH_COACH` | `claude-haiku-5-5` | The live coach's model, or `off`. |
| `REWARDSMITH_COACH_STOPS` | `0` | `1` lets the coach stop a candidate that is clearly failing, to save GPU time. |

## Training

| Variable | Default | What it does |
|---|---|---|
| `REWARDSMITH_BODY` | `go1` | The robot when a request doesn't pick one and Auto isn't used (`go1` or `g1`). |
| `REWARDSMITH_ENV` | `Go1JoystickFlatTerrain` | The Playground environment the Go1 builds on. The worker refuses any other, so leave it. |
| `REWARDSMITH_PRESET` | `round` | PPO preset from `sim/train.py`: `smoke` for a laptop CPU, `round` for the GPU. |
| `REWARDSMITH_STEPS` | the preset's | Training steps per candidate; a message's own steps win. |
| `REWARDSMITH_PARALLEL` | `4` | Candidates trained side by side on one GPU. |
| `REWARDSMITH_IMPL` | `warp` on a GPU, else `jax` | MuJoCo backend. |
| `REWARDSMITH_MODE` | `steer`, picked per task | How the reward drives the pretrained walker: `steer` commands it, `tune` fine-tunes its weights, `off` trains from random weights. See [warm starts](warm-start.md). |
| `REWARDSMITH_STOCK` | `gait`, picked per task | Which of Playground's own reward terms stay on: `gait`, `pose` (drops the ones that hold the body level) or `off`. |
| `REWARDSMITH_STOCK_WEIGHT` | `1.0` | Multiplies every stock term's scale. |
| `REWARDSMITH_WARM_START` | `1` | `0` starts every candidate from random weights. |
| `REWARDSMITH_WALKER` | `assets/walkers/go1_walker/params.pkl` | The Go1's pretrained walker. |
| `REWARDSMITH_G1_WALKER` | `assets/walkers/g1_walker/params.pkl` | The G1's pretrained walker. |
| `REWARDSMITH_TUNE_NOISE` | `0.5` | Exploration noise a `tune` run resets to. `0` keeps the checkpoint's. |
| `REWARDSMITH_CONTINUE_NOISE` | `0.6` | Exploration noise a continued `steer` run resets to. `0` keeps the checkpoint's. |
| `REWARDSMITH_RESTORE_VALUE` | `1` | `1` keeps the value network when training on from a checkpoint. |
| `REWARDSMITH_RANDOMIZE` | `1` | Trains on randomized robots, with the body's domain randomizer (Playground's for the Go1). |
| `REWARDSMITH_PUSH` | `0` | `1` pushes the robot at random during training. |
| `REWARDSMITH_ROBUSTNESS` | `1` | `1` also rolls the policy out on randomized robots and other start states, and reports how many pass. |
| `REWARDSMITH_REWARD_FLOOR` | `1` | `1` clips each step's reward at 0 from below, as Playground does. `0` keeps it signed, so penalties always cost (untested on a GPU; see [known issues](known-issues.md)). |
| `REWARDSMITH_PPO_OVERRIDES` | — | JSON merged into the PPO settings, for tuning runs, e.g. `{"learning_rate": 1e-4}`. |
| `REWARDSMITH_XLA_AUTOTUNE` | `0` | `1` keeps XLA's GPU autotuner, which costs about a minute of compile a round. |
| `REWARDSMITH_SCENE_CACHE` | system temp folder | Where compiled scene XML files are cached. |
| `MUJOCO_GL` | — | MuJoCo's renderer: `egl` on a headless Linux GPU, `cgl` on a Mac. |
