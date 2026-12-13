# Benchmark and regression suite

Both need a GPU and, for the benchmark, Claude: neither runs in CI.

## Benchmark

`scripts/benchmark.py` runs the benchmark behaviors through the full loop (Claude
and training, like any request) and reports: success rate after round 1 vs. by the
last round, median rounds to success, generated vs. hand-written forward walking,
and GPU minutes per learned behavior. It also reports how often the critic's score
agreed with the check.

```sh
python scripts/benchmark.py queue                    # on the pod, with the worker running
python scripts/benchmark.py report --wait --gpu-dollars-per-hour 0.69
```

Each behavior gets a fixed success check from `rewardsmith/bench/suite.py`, stored
with the request so the checker can't change it. Success means the check passed,
not the critic's score. `limp` needs one foot's contact on its own, which the rollout
doesn't report yet, so it is skipped and listed as unmeasured. Three other checks
use stand-in measurements (spin drift, `run_fast` fall rate, `pronk` airtime);
the report says how. Results are written next to the manifest in
`<REWARDSMITH_HOME>/benchmark/`.

## Quality regression suite

`scripts/regression.py` trains three fixed rewards (walk backwards, walk forward and
spin in place, all in `examples/rewards/`) with the `round` preset and seed 0,
through the same `PlaygroundSimulator.run_many` path the worker uses. For each it
records the final `episode_reward`, a behavior check from the rollout metrics
(e.g. `forward_velocity < -0.3` and `fell < 0.5`), `compile_s`, `train_s` and wall
time. A compare fails a case if its behavior check fails or its `episode_reward`
is more than 5% below `regression/baseline.json`. Timings are printed with their
change from the baseline but never fail the run.

Warp training isn't bit-deterministic: the same code and seed can end 10% lower, or
collapse outright, in a single run. So each case trains 3 times side by side
(`--repeats`) and is judged on the median `episode_reward` and on the behavior check
passing in at least 2 of the 3 runs. The output lists every run's reward. The
walking cases repeat within 0.2 reward and gate the run. `spin_in_place` is advisory:
on unchanged code its training reward ranges from about 15 to 29, and a whole set of
3 runs has fallen 2 out of 3 times. A spin regression therefore prints `WARN` and the
run still passes (`REGRESSION PASS (1 advisory warning)`). Review it, but don't block
a PR on it alone.

To check that a branch doesn't hurt quality, copy it to your own folder on the GPU
pod and run the compare under the shared GPU lock (about 13 minutes). The copy has
no `.git`, so pass your commit for the report:

```sh
rsync -a --exclude .venv --exclude .git --exclude node_modules --exclude .rewardsmith --exclude __pycache__ ./ pod:/workspace/<you>/
cd /workspace/<you>
flock /workspace/gpu.lock env MUJOCO_GL=egl REWARDSMITH_GIT_SHA=<your short sha> \
    /workspace/rewardsmith/.venv/bin/python scripts/regression.py --compare
```

The baseline (RTX 4090, Warp) was recorded with the rollout sampling the policy's
actions, as Brax's own evaluation does. A deterministic rollout makes the spin policy
fall, so `spin_in_place` fails its check on any branch without that render change.

The script exits 1 and prints `REGRESSION FAIL` with the reasons if any case
regressed. `--only walk_forward` runs a subset. Videos, logs and `last_run.json` go
to `.rewardsmith/regression/`. The script puts its own checkout first on the import
path, for itself and the training subprocesses, so it tests your branch's code even
though the shared venv has `/workspace/rewardsmith` installed.

Re-record the baseline (`--record`, then commit `regression/baseline.json`) only
when a change is meant to move the numbers, such as a new preset or new
observations, and say so in the PR. `--record` refuses to write a baseline whose
behavior checks fail.
