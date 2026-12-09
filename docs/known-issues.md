# Known issues

What is known to be wrong or unproven, why, and what it would take to settle. Rewardsmith
has not trained on a GPU since the hackathon pod shut down (October 25, 2026), so anything
marked "needs a GPU run" below is untested since then.

## 1. Training resets every robot before the success check's window ends

**What happens.** The success check rolls a policy out for 10 seconds (500 control steps
of 0.02 s, `sim/base.py`). During training, though, every robot is reset far sooner:

| Budget | Training steps | A robot trains for at most |
|---|---|---|
| Instant | 3M | 2.0 s |
| Continue (follow-ups) | 4M | 2.8 s |
| Effort | 5M | 3.2 s |
| `round` preset | 10M | 6.4 s |
| Complex scenes | 20M | 12.4 s |

**Why.** Brax's PPO trains in epochs and, when `num_resets_per_eval` is above zero,
resets every environment after each one. The `round` preset sets it to 1
(`sim/train.py`), so an epoch is the whole stretch between two evaluations: the step
budget divided by 4 evals and by 8192 robots. A smaller budget means a shorter epoch.
`train.steps_between_resets()` computes the number and `tests/test_train.py` pins the
table above.

**Why it matters.** A policy only ever practises the first few seconds of an episode.
Steady gaits do not care: second 9 of trotting looks like second 2. Tasks with a
beginning, middle and end do. "Walk to the ball, push it into the zone, then stop" may
not reach the zone within 3.2 s, so the reward for finishing is never seen, and the
check then judges 10 s the policy never trained on. The hackathon's ball-in-goal
follow-ups (recorded in the demo), where the ball arrives and is then pushed through,
fit this, though nothing has shown it is the cause.

**History.** Playground's default is 10 resets per eval, which reset robots every 40
steps (0.8 s). The `round` preset cut it to 1. That fixed the wasted steps but left the interval
tied to the budget.

**Fix to try (needs a GPU run).** Turn forced resets off, so robots reset only when they
fall or after the 20 s episode:

```sh
# on the pod, about 13 minutes each on an RTX 4090 (roughly $0.15 each at $0.69/hour)
python scripts/regression.py --compare
REWARDSMITH_PPO_OVERRIDES='{"num_resets_per_eval": 0}' python scripts/regression.py --compare
```

If the walking cases hold their reward, make it the preset's value and re-record the
baseline. One thing to watch: object placements are only re-drawn on a forced reset
(a fall resets to the episode's first state), so scenes may also need
`wrap_for_brax_training(..., full_reset=True)` to keep seeing fresh layouts.

## 2. "Stand still" could not pass under sampled actions (fixed, needs a GPU run to confirm)

**What happened.** `stand_still` and `stand_on:BOX` required every control step for a
full second to read speed <= 0.1 m/s and turning <= 0.2 rad/s. Rollouts sample the
policy's actions from its distribution, as Brax's own evaluation does (a deterministic
rollout made the spin policy fall). That noise alone makes a robot standing in place
read up to 0.18 m/s and 0.86 rad/s on single steps, so the longest "still" stretch was
about 18 steps of the 50 needed. Prompts ending in "...and stop" failed by construction.

**Fix.** Stillness is now net motion over the trailing 0.5 s: the base moved no more than
0.1 m/s and turned no more than 0.2 rad/s on balance (`sim/outcomes.py`). Jitter cancels
out; a steady 0.15 m/s drift or a slow turn still fails. `tests/test_go1_env.py` runs
the Go1 in MuJoCo with action noise and checks both that single steps break the old
limits and that the new check passes.

**Still unproven.** That a trained policy asked to "walk to the box and stop" now passes.
One Effort run of that prompt on a GPU would show it.

## 3. Reaching is always read as pushing when the scene has a goal zone

`agents/checker.py` (`validate_for_scene`) turns every "reach" intent into "push" when
the scene has a goal zone, so "make the robot move a ball to its destination" gets a
push check. The same rule misreads "walk up to the ball" in a ball-and-goal scene: a
`reach:ball` check is rejected, and the worker falls back to the scene's default push
check. The fake checker takes the same detour. The fix is to convert only when the
request's object is the movable target; it needs test cases in
`tests/test_scene_checker.py` and one real Claude call to confirm the specs it writes.

## 4. Hind-leg stands are judged without a height requirement

The checker's prompt suggests `base_height >= 0.3` for "stand on your hind legs", but
nothing enforces it, and `base_height` is averaged over the whole rollout, not measured
while the front feet are up. A robot sitting on its rump (0.21 m) with its front feet
raised can satisfy the pose clauses. No policy held a real hind-leg stand at the
hackathon; the demo's recorded "stand on your hind legs" run is that failure. A proper
fix adds a height-while-front-feet-are-off metric to `sim/pose.py` and requires it.

## 5. Smaller things

- The benchmark's `limp` and `pronk` behaviors have no foot-contact metrics and are
  skipped; `hind_stand` uses a stand-in pitch check.
- `spin_in_place` is unstable across identical training runs (see the regression suite
  notes in the README), so it only warns.
- Fake mode synthesizes metrics from a hash of the reward's source. It exercises the
  loop and the board, and says nothing about what a robot would learn.
