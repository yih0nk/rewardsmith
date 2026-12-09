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

## 4. Hind-leg stands were judged without a height while reared up (fixed, untested on a GPU)

`base_height` is averaged over the whole rollout, so a robot sitting on its rump (0.21 m)
with its front feet raised could satisfy the pose clauses. `sim/pose.py` now reports
`front_off_height`, the base height only while both front feet are up, and the checker's
prompt, the critic's notes, the fake checker and the benchmark's `hind_stand` case use it
(0.3 m or more). The checker is asked for the clause but not forced to write it. No policy
held a real hind-leg stand at the hackathon; the demo's recorded run is that failure, and
the reward floor in section 5 is the likelier cause.

## 5. The reward floor lets "progress" terms be farmed (switch added, needs a GPU run)

Each step's reward is the sum of the terms times 0.02, clipped below at 0 (Playground's
rule, inherited by the Go1 and G1 envs). A term that pays for change, such as a rise in
pitch or the ball closing on the goal, is meant to charge the same amount when the change
is undone. With the floor it only charges while the step's total stays above 0. On a
step where the total is already at or below 0, undoing progress is free, so a policy can
earn by cycling. The recorded "stand on your hind legs" run did exactly that: the critic
wrote that the robot "rears up, drops back down, then rears again" because the
`progress_pitch` term paid for every rise. The ball that rolls out of the goal after a
successful push is the same hole.

What changed without a GPU:

- The writer's notes now say this in plain words and tell it to pay for the state (how
  high, how close) rather than the rate for anything that must be held
  (`go1_spec.reward_use_lines`).
- `REWARDSMITH_REWARD_FLOOR=0` keeps the reward signed (`tests/test_reward_floor.py`
  shows the same steps being charged). The notes change with it, and warn that a reward
  that is negative on most steps teaches the robot to fall quickly, which is the reason
  the floor exists.

To confirm on a GPU, run the two recorded failures both ways (about 5 minutes and $0.06
each on a 4090):

```sh
python scripts/task_bench.py --label floor "stand on your hind legs"
REWARDSMITH_REWARD_FLOOR=0 python scripts/task_bench.py --label signed "stand on your hind legs"
```

Pass if the signed run holds the pose (`front_off_held_s` of 2 s or more) or at least
stops cycling, and if the walking tasks in `scripts/regression.py` do not get worse with
the floor off. If they do get worse, keep the floor and rely on the new notes.

## 6. One training seed per candidate

Every candidate trains once, on seed 0, and the search ranks candidates on that one run.
Nobody has measured how much two runs of the same reward differ, so a 0.6 m/s run
beating a 0.5 m/s run may be luck. `scripts/seed_noise.py` trains one reward on N seeds
and prints the spread of every rollout metric; it runs on a laptop with `--preset smoke`.
On a 4090, four 5M-step seeds take about 8 minutes (about $0.10):

```sh
python scripts/seed_noise.py examples/rewards/push_to_zone.py \
    --scene examples/scenes/ball_to_zone.json --preset round --timesteps 5000000 --seeds 4
```

If the spread is as large as the gaps between candidates in a round, Effort mode should
train two rewards on two seeds each instead of four rewards on one.

## 7. What the search still cannot do

- The critic's prompt still asks for whole-point scores. Ranking no longer depends on
  them inside a band (`rewardsmith/ranking.py`), but the bar for "succeeded" is still a
  critic score of 8, so a run that passes its check with a 7 is not counted. Lowering the
  bar to 7 is a one-line change (`REWARDSMITH_SUCCESS_SCORE`) that needs real runs to judge.
- The request is still read by keyword rules in `agents/checker.py` and `sim/budget.py`.
  The misfires found so far are fixed and pinned in `tests/test_task_words.py`, but the
  durable fix is one structured Claude call that reads the task once for the plan, the
  check and the reference reward. That needs real API calls to validate.
- The editor now sees each term's curve over training and the runner-up reward, and the
  coach's advice. Whether that makes a second round worth its time is untested: across
  the 9 recorded two-round runs the best score rose in 3.
- The live coach still only advises (`REWARDSMITH_COACH_STOPS=0`). It made 91 notes and
  no stops at the hackathon. Its rewrite advice is now kept (`coach_fix` events) and given
  to the editor on the next round or follow-up.
- Successive halving (`REWARDSMITH_HALVING`) and the Droid editor
  (`REWARDSMITH_EDITOR=droid`) are not reachable from Instant or Effort mode.

## 8. Smaller things

- The benchmark's `limp` behavior needs a per-foot contact metric and is skipped.
- `spin_in_place` is unstable across identical training runs (see the regression suite
  notes in the README), so it only warns.
- Fake mode synthesizes metrics from a hash of the reward's source. It exercises the
  loop and the board, and says nothing about what a robot would learn.
