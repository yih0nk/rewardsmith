# Success checks

The checker sees the generated scene before training. For reaching a fixed object
or entering a zone, checks use `target_reached` and `target_fell`, measured across
32 fresh episodes of up to 10 seconds. The default criteria are at least 80%
reaching the target and at most 10% falling. Inclusive comparisons (`>=`, `<=`)
make those thresholds explicit. A robot may reach the target and stop; continued
forward speed is not required. Missing or non-finite measurements fail their clauses.

The fixed spec is used for candidate ranking, early stopping and the stored success
result. The board displays each clause's measured value, threshold and outcome.
Checks remain immutable; an old spec missing the scene objective is retained but
marked unverified. Checker errors and unsupported tasks also remain unverified.

Scene success also supports named per-episode outcomes:

| Outcome | Passes when |
|---|---|
| `push:box:zone` | A movable object starts outside the zone, moves at least 0.1 m while the robot is nearby, settles fully inside for 0.5 s and remains inside at termination. Containment includes object size; touching is not enough. |
| `climb:step` | The upright robot is above the box top with at least two feet in contact with its top surface, sustained for 0.5 s. |
| `stand_on:step` | The robot is supported on the step and stationary for 1 s (net motion over each half second, so action noise doesn't count). |
| `avoid:obstacle` | Conservative swept planar clearance of the robot and feet around the obstacle throughout the episode, plus at least 0.5 m of progress. Standing still cannot pass. |
| `all:reach:goal&avoid:obstacle` | Both objectives hold in the same episodes. |
| `sequence:reach:ball>climb:step>stand_on:step` | Stages complete in order, with fresh holding intervals after each. `@SECONDS` sets an explicit hold of up to 10 s, e.g. `stand_on:step@2`. The whole sequence must fit in the 10 s evaluation. |

Avoidance and pushing use geometry, proximity and displacement rather than
contact-force attribution. Named objects are validated against the generated scene:
only movable objects can be pushed into zones, and only fixed boxes can be climbed.
Event rates default to `>= 0.8` with `scene_fell <= 0.1`. Measurements after the first
termination never count, and invalid telemetry fails closed. Each candidate gets a
small `scene_evaluation.json` with per-episode results and completion times. Plans
are sent to cold and warm training processes; the fake simulator synthesizes rates
for UI development and does not demonstrate real task performance.

The checker does not reject task classes by keyword. Claude receives an event
catalog for the scene and composes checks; the fake checker handles common English
action phrases. Requests beyond the event vocabulary remain unverified rather than
being weakened. Real MuJoCo contact tests validate scripted pushing, platform
support, avoidance and goal ordering. GPU rollout checks cover JAX and Warp in
separate processes, matching worker isolation. These checks validate measurements,
not learned-policy reliability; a verification-on/off performance comparison
remains future work.
