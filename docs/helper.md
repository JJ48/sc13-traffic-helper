# The Car Update Helper

This document explains the helper (`SC13_STEP_FIX=helper`): what it changes in the game, step by step, and why it is built this way. The [README](../README.md) gives the results and how to load the mod. The summary tables of the test runs are in [`tools/windows-phase0/fixtures`](../tools/windows-phase0/fixtures).

Time units used here:

- One unit of game time is 120 game seconds.
- At the fastest game speed and 30 FPS, one car update covers about 0.067 units, or 8 game seconds.
- The helper's small-step target is 0.0125 units, or 1.5 game seconds.

## The problem

SimCity updates each car once per frame. The length of that update is the game time since the last frame. At the fastest speed and 30 FPS, it is 8 game seconds. At 60 FPS it is 4 game seconds.

During one car update, a braking car keeps one braking rate for the whole update. Its look-ahead also includes one whole update of travel. With a long update, cars brake too early and too long, keep larger gaps, and start late behind the car ahead.

The effect was measured in City 1 at 30 FPS, in three interleaved rounds. The game's full car update was also run six times per frame as a reference (`SC13_CAR_STEP_MAX`):

| Configuration | Vehicle-hours | Trips completed | Mean trip, minutes | Cars per green |
| --- | --- | --- | --- | --- |
| Unmodded | 56,812 | 34,409 | 119.9 | 6.84 |
| Six full car updates per frame | 33,409 | 38,571 | 73.6 | 7.97 |

Other measurements show the same cause:

- In City 2, the unmodded game recorded 37,330 vehicle-hours at 30 FPS and 22,032 at 60 FPS (two runs each), and 20,257 uncapped (one run).
- In City 1, moving time per trip started was 0.450 hours at 30 FPS, 0.371 at 60 FPS (one run), and 0.265–0.282 with six car updates per frame.
- Cars leaving City 1 must stop at a point before the game removes them. On the unmodded game, each such car spent about 204 game seconds braking toward that stop and 104 standing. With six car updates per frame, the times were 51 and 5. The exit area held 4,620 car-hours of queueing in 30 game hours.

Running the full car update six times per frame removes most of the penalty, but it costs about 4.5 times as much car update time. The helper is a cheaper way to get most of that gain.

## How it works

The game still runs one car update per frame. The helper acts at one point inside it: the speed update of each car. In the order things happen in a frame:

1. The game measures the frame's update length. The helper divides it into k small steps, with k = ceil(update length / 0.0125), at most 12. At 30 FPS and the fastest speed, k is 6, so each small step is about 1.3 game seconds. If k is 1, the helper does nothing in that frame.
2. The game decides, for each car, what it is braking toward: the car ahead, a stop line, a blocked gap, or its arrival stop. The helper does not change this decision.
3. At each car's speed update, the helper records the car's lane and travel so that the car behind it can read them.
4. The helper then checks whether to take the car. It takes a car that is moving and in stop mode (the state in which a car is braking toward something), and is bound to the car ahead, a stop line, or a blocked gap. It also takes a moving car that is braking toward its arrival stop, such as the region exit. It takes a standing car in a queue when the car ahead moves off during this update.
5. For a selected car, the helper computes k small steps of the game's own braking and following rules. Each small step recomputes the look-ahead, the gap, whether the car is still bound, the braking rate, and the speed. The arithmetic is single precision in the game's own order.
6. For the gap to the car ahead, the helper uses that car's recorded travel at the end of each small step. If the game updates the car ahead later in this frame, or the car ahead is inside a junction, the helper predicts its travel from its current speed and braking state. If neither is possible, the car ahead is treated as a fixed wall, which is the safe choice.
7. The helper hands the result back to the game. It sets the car's speed so that the game's own travel calculation gives the helper's travel. After the game takes that travel, it writes the true final speed. It also writes the trip clock, the stop timers, and the stop-mode state that the last small step left.
8. The game then does the rest of the update itself: crossing a stop line, entering a junction, snapping a slow car to rest, and handing a car at its arrival stop over to its destination.

Every car that is not selected gets the game's normal speed update. A car that comes to rest at its stop line inside the frame stops exactly there, as it would with fine steps.

The helper's rules each cover one part of this. The `helper` level turns on all of them:

| Rule | What it adds |
| --- | --- |
| `gen` | Records from the car ahead count only if they were written in this update. |
| `path` | Each helped car records its travel at every small step for the car behind. |
| `other` | A car ahead that has already entered the road beyond is used if it has a record from this update. |
| `flags` | The car is handed back with the following state that its last small step left. |
| `predict` | A car ahead that the game updates later in the frame, or that is inside a junction, is predicted instead of treated as a wall. |
| `lane` | A car in a lane change that began before this update is helped. |
| `lanelead` | A car ahead that is changing lanes gives its real travel. |
| `startpredict` | A standing car can start on the prediction of the car ahead. |
| `boxexact` | Travel of a car ahead inside a junction is mapped onto the follower's path and followed onto the exit road. |
| `arrive` | A car braking toward its arrival stop is brought to rest in small steps. |

## What it does not do

- It does not run extra car updates. The game's update count per frame is unchanged.
- It does not move cars inside junctions.
- It does not change routes, signals, lane choices, or the game's traffic rules.
- It does not change junction decisions. Whether a light is red, whether the exit has room, and the merge and gate tests are taken once per frame by the game, as without the mod.
- It does not help free cars, which are cars that are not braking for anything. It also does not help cars arriving at a curb or a parking lot, or a car whose lane change starts in this update.
- It does nothing when the frame's update is already 0.0125 units or shorter.

## Design rationale

One fix that was built and measured runs the game's entire car update several times per frame. In City 1 at 30 FPS it gave the lowest vehicle-hours of all arms: 33,409 against 56,812 unmodded. Its car update cost was 5.14 ms per frame per 1,000 cars at the rush-hour peaks, against 1.13 unmodded. The aim was the traffic of short steps at about the cost of one update per frame, so that large cities stay affordable. Repeating the whole update for every car does not meet that aim.

A count of the decisions that change inside one frame showed where the gain is. With six car updates per frame, two things changed most often within a frame:

- whether a car is in stop mode;
- whether it is bound to the car ahead.

Each changed more than a million times in each direction in one 30-game-hour run, worth about 2,000 car-hours of frame time. All junction tests together changed about 63,000 times, worth under 80 car-hours.

So the gain is in braking and following, not in junction decisions. The helper re-decides braking and following for each selected car inside the frame and leaves junction decisions to the game once per frame.

The first full version of the helper kept 75% of the vehicle-hours gain of six car updates per frame (three rounds, 39,195 vehicle-hours). An hourly breakdown showed where the rest was:

- The helper recovered 86% of the cut in standing car-hours and 49% of the cut in moving car-hours.
- Cars standing at a red light or waiting for room at the exit were level with six car updates per frame.
- Rules that changed only the first car at a stop line moved nothing. These rules (`redline`, `unblock`, `rollhold`, `noline`) remain as diagnostics and are not part of the level.

A count by car class measured the stop at the region exit. Cars braking toward their arrival stop were excluded from the helper, and on the unmodded update they crept toward that stop over many updates. The `arrive` rule brings these cars to rest in small steps and leaves the hand-over to the game. In three interleaved rounds it lowered vehicle-hours by 13% (42,893 to 37,278), and exit-area queueing fell from 2,637 to 474 car-hours.

A rule that also helped free cars was built and refused. When a free car is helped, its follower stays on the game's update, travels too far, and closes on it.

## Settings

`SC13_STEP_FIX=helper` sets the three settings below. An explicit value of any of them overrides the level's value. The log's `step fix:` line shows the active values.

| Setting | Value in `helper` | What changing it does |
| --- | --- | --- |
| `SC13_MICRO_STEP` | `0.0125` | The small-step target in units of game time, from above 0 to 0.1. A smaller value gives more small steps per car, up to 12. `count` computes the helper's result and counts the difference, but keeps the game's result. `off` turns the helper off. |
| `SC13_MICRO_START` | `1` | Starts standing cars in a queue inside the update. `count` only counts. `off` leaves standing cars to the game. |
| `SC13_MICRO_RULES` | `gen,path,other,flags,predict,lane,lanelead,startpredict,boxexact,arrive` | The rule list. `all` is the first eight rules without `boxexact` and `arrive`. `none` turns all rules off. Removing a rule leaves that case to the game or to the safe wall. |

Related notes:

- `SC13_MICRO_STEP_HORIZON=1` adds an optional look-ahead correction. The level does not set it.
- The diagnostic rules `noline`, `redline`, `unblock`, `rollhold`, `boxstep`, `why`, and `freecount` exist for measurement. The level does not use them.
- The helper is refused together with `SC13_LEADER_CREDIT` above 0, `SC13_CAR_STEP_SLEEP`, or `SC13_CAR_STEP_TWO_RATE`. In that case the mod makes no changes.

## Cost and limitations

Car update cost, in milliseconds per frame per 1,000 cars at the rush-hour peaks in City 1:

| Configuration | 30 FPS | 60 FPS |
| --- | --- | --- |
| Unmodded | 1.12 | 0.98 |
| Helper | 1.44 | 1.15 |

Uncapped, the helper used a mean of 2.0 small steps and cost no frame rate: 126.3 FPS against 125.8 over five rounds. With an emulated slow CPU at 30 FPS, the frame rate held as unmodded (29.96 against 29.94 FPS). A 240-game-hour run held a mean of 29.99 FPS, with no runtime errors and no save mismatches.

Known limits and cases where the result was worse:

- In dense traffic, the helper's moving cars were no faster than the unmodded game's. Its gain there came from fewer standing cars.
- In the first helper rounds, a car inside a junction following another car inside a junction overlapped more often: 1.1–1.3% of look-ahead checks, against 0.3–0.4% unmodded. Over all look-ahead checks, overlaps fell from about 2.1% to 1.7%.
- Without `arrive`, the exit queue grew. At 60 FPS it held 2,249 car-hours against 700 unmodded. `arrive` repairs this and is part of the level.
- With `arrive`, trips completed were about 1,100 lower on the mean than without it. The ranges overlapped, and the cause is not known.
- About a quarter of arrival-stop updates were not helped because the car was changing lanes.
- In City 2 at 60 FPS and uncapped, the helper changed little, because the frame-rate penalty was already gone.
- Uncapped in City 1, five rounds gave a mean of 37,791 vehicle-hours against 40,366 unmodded (6% lower). Three rounds were lower and two were higher, so the difference is within run-to-run variation.

## Code references

- `crates/sim-runtime/src/step_fix.rs`: the `SC13_STEP_FIX` levels and the `helper` values.
- `crates/sim-runtime/src/micro_step.rs`: selection, small steps, hand-off, and the rule list.
- `crates/sim-runtime/src/micro_step/predict.rs`: the prediction of a car ahead that the game updates later in the frame.
- `crates/sim-runtime/src/micro_step/arrive.rs`: the `arrive` rule.

For readers of the code: the selection is `v > 0`, flag bit 0, and none of bits 1, 5–8, 10, 17, 18–20, or 22. Bit 2 binds to the car ahead, bit 4 to a stop line, and a zero gap at `+0x174` to a blocked gap. The `arrive` rule takes bit 18 when the gap at `+0x174` equals the reservation gap at `+0x1a0`. The two hand-off sites are the speed update call at `0x733ada` and the first call of the move at `0x73452c`.

## Sources

All numbers were measured in the live game. The summary tables, one row per run, are in `tools/windows-phase0/fixtures` (`*_summary.csv` and `*_tails.csv`).
