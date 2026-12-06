# Smart Signals and Routing

This document explains the optional smart signals and routing preset: what each part changes in the game, step by step, and why it is built this way. The [README](../README.md) gives the results and how to load the mod. The summary tables of the test runs are in [`tools/windows-phase0/fixtures`](../tools/windows-phase0/fixtures).

The preset is separate from the [helper](helper.md). It does not change how cars move. It changes signal timing, when cars re-check their route, and which lane they use.

Time units used here:

- One unit of game time is 120 game seconds.
- Signal durations are in the game's signal clock units. The game's own green durations are 1.75–5.25 of these units.

## The problem

The preset addresses four behaviors of the unmodded game. Each was read in the game code:

- The game's signal controller reacts to waiting cars. For example, it can rest in green when no car waits on the cross street. But each signal group's green duration is a fixed value that the controller does not change with the queues.
- A car keeps a plan of 12 road sections, starting with the current one. When it enters a road, the game adds only the new last section. The exit it takes at the next junction was chosen about 11 sections earlier and is not checked again.
- A stopped car gets a new route only after it has stood for 5 units, or 10 game minutes.
- Before a lane change, the game searches 200 m back on the target lane for a following car.

The counters of a two-day run in City 1 show how often the preset acts on these:

- At road entry, 5.0% of route checks found a better next exit and re-planned (34,794 of 695,621).
- The stop-line check made 23,962 early re-plans of stopped cars.
- The lane choice differed from the game's choice in 10.8% of decisions (113,348 of 1,044,916).

In the unmodded game in City 1 at 30 FPS, 63% of cars on the roads were stopped in an average sample.

## How it works

The parts run at different points of a frame. In the order they happen:

1. Inside the game's car update, when a car enters a road, the game first updates its planned route. The route check then runs (see below).
2. When the game picks the lane a car takes onto its next road, the lane choice runs.
3. When a car checks whether it can change lanes, the game's search for a following car covers 35 m instead of 200 m.
4. After the car update, at a fixed short interval, the mod reads the number of cars on each road direction.
5. In the same pass, the signal controller updates green durations.
6. Then the stop-line check marks stopped cars for an early re-plan. The game re-plans them in its next car update.

Only the car traffic system is changed. Drones and boats share the same code and are skipped.

### Signal controller

The controller acts on junctions with traffic signals. Each such junction has two signal groups, one for each pair of opposing approaches. For each junction:

1. It counts the cars on each incoming road, per lane and scaled by road length. Each road's count is capped at the number of cars it can hold.
2. It adds the cars on the chain of plain roads upstream of each approach, up to 8 roads or 600 m, stopping at the first junction.
3. Approaches that lead in from a highway get a weight of 1.35.
4. It smooths each group's demand over time.
5. It skips the junction if an emergency vehicle has pre-empted it, a pedestrian has called, or the junction is held for another vehicle.
6. If the smoothed demand is under 0.5 cars, it uses the game's own greens.
7. Otherwise, it sets a cycle of 2.5–9.0 units that grows with demand up to 20 cars. It splits the cycle between the two groups in proportion to demand. Each green stays between 1.0 units and the larger of 5.25 and the game's own green.
8. It writes a group's green duration only while that group is red, and only if the change is at least 0.30 units.

The game's controller then runs the phases with the new durations, and the visible lights follow. The mod never changes a yellow and never starts a long green. When the mod is switched off, it restores the game's own greens.

### Route check at road entry

When a car enters a road, the game shifts its planned route by one section. The mod then checks the exit the car has committed to at the next junction:

1. It skips cars that are pulling in or out, driving in a lot, or near their stop. It also skips a car whose next section is its destination or its queued stop.
2. It asks the game's path data for the next exits and their route costs, in metres. U-turns are not candidates.
3. It compares the committed exit with the cheapest one. Each car has its own threshold, fixed per car, between 100 m and 300 m.
4. If the committed exit costs more than the cheapest by more than the threshold, the mod asks the game to re-plan the car without U-turns. If the game finds no next exit, it re-plans once more with U-turns allowed.

The game's own path choice then picks the new route. The mod decides only whether to re-plan.

### Stop-line check

The game already re-plans a car that has stood for 10 game minutes. The stop-line check makes that happen sooner for cars at the front of a queue:

1. For each road direction, it takes the first car in each lane at the front, up to four lanes.
2. It keeps a car that is stopped, whose stop timer is running, and that is at its stop line or within 30 m of the end of the road.
3. It applies the same skips and the same cost test as the route check, with the car's own threshold.
4. If the test passes, it sets the car's stop timer to zero. The game's own re-plan then runs in the next car update.
5. The same car is not marked again within 2 units, or 4 game minutes.

### Lane option

The lane option has two parts:

- The lane-change search distance is cut from 200 m to 35 m.
- The entry lane choice. When the game decides which lane a car takes onto its next road, the mod looks at the lanes the turn allows. For each one, it measures the free room on the exit road, minus cars already committed to that lane. It takes the lane with the most room if it beats the game's choice by at least 8 m.

The chosen lane is stored for the car. Every later query for that car returns the same lane until it enters the road.

### Road congestion penalty

The game adds route cost to busy roads. A road more than 25%, 50%, or 75% full gets an extra route cost of 2, 6, or 16 times its length. Smart signals and routing leaves this penalty unchanged. The mod's own congestion penalty writer is off in this preset. It is on in the `v4` preset, which the DLL uses when no preset is set.

## What it does not do

- It does not change how cars accelerate, brake, or follow. That is the helper's part.
- It does not choose routes. The game's own path choice decides after a re-plan.
- It does not change the game's congestion penalties or U-turn costs.
- It does not use green waves, early ends of empty greens, or throttling for full exit roads. The code has these, but they are off in this preset.
- It does not change drones or boats.

## Design rationale

Each part uses the game's own mechanisms where possible:

- Signals: writing green durations only while a group is red keeps a running phase intact.
- Route check: at road entry, the game has not taken the junction reservation or the stop-line ticket for the next junction. At a stop line, the ticket and the go permission are already set.
- Stop-line check: the game already has a re-plan for stopped cars. The mod only changes its timing, with one write per car and no code patch.
- Lane option: one stored lane per car keeps every reader of the lane consistent until the car commits.

The car update cost of each part was measured in three sets of 12-game-hour runs in City 1 at 30 FPS. The unmodded car update took 2.0 ms per frame. The parts added:

| Part | Added car update time per frame |
| --- | --- |
| Lane option | About 1.1 ms |
| Signals and route check | About 0.9 ms |
| Stop-line check | About 0.3 ms |
| Whole preset | About 1.9 ms |

The traffic results of those sets did not separate the parts. The unmodded runs repeated within 0.6%, but each variant spread by 15–40% between sets. Each part was at or below the unmodded game in most sets.

Three interleaved rounds compared the preset with and without the helper in City 1 at 30 FPS:

| Configuration | Vehicle-hours | Trips completed | Median trip, minutes | Stopped share |
| --- | --- | --- | --- | --- |
| Unmodded | 53,655 | 34,129 | 81 | 63% |
| Helper | 41,615 | 38,520 | 60 | 55% |
| Smart signals and routing | 51,165 | 35,942 | 71 | 59% |
| Helper + smart signals and routing | 38,701 | 39,988 | 51 | 50% |

These rounds used the helper without its exit repair. In both pairings, the preset lowered standing car-hours in every round. It cut the median trip by about 10 minutes and raised trips completed. Its vehicle-hours gain on top of the helper, 2,914 on the mean, was inside the run-to-run spread.

Signals and the route check without the lane option and the stop-line check were also tested on top of the helper. At 30 FPS, three rounds showed no gain in vehicle-hours, 2% more trips completed, and 1.75 times the cost. At 60 FPS, two rounds showed the same. For this reason, these parts are not part of the helper.

With the release helper, the preset was tested again on top of it in City 1. Three paired rounds at 30 FPS gave 33,974 vehicle-hours against 37,226 for the helper alone (9% lower), with 39,014 trips completed against 37,965 and a mean trip of 75.5 minutes against 82.5. Two rounds at 60 FPS gave 34,526 against 36,961 (7% lower). The combination was lower in every round.

Uncapped in City 1, helper + smart signals and routing averaged 33,808 vehicle-hours over three runs, 16% below unmodded (40,366, five runs). Its runs ranged from 29,547 to 38,746.

An earlier test alternated the preset by game day in City 1. The longest stopped queue fell 15–34% and the stopped share 7.5–12%, but mean speed and trip time were not settled.

## Settings

The preset is set with `SC13_SIM_RUNTIME_PRESET=v4_2b`. The developer loader defaults to `vanilla`, which turns all of these parts off.

| Setting | Value in the preset | What changing it does |
| --- | --- | --- |
| `SC13_HYST_MIN_M` | `100` | Lower bound of the per-car threshold, in metres. Set alone, every car uses this one threshold. |
| `SC13_HYST_MAX_M` | `300` | Upper bound of the per-car threshold, in metres. A value below the lower bound is an error. |
| `SC13_STOPLINE_NUDGE` | `1` | `0` turns the stop-line check off. |
| `SC13_LANE_VETO_35M` | `1` | `0` restores the 200 m lane-change search. |
| `SC13_LANE_OPT` | `1` | `0` turns the entry lane choice off. |
| `SC13_LANE_MIN_GAIN_M` | `8` | The extra room, in metres, a lane needs to replace the game's choice. |

The README's test settings set `SC13_HYST_MIN_M=100`, `SC13_HYST_MAX_M=300`, and `SC13_STOPLINE_NUDGE=1`. These equal the preset's own values, so `SC13_SIM_RUNTIME_PRESET=v4_2b` alone gives the same configuration. Setting a threshold, or `SC13_STOPLINE_NUDGE=1`, on a preset without the route check is an error. Any error stops the mod from making changes.

The signal controller has no settings. Its values are fixed in the code.

## Cost and limitations

In City 1 at 30 FPS, the preset's car update cost was 2.65 ms per frame per 1,000 cars at the peaks, against 1.11 unmodded. With the helper, it was 3.15 ms, against 1.33 for the helper alone. Uncapped, it reduced the frame rate by about 9 FPS in City 1 (116 against 125) and about 3 FPS in City 2.

Known limits and cases where it made something worse:

- The exit queue in City 1 grew: 5,376 car-hours against 4,297 unmodded, and 3,833 against 2,763 on top of the helper.
- Cars per green fell from 6.80 to 6.15, because the controller makes 21–26% more, shorter greens. The total number of cars through signals rose.
- It did not change the longest stopped queue (108 against 107 cars). On top of the helper, it did not change the 90th and 95th percentile trip times.
- In City 2 at 30 FPS, the preset alone made the longest stopped queue longer: a mean of 127 cars against 92 unmodded, and a peak of 555 against 301 (one run each). At 60 FPS and uncapped, it was level or slightly shorter.
- In City 2 its gain fell as the frame rate rose: 17% fewer vehicle-hours at 30 FPS and 9% at 60 FPS (two runs each), and 1% more uncapped (one run each).

## Code references

- `crates/sim-runtime/src/session.rs`: `Preset` and `SessionConfig::v4_2b`, and the order of the pass after the car update.
- `crates/sim-runtime/src/signals.rs`: the signal controller and `SignalConfig::v4_1`.
- `crates/sim-runtime/src/hyst_replan.rs`: the route check at road entry and `HystConfig::v4_2b`.
- `crates/sim-runtime/src/stopline_nudge.rs`: the stop-line check.
- `crates/sim-runtime/src/lane_opt.rs`: the lane-change search and the entry lane choice.
- `crates/sim-runtime/src/bpr_writer.rs`: the congestion penalty writer, off in this preset.

For readers of the code: the route check redirects the two calls of the route shift at `0x72e670` and `0x72ae32`. The lane-change search distance is the operand at `0x731e7c`. The entry lane function is `0x720a60`. The stop-line check writes the stop timer at agent `+0x180`, which the game's block at `0x733a65` tests. The game's congestion penalty is vtable slot 63, `0x7210B0`.

## Sources

All numbers were measured in the live game. The summary tables, one row per run, are in `tools/windows-phase0/fixtures` (`*_summary.csv` and `*_tails.csv`).
