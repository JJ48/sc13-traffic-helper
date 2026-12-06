# SimCity (2013) Traffic Fix

A mod for SimCity (2013) that makes traffic independent of the frame rate, with the tools used to load and test it.

This is a preview for modders and testers. It is not a finished release, and there is no committed roadmap.

This project is not affiliated with or endorsed by Electronic Arts or Maxis. You need your own copy of the game. The mod loads a DLL into the game process. Use it offline with a backup save, at your own risk.

## Overview

SimCity updates cars once per frame. At the fastest game speed and 30 FPS, each update covers 8 seconds of game time. This causes cars to start late behind the car ahead, queues to clear slowly, and cars leaving the city to stop one by one. Traffic gets worse as the frame rate drops.

The `SC13_STEP_FIX=helper` setting fixes this by breaking selected vehicle speed updates into smaller steps within each frame. It corrects how cars move without changing the game's traffic rules, routes, signals, or lane choices. [How the helper works](docs/helper.md) explains each step and the reasoning.

The repository also includes an optional smart signals and routing preset. It adjusts signal timing and adds routing and lane rules. It is separate from the helper and must be enabled explicitly when using the developer loader. [How smart signals and routing works](docs/smart-signals-and-routing.md) explains each part.

## Results

Tests used two cities at the fastest game speed, with 30 game hours per run:

- City 1: approximately 100,000 population, as reported by the game.
- City 2: approximately 45,000 population.

The summary tables of the test runs are in [`tools/windows-phase0/fixtures`](tools/windows-phase0/fixtures) (`*_summary.csv`, one row per run).

Four configurations were compared:

| Configuration | Settings |
| --- | --- |
| Unmodded | No changes to the game. The DLL was loaded only to hold the frame rate and to measure. |
| Helper | `SC13_STEP_FIX=helper` |
| Smart signals and routing | `SC13_SIM_RUNTIME_PRESET=v4_2b`, `SC13_HYST_MIN_M=100`, `SC13_HYST_MAX_M=300`, `SC13_STOPLINE_NUDGE=1` |
| Helper + smart signals and routing | Both sets of settings above |

The 30 and 60 FPS runs were held at that frame rate with the mod's frame cap (`SC13_FRAME_CAP_FPS`).

Vehicle-hours measure the total time all cars spend on the roads during the 30 game hours. Lower is better. Run counts appear in parentheses.

### Test setup

- Test machine: AMD Ryzen 7 9800X3D, 32 GB DDR5-6000, Radeon RX 9070 XT, Windows 11 Pro.
- The game ran in a 1920×820 window on a 3440×1440 display, with the same graphics settings in every run.
- Before each run the test restores the same save and restarts the game. The mod is loaded at launch.
- Each run plays at the fastest speed with no input. The measured window is 30 game hours, from 06:00 on the first day to 12:00 on the second.
- The bench script (`tools/windows-phase0/ab_day_bench.py`) counts the cars on the roads twice a second and writes one row per run.
- The configurations ran in interleaved rounds.
- Uncapped means no frame cap: about 126 FPS in City 1 and about 140 FPS in City 2 on this machine.

### City 1

#### Vehicle-hours

| Configuration | 30 FPS | 60 FPS | Uncapped (~126 FPS) |
| --- | --- | --- | --- |
| Unmodded | 54,300 (4) | 45,400 (4) | 40,400 (5) |
| Helper | 37,400 (7) | 37,300 (4) | 37,800 (5) |
| Smart signals and routing | 51,200 (3) | 39,700 (2) | 37,300 (3) |
| Helper + smart signals and routing | 34,000 (3) | 34,500 (2) | 33,800 (3) |

#### Mean trip time, minutes

| Configuration | 30 FPS | 60 FPS | Uncapped |
| --- | --- | --- | --- |
| Unmodded | 123 | 97 | 89 |
| Helper | 82 | 78 | 84 |
| Smart signals and routing | 111 | 86 | 81 |
| Helper + smart signals and routing | 76 | 75 | 74 |

### City 2

#### Vehicle-hours

| Configuration | 30 FPS | 60 FPS | Uncapped (~140 FPS) |
| --- | --- | --- | --- |
| Unmodded | 37,300 (2) | 22,000 (2) | 20,300 (1) |
| Helper | 21,300 (2) | 20,400 (2) | 20,300 (1) |
| Smart signals and routing | 30,800 (2) | 20,100 (2) | 20,500 (1) |
| Helper + smart signals and routing | 18,200 (2) | 18,300 (2) | 18,300 (2) |

#### Mean trip time, minutes

| Configuration | 30 FPS | 60 FPS | Uncapped |
| --- | --- | --- | --- |
| Unmodded | 117 | 71 | 63 |
| Helper | 73 | 67 | 65 |
| Smart signals and routing | 95 | 67 | 64 |
| Helper + smart signals and routing | 64 | 60 | 64 |

### Performance cost

City 1, at rush hour. Times are milliseconds per frame per 1,000 cars, for the car update only.

| Configuration | 30 FPS | 60 FPS | Uncapped | Uncapped FPS |
| --- | --- | --- | --- | --- |
| Unmodded | 1.12 ms | 0.98 ms | 0.91 ms | 126 |
| Helper | 1.44 ms | 1.15 ms | 0.95 ms | 126 |
| Smart signals and routing | 2.65 ms | 1.97 ms | 1.62 ms | 117 |
| Helper + smart signals and routing | 3.45 ms | 2.20 ms | 1.83 ms | 117 |

### What the results show

- With the helper, traffic no longer depended on the frame rate. City 1 had about 37,500 vehicle-hours at 30 FPS, at 60 FPS, and uncapped. City 2 had 20,300 to 21,300 at all three. Unmodded, City 1 ranged from 54,300 down to 40,400 and City 2 from 37,300 down to 20,300.
- The helper's gain is therefore largest at low frame rates: 31% in City 1 and 43% in City 2 at 30 FPS. Where the unmodded game already reaches that level, as City 2 does at 60 FPS and above, the helper changes little. Uncapped in City 1, over five rounds, the helper averaged 6% fewer vehicle-hours than unmodded. Three rounds were lower and two were higher, so that difference is within run-to-run variation.
- Smart signals and routing alone reduced vehicle-hours in City 1 by 6% at 30 FPS and 8% uncapped. At 60 FPS it was 7% lower than unmodded within its own test rounds. In City 2, the reduction was 17% at 30 FPS, 9% at 60 FPS, and negligible uncapped. At 30 FPS, it also increased City 2's longest queue.
- Helper + smart signals and routing was level across frame rates too, at about 34,000 in City 1 and 18,300 in City 2, the lowest mean in every column. In paired rounds, adding the preset to the helper lowered City 1's vehicle-hours by 9% at 30 FPS and 7% at 60 FPS, and it was lower in every round. Uncapped, its three runs ranged from 29,500 to 38,700. Use the optional preset with the helper. The combination costs about 2.4 times the helper's car update time at 30 FPS and about twice at 60 FPS and uncapped, and it reduced uncapped performance by about 9 FPS.
- For comparison, running the game's entire car update six times per frame (`SC13_CAR_STEP_MAX=0.0125`) produced 37,100 vehicle-hours in City 1 at 30 FPS, at a cost of 4.7 ms.

Daily totals vary by about 10% between runs of the same configuration. A 5% difference with only a few runs is too small to draw a conclusion.

## Validation and limitations

Additional checks on the helper build:

- A ten-game-day run maintained 30 FPS in every hour, with no runtime errors and no change to the save.
- With an emulated slow CPU, the game maintained the same frame rate as the unmodded game.
- At the middle game speed, a 12-game-hour test recorded 22% fewer vehicle-hours.
- One manual test covered road construction and demolition with active traffic, speed changes, switching cities, and a normal exit. There were no runtime errors. Saves written with the mod loaded also opened in the unmodded game.

The frame rates tested were 30 FPS, 60 FPS, and uncapped (about 126 FPS in City 1 and 140 FPS in City 2). Frame rates below 30 FPS have not been tested.

Testing is limited to these two cities. Other game builds, long manual play sessions, multiplayer, and online play have not been tested.

The supported build is EA App 10.3.6.0, changelist 997255. The mod checks the build before applying hooks and makes no changes if it does not recognize the build.

## Installation and usage

There is no installer. [Simoder](https://github.com/SimCity13-Modders/Simoder) support is pending. For now, use the developer loader included in this repository.

### Requirements

- Windows and your own copy of the supported game build.
- Python 3, Frida, and `frida-tools`.
- An administrator PowerShell window to attach to the game.
- A prebuilt `sim_runtime.dll`, or the Rust toolchain described in [`crates/sim-runtime/README.md`](crates/sim-runtime/README.md).

### Setup

1. Download `sim_runtime.dll` from this repository's Releases page. The release includes its SHA-256 hash. To build it yourself, run:

   ```powershell
   cargo build -p sim-runtime --release --target i686-pc-windows-msvc
   ```

2. Install Frida:

   ```powershell
   pip install frida frida-tools
   ```

3. Start SimCity. You can load the mod at the main menu or after loading a city. Both have been tested.

4. Open PowerShell as administrator and run this command from the repository directory:

   ```powershell
   python tools\windows-phase0\dev_load_runtime.py (Get-Process SimCity).Id --stay --env SC13_STEP_FIX=helper --dll path\to\sim_runtime.dll
   ```

   Replace `path\to\sim_runtime.dll` with your DLL path. If you built the DLL yourself, omit `--dll` and its path.

   The loader checks the game build, sets the configuration in the game process, loads the DLL, and prints its status once a minute. A successful load shows:

   ```text
   SdPrepare -> OK
   SdAdmit   -> OK
   runtime is in; press Ctrl+C here to take it out before you close the game
   ```

   If either preparation or admission fails, the mod has not applied any hooks.

5. To unload the mod, press Ctrl+C in PowerShell or quit the game. The in-game kill switch, Ctrl+Shift+F12, restores every patched byte.

### Configuration notes

- The developer loader defaults to `SC13_SIM_RUNTIME_PRESET=vanilla`. This applies only the changes you explicitly enable. The optional preset tests above used the listed `v4_2b` settings.
- To use the optional preset with the helper, add `--env SC13_SIM_RUNTIME_PRESET=v4_2b` to the loader command.
- If `SC13_SIM_RUNTIME_PRESET` is absent, the DLL itself defaults to `v4`, which also changes road congestion penalties. This differs from the developer loader's default.
- The game resets its speed to the slowest setting shortly after loading a city. Set the speed again after loading. This also happens without the mod.
- On the test machine, some city loads stalled for six to eight minutes before completing. This happened in about 4 of 10 unmodded loads and 2 of 4 loads with the mod active at the main menu. These samples do not establish a difference.
- Logs are written to `%TEMP%\sc13-sim-runtime.log`. Include this file when reporting a problem.

## Settings

`SC13_STEP_FIX` controls the car update fix. Values are case-insensitive. An unrecognized value causes an error, and the mod makes no changes.

| Value | Behavior | Performance cost |
| --- | --- | --- |
| Unset or `off` | Uses the game's normal car update. | None. |
| `helper` | Breaks selected speed updates into steps of at most about 1.5 game seconds. Applies to cars following another car, braking for a stop line, or braking for their arrival stop. Also lets a stopped car start once the car ahead moves. | About 30% more car update time at 30 FPS: 1.4 ms versus 1.1 ms per frame per 1,000 cars. No measurable cost uncapped. |

The helper works within the game's single car update per frame. It does not add full car updates or move cars inside junctions. Routes, signals, and lane choices stay the same.

The helper also reduced detected overlaps with the car ahead: 1.7% of look-ahead checks, compared with 2.1% unmodded.

The `helper` setting configures `SC13_MICRO_STEP`, `SC13_MICRO_START`, and `SC13_MICRO_RULES`. Explicit values for these settings override the corresponding helper defaults. The log's `step fix:` line shows the active values.

## Repository structure

| Path | Contents |
| --- | --- |
| `crates/sim-runtime` | The 32-bit Rust DLL, verified call-site and vtable hooks, and measurement tools. |
| `crates/traffic-solver` | Routing and flow solvers used by the optional presets. |
| `tools/windows-phase0` | Developer loader, test bench, read-only probes, and the summary tables of the test runs. |
| `docs` | How the helper and the optional preset work. |

Reverse engineering notes on the game's car update (line-by-line pseudocode and annotated listings) are in a separate repository: [sc13-car-update-pseudocode](https://github.com/JJ48/sc13-car-update-pseudocode).

## Acknowledgements

- Early reverse engineering used function names and addresses documented by the [OpenSCP](https://github.com/Fluffy-SC2013/fluffy-open-scp) project.
- The DLL's interface follows the native module design of [Simoder](https://github.com/SimCity13-Modders/Simoder).

## Contributing

Run the workspace tests after making a change:

```sh
cargo test --workspace
```

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for more information.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as defined in the Apache-2.0 license, shall be dual licensed as below, without any additional terms or conditions.

## License

Licensed under either of the following, at your option:

- [Apache License, Version 2.0](LICENSE-APACHE) ([license text](https://www.apache.org/licenses/LICENSE-2.0))
- [MIT License](LICENSE-MIT) ([license text](https://opensource.org/licenses/MIT))
