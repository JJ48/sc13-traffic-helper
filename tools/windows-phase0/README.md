# Tools

Scripts for Windows that load the mod into the running game and run the tests. All of them check the game build first and refuse to attach to a build they do not know.

| Script | What it is for |
| --- | --- |
| `dev_load_runtime.py` | The developer loader: sets the settings in the game process, loads the DLL and prints its status. The repository README shows how to use it. |
| `sc13probe.py` | Shared code: the build check and the one-session-at-a-time lock that every script uses. |
| `ab_day_bench.py` | The test bench that produced the summary tables in `fixtures`: it loads the DLL with a chosen configuration, samples the roads twice a second and writes one result per run. |
| `msvc-env.ps1` | Points cargo at an installed MSVC toolchain and Windows SDK for the 32-bit build. |
| `probe_*.py`, `rpm_*.py`, `rtti_*.py`, `capture_*.py`, `run_probe.py`, `transport_probe.js` | Read-only probes used during reverse engineering. |

`fixtures` holds the summary tables of the test runs (`*_summary.csv` and `*_tails.csv`, one row per run) and the few data files the tests read.

