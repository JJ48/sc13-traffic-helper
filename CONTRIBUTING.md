# Contributing

Thank you for looking. This project is a preview; expect rough edges.

## Ground rules

- **The mod must fail closed.** Every hook verifies the bytes it patches and does nothing on a game build it does not know. A change that can leave the game in a half-patched state will not be merged.
- **No heap allocation on the hook path after install, no panics, a clean kill-switch restore.** The tests under `crates/sim-runtime/tests` enforce the first; keep them passing.
- **Measure before you claim.** Day totals of the test city vary about 10 % between runs, so one run proves nothing. Use interleaved rounds (regular, your change, the fine step) and report every run, including the ones that go against you.
- **Say what you did not test.**

## Checks before a pull request

```
cargo test -p sim-runtime
cargo clippy -p sim-runtime --all-targets -- -D warnings
cargo clippy -p sim-runtime --target i686-pc-windows-msvc --all-targets -- -D warnings
cargo check -p sim-runtime --target i686-pc-windows-msvc --tests
cargo fmt -- --check
```


The x86 round-trip tests of the stubs only run on Windows (`i686-pc-windows-msvc`).

## Useful ways to help

- Try the helper on another city or game speed and report what you see, with the runtime log.
- Help make the DLL loadable by Simoder (no entry point, no thread-local storage, kernel32-only imports, the version 2 native interface).

## Licence of contributions

Unless you state otherwise, any contribution you submit is licensed as the project is: MIT OR Apache-2.0, without additional terms.
