//! `ENGINE` (the session mutex in `src/runtime.rs`) is not re-entrant. The
//! first live run with `SC13_MICRO_STEP=count` on `929db5e` hung the game's
//! main thread at the first hourly line: `main_thread_tick` held the guard,
//! `log_micro_hour` → `log_micro_lines` called `micro_requested()`, which
//! locked `ENGINE` again.
//!
//! `runtime.rs` compiles for Windows only, so its own test (the loggers
//! driven under the guard on a worker thread) runs only at the Windows
//! gate. This host test checks the same rule on the source, by
//! construction: every function that is reached with the guard held must
//! not reach, through calls to functions of `runtime.rs`, a function that
//! names `ENGINE`. Reached with the guard held:
//!
//! - every function that takes the state (`EngineState`): a caller can
//!   only have it through a guard;
//! - every logger (`log_*`): the hourly lines, the kill-switch lines and
//!   the drain's lines;
//! - the calls a function makes after it took a guard that lives to its
//!   end (`main_thread_tick`, `penalty_writer_tick`,
//!   `install_stopline_nudge`, `install_speed_mod`).
//!
//! The scan is textual (comments and string literals removed; a call is an
//! identifier directly followed by `(`, not after `.` or `::`); every
//! definition of a name counts (the `cfg` variants), so it errs on the
//! safe side.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// `src` without comments, string literals and char literals (replaced by
/// spaces, newlines kept).
fn strip(src: &str) -> String {
    let b = src.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c == b'/' && b.get(i + 1) == Some(&b'/') {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
        } else if c == b'/' && b.get(i + 1) == Some(&b'*') {
            i += 2;
            while i + 1 < b.len() && !(b[i] == b'*' && b[i + 1] == b'/') {
                if b[i] == b'\n' {
                    out.push(b'\n');
                }
                i += 1;
            }
            i += 2;
        } else if c == b'r' && matches!(b.get(i + 1), Some(b'"' | b'#')) && !ident(b, i) {
            // Raw string r"..." / r#"..."#.
            let mut j = i + 1;
            let mut hashes = 0;
            while b.get(j) == Some(&b'#') {
                hashes += 1;
                j += 1;
            }
            if b.get(j) != Some(&b'"') {
                out.push(c);
                i += 1;
                continue;
            }
            j += 1;
            loop {
                if j >= b.len() {
                    break;
                }
                if b[j] == b'"' && (0..hashes).all(|h| b.get(j + 1 + h) == Some(&b'#')) {
                    j += 1 + hashes;
                    break;
                }
                j += 1;
            }
            out.push(b' ');
            i = j;
        } else if c == b'"' {
            i += 1;
            while i < b.len() && b[i] != b'"' {
                if b[i] == b'\\' {
                    i += 1;
                }
                i += 1;
            }
            i += 1;
            out.push(b' ');
        } else if c == b'\'' {
            // A char literal ('x', '\n', '\''), else a lifetime.
            if b.get(i + 1) == Some(&b'\\') {
                let mut j = i + 2;
                while j < b.len() && b[j] != b'\'' {
                    j += 1;
                }
                i = j + 1;
                out.push(b' ');
            } else if b.get(i + 2) == Some(&b'\'') {
                i += 3;
                out.push(b' ');
            } else {
                out.push(c);
                i += 1;
            }
        } else {
            out.push(c);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// `b[i - 1]` is part of an identifier.
fn ident(b: &[u8], i: usize) -> bool {
    i > 0 && (b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_')
}

/// One function name: its parameters and body (every definition of the
/// name, concatenated) and each definition's body on its own.
#[derive(Default)]
struct Func {
    params: String,
    body: String,
    defs: Vec<String>,
}

/// Every `fn name(...) ... { body }` of `src` (stripped), bodies of the
/// same name concatenated.
fn functions(src: &str) -> BTreeMap<String, Func> {
    let b = src.as_bytes();
    let mut out: BTreeMap<String, Func> = BTreeMap::new();
    let mut i = 0;
    while let Some(p) = src[i..].find("fn ") {
        let at = i + p;
        i = at + 3;
        if ident(b, at) {
            continue;
        }
        let name_end = src[i..]
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .map_or(src.len(), |n| i + n);
        let name = &src[i..name_end];
        if name.is_empty() {
            continue;
        }
        let Some(open) = src[name_end..].find('(').map(|n| name_end + n) else {
            break;
        };
        // Generics before the parameters are allowed; anything else means
        // this was not a definition.
        if !src[name_end..open].trim().is_empty() && !src[name_end..open].trim().starts_with('<') {
            continue;
        }
        let mut d = 0i32;
        let mut j = open;
        while j < b.len() {
            match b[j] {
                b'(' => d += 1,
                b')' => {
                    d -= 1;
                    if d == 0 {
                        break;
                    }
                }
                _ => {}
            }
            j += 1;
        }
        let params = &src[open..j.min(src.len())];
        let brace = src[j..].find('{').map(|n| j + n);
        let semi = src[j..].find(';').map(|n| j + n);
        let Some(brace) = brace else { break };
        if semi.is_some_and(|s| s < brace) {
            continue;
        }
        let mut d = 0i32;
        let mut k = brace;
        while k < b.len() {
            match b[k] {
                b'{' => d += 1,
                b'}' => {
                    d -= 1;
                    if d == 0 {
                        break;
                    }
                }
                _ => {}
            }
            k += 1;
        }
        let f = out.entry(name.to_string()).or_default();
        f.params.push_str(params);
        f.body.push_str(&src[brace..k.min(src.len())]);
        f.body.push('\n');
        f.defs.push(src[brace..k.min(src.len())].to_string());
        // Nested functions are found on their own: continue inside.
        i = brace + 1;
    }
    out
}

/// The names of `fns` called in `text` (identifier then `(`, not after
/// `.` or `:`).
fn calls<'a>(text: &str, fns: &'a BTreeMap<String, Func>) -> BTreeSet<&'a str> {
    let b = text.as_bytes();
    let mut out = BTreeSet::new();
    let mut i = 0;
    while i < b.len() {
        if (b[i].is_ascii_alphabetic() || b[i] == b'_') && !ident(b, i) {
            let s = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            let prev = text[..s].trim_end().as_bytes().last().copied();
            if b.get(i) == Some(&b'(')
                && !matches!(prev, Some(b'.' | b':'))
                && let Some((k, _)) = fns.get_key_value(&text[s..i])
            {
                out.insert(k.as_str());
            }
        } else {
            i += 1;
        }
    }
    out
}

/// Every (root, chain to a function that names `ENGINE`) of `src`.
fn violations(src: &str, guard_holders: &[&str]) -> Vec<String> {
    let src = strip(src);
    let fns = functions(&src);
    let locks: BTreeSet<&str> = fns
        .iter()
        .filter(|(_, f)| f.body.contains("ENGINE"))
        .map(|(n, _)| n.as_str())
        .collect();
    let mut roots: Vec<(String, BTreeSet<&str>)> = Vec::new();
    for (n, f) in &fns {
        if n.starts_with("log_") || f.params.contains("EngineState") {
            roots.push((n.clone(), calls(&f.body, &fns)));
        }
    }
    for h in guard_holders {
        let f = fns
            .get(*h)
            .unwrap_or_else(|| panic!("guard holder {h} not found"));
        let mut any = false;
        for d in &f.defs {
            if let Some(at) = d.find("ENGINE") {
                any = true;
                roots.push((format!("{h} (after its guard)"), calls(&d[at..], &fns)));
            }
        }
        assert!(any, "{h}: no ENGINE");
    }
    let mut bad = Vec::new();
    for (root, first) in roots {
        let mut from: BTreeMap<&str, &str> = BTreeMap::new();
        let mut q: VecDeque<&str> = VecDeque::new();
        for c in first {
            from.insert(c, "");
            q.push_back(c);
        }
        while let Some(x) = q.pop_front() {
            if locks.contains(x) {
                let mut chain = vec![x];
                let mut y = x;
                while let Some(p) = from.get(y).filter(|p| !p.is_empty()) {
                    chain.push(p);
                    y = p;
                }
                chain.reverse();
                bad.push(format!("{root} -> {}", chain.join(" -> ")));
                continue;
            }
            for c in calls(&fns[x].body, &fns) {
                if !from.contains_key(c) {
                    from.insert(c, x);
                    q.push_back(c);
                }
            }
        }
    }
    bad
}

const HOLDERS: [&str; 4] = [
    "main_thread_tick",
    "penalty_writer_tick",
    "install_stopline_nudge",
    "install_speed_mod",
];

#[test]
fn nothing_reached_with_the_engine_guard_locks_it_again() {
    let src = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/runtime.rs"))
        .expect("src/runtime.rs");
    let stripped = strip(&src);
    let fns = functions(&stripped);
    // The scan sees the paths of the hang.
    for name in [
        "log_feature_hours",
        "log_kill_stats",
        "log_micro_lines",
        "log_micro_hour",
        "log_micro_stats",
        "log_history_lines",
        "log_delay_hour",
        "log_delay_stats",
        "log_delay_flow_lines",
        "log_late_hour",
        "log_lookahead_lines",
        "log_lookahead_hour",
        "log_lookahead_stats",
        "car_step_hourly",
        "micro_requested",
    ] {
        assert!(fns.contains_key(name), "{name} not found by the scan");
    }
    assert!(
        calls(&fns["car_step_hourly"].body, &fns).contains("log_feature_hours"),
        "the hourly lines go through log_feature_hours"
    );
    assert!(
        calls(&fns["main_thread_tick"].body, &fns).contains("log_kill_stats"),
        "the kill-switch lines go through log_kill_stats"
    );
    // §36.50: the history lines are on both paths.
    assert!(calls(&fns["log_micro_hour"].body, &fns).contains("log_history_lines"));
    assert!(calls(&fns["log_micro_stats"].body, &fns).contains("log_history_lines"));
    // §36.46 C: the look-ahead lines are on both paths.
    assert!(calls(&fns["log_feature_hours"].body, &fns).contains("log_lookahead_hour"));
    assert!(calls(&fns["log_kill_stats"].body, &fns).contains("log_lookahead_stats"));
    let bad = violations(&src, &HOLDERS);
    assert!(
        bad.is_empty(),
        "reached with the ENGINE guard held, these lock ENGINE again:\n{}",
        bad.join("\n")
    );
}

/// The scan catches the shape of the hang (and ignores comments and
/// strings that name `ENGINE`).
#[test]
fn the_scan_catches_a_relock() {
    let hang = r#"
        static ENGINE: Mutex<Option<EngineState>> = Mutex::new(None);
        fn micro_requested() -> u32 { ENGINE.lock().map(|_| 1).unwrap_or(0) }
        fn log_micro_lines(s: u32) { let hz = micro_requested(); let _ = (s, hz); }
        fn log_micro_hour(st: &mut EngineState) { log_micro_lines(1); }
        fn main_thread_tick() { let g = ENGINE.try_lock(); log_x(); }
        fn log_x() { rlog!("ENGINE locked ( fine )"); }
    "#;
    let bad = violations(hang, &["main_thread_tick"]);
    assert!(
        bad.iter()
            .any(|b| b == "log_micro_hour -> log_micro_lines -> micro_requested"),
        "{bad:?}"
    );
    assert!(
        bad.iter()
            .any(|b| b == "log_micro_lines -> micro_requested")
    );
    assert_eq!(bad.len(), 2, "{bad:?}");
    let fixed = hang.replace("let hz = micro_requested();", "let hz = HZ.load();");
    assert!(violations(&fixed, &["main_thread_tick"]).is_empty());
    // A method of another type with a runtime fn's name is not a call.
    let method = r#"
        fn micro_requested() -> u32 { ENGINE.lock().map(|_| 1).unwrap_or(0) }
        fn log_y(st: &EngineState) { st.micro_requested(); x::micro_requested(); }
    "#;
    assert!(violations(method, &[]).is_empty());
}
