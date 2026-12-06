use super::*;

fn env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
    let pairs: Vec<(String, String)> = pairs
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect();
    move |k| pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
}

#[test]
fn parse() {
    assert_eq!(LateConfig::from_env(env(&[])).unwrap(), LateConfig::OFF);
    for (v, mode) in [
        ("off", LateMode::Off),
        ("count", LateMode::Count),
        (" box ", LateMode::Box),
        ("BOX", LateMode::Box),
    ] {
        let c = LateConfig::from_env(env(&[(LATE_ADMISSION_ENV, v)])).unwrap();
        assert_eq!(c.mode, mode, "{v}");
    }
    assert!(
        !LateConfig {
            mode: LateMode::Count
        }
        .changes_game()
    );
    assert!(
        LateConfig {
            mode: LateMode::Box
        }
        .changes_game()
    );
    for bad in ["1", "on", "", "exit"] {
        let e = LateConfig::from_env(env(&[(LATE_ADMISSION_ENV, bad)])).unwrap_err();
        assert_eq!(
            e.to_string(),
            format!("SC13_LATE_ADMISSION={bad:?}: expected off, count or box")
        );
    }
    assert_eq!(
        (
            LateMode::Off.word(),
            LateMode::Count.word(),
            LateMode::Box.word()
        ),
        (MODE_OFF, MODE_COUNT, MODE_BOX)
    );
}

#[test]
fn lines_and_cells() {
    let s = LateSnapshot::all(u64::MAX);
    let l = format!(
        "late_admission hour (game min 1000000 -> 1000060): {}",
        LateLine(&s)
    );
    assert!(l.len() < 1900, "{} bytes", l.len());
    let z = format!("{}", LateLine(&LateSnapshot::default()));
    assert!(
        z.contains("; pre-pass 0x730051 0/0 [0] / 0 / 0 (0);"),
        "{z}"
    );
    assert!(z.ends_with("own-approach cars leaving, kept (they add their length) 0; dry calls 0"));
    for m in [LateMode::Count, LateMode::Box] {
        let l = format!("{}", InstallLine(m));
        assert!(l.starts_with(m.name()) && l.len() < 1900);
    }
    let la = Late::new();
    la.bump_row(1, R_ADMIT);
    la.bump_row(99, R_CALLS);
    assert_eq!(la.get(ROW_CELLS + R_ADMIT), 1);
    assert_eq!(
        la.get((EXIT_ROWS - 1) * ROW_CELLS + R_CALLS),
        1,
        "row clamped"
    );
    let st = LateStats::new();
    st.fold(&la.take());
    let snap = st.snapshot();
    assert_eq!((snap.frames, snap.get(ROW_CELLS + R_ADMIT)), (1, 1));
    assert_eq!(la.get(ROW_CELLS + R_ADMIT), 0);
    assert_eq!(
        snap.delta(&snap),
        LateSnapshot {
            frames: 0,
            ..LateSnapshot::default()
        }
    );
}
