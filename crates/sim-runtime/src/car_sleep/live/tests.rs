//! x86 round trips of the sleep stubs (§36.40; Windows only, not executed
//! on the Mac). One test owns the live statics.
//!
//! A naked harness copies a 192-byte stack image (the arguments, then for
//! H4 / H3 the caller's frame) below its own frame, loads markers into
//! `ebx`, `esi`, `edi`, `ebp`, `ecx` / `eax` from the probe and calls the
//! stub. A normal return records the registers and the stack change; the
//! resume paths land in [`land`] (the test's `0x735ce1` / `0x734e35`),
//! which records the same and `resumed = 1`.

use core::sync::atomic::{AtomicU32, Ordering};

use super::super::{
    A_FLAGS, A_LANE, A_LEADER, A_PATH_BEGIN, A_PATH_END, A_T180, A_T184, A_TRY, Cell, E_TIDX,
    ENTRY_BYTES, MARKER, MUST_SET, NODE_AGENT, PIECE, R_SLEPT_A, R_SLEPT_C, REC_LIMIT, REC_STAMP,
    REC_STRIDE, RECOBJ_ARRAY, RECS, S_DIR, S_ENTRY, S_LANES, S_LINK, S_REC, S_SLOT, S3_ENTRY,
    SLEEP_A, SLEEP_C, SLEEP_PRE, V_BUCKETS, V_COUNT, V_H, V_MAP, V_RECOBJ,
};
use super::{
    CELLS_LIVE, FOLLOW_RESUME, HORIZON_ORIG, INT_ORIG, INTENTS_ORIG, LANE_RESUME, LOOKUP_ORIG,
    RESERVE_FN, SIGNAL_FN, WALK_ORIG,
};

#[repr(C)]
#[derive(Clone, Copy)]
struct Probe {
    stub: u32,        // 0
    ecx: u32,         // 4
    eax_in: u32,      // 8
    eax: u32,         // 12
    ebx: u32,         // 16
    esi: u32,         // 20
    edi: u32,         // 24
    ebp: u32,         // 28
    delta: u32,       // 32
    resumed: u32,     // 36
    frame: [u32; 48], // 40
}

const EBX: u32 = 0x0B0B_0B0B;
const ESI: u32 = 0x0515_1515;
const EDI: u32 = 0x0D1D_1D1D;
const EBP: u32 = 0x0EBE_BEBE;
const EAX_IN: u32 = 0x00EA_A5ED;
static PP: AtomicU32 = AtomicU32::new(0);
static SP0: AtomicU32 = AtomicU32::new(0);

/// The harness (see the module comment).
#[unsafe(naked)]
unsafe extern "C" fn probe(_p: *mut Probe) {
    core::arch::naked_asm!(
        "push ebp",
        "push ebx",
        "push esi",
        "push edi",
        "mov edx, dword ptr [esp + 20]",
        "mov dword ptr [{pp}], edx",
        "mov dword ptr [{sp0}], esp",
        "sub esp, 192",
        "xor eax, eax",
        "2:",
        "mov ebx, dword ptr [edx + 40 + eax*4]",
        "mov dword ptr [esp + eax*4], ebx",
        "inc eax",
        "cmp eax, 48",
        "jb 2b",
        "mov ecx, dword ptr [edx + 4]",
        "mov eax, dword ptr [edx + 8]",
        "mov ebx, {ebx}",
        "mov esi, {esi}",
        "mov edi, {edi}",
        "mov ebp, {ebp}",
        "call dword ptr [edx]",
        "mov edx, dword ptr [{pp}]",
        "mov dword ptr [edx + 36], 0",
        "mov dword ptr [edx + 12], eax",
        "mov dword ptr [edx + 16], ebx",
        "mov dword ptr [edx + 20], esi",
        "mov dword ptr [edx + 24], edi",
        "mov dword ptr [edx + 28], ebp",
        "mov ecx, esp",
        "sub ecx, dword ptr [{sp0}]",
        "mov dword ptr [edx + 32], ecx",
        "mov esp, dword ptr [{sp0}]",
        "pop edi",
        "pop esi",
        "pop ebx",
        "pop ebp",
        "ret",
        pp = sym PP,
        sp0 = sym SP0,
        ebx = const EBX,
        esi = const ESI,
        edi = const EDI,
        ebp = const EBP,
    )
}

/// The test's resume point (`0x735ce1` / `0x734e35`).
#[unsafe(naked)]
unsafe extern "C" fn land() {
    core::arch::naked_asm!(
        "mov edx, dword ptr [{pp}]",
        "mov dword ptr [edx + 36], 1",
        "mov dword ptr [edx + 12], eax",
        "mov dword ptr [edx + 16], ebx",
        "mov dword ptr [edx + 20], esi",
        "mov dword ptr [edx + 24], edi",
        "mov dword ptr [edx + 28], ebp",
        "mov ecx, esp",
        "sub ecx, dword ptr [{sp0}]",
        "mov dword ptr [edx + 32], ecx",
        "mov esp, dword ptr [{sp0}]",
        "pop edi",
        "pop esi",
        "pop ebx",
        "pop ebp",
        "ret",
        pp = sym PP,
        sp0 = sym SP0,
    )
}

/// The fake world in real memory.
#[repr(C, align(16))]
struct World {
    veh: [u32; 0x300 / 4],
    recobj: [u32; 8],
    recs: [u32; (REC_STRIDE as usize / 4) * 4],
    buckets: [u32; 5],
    nodes: [[u32; 0x400 / 4]; 3],
    vec: [u32; 2],
    entries: [[u32; 5]; 2],
}

static LOOKUPS: AtomicU32 = AtomicU32::new(0);
static LAST_MAP: AtomicU32 = AtomicU32::new(0);
static ORIGS: [AtomicU32; 4] = [const { AtomicU32::new(0) }; 4];
static RESERVES: AtomicU32 = AtomicU32::new(0);
static SIGNALS: AtomicU32 = AtomicU32::new(0);
static WORLD: AtomicU32 = AtomicU32::new(0);
const FAKE_EAX: u32 = 0x600D_F00D;

fn w() -> &'static mut World {
    // SAFETY: the test's own boxed world, alive for the whole test.
    unsafe { &mut *(WORLD.load(Ordering::SeqCst) as usize as *mut World) }
}
fn addr<T>(x: &T) -> u32 {
    core::ptr::from_ref(x) as usize as u32
}
fn agent(i: usize) -> u32 {
    addr(&w().nodes[i]) + NODE_AGENT
}
fn ag(i: usize, off: u32) -> &'static mut u32 {
    &mut w().nodes[i][((off + NODE_AGENT) / 4) as usize]
}

unsafe extern "thiscall" fn fake_lookup(map: u32, key: *const u32) -> u32 {
    LOOKUPS.fetch_add(1, Ordering::SeqCst);
    LAST_MAP.store(map, Ordering::SeqCst);
    // SAFETY: the stub passes the caller's argument, an entry's transIdx.
    let t = unsafe { key.read() };
    agent(t as usize - 1)
}
unsafe extern "thiscall" fn fake3(_veh: u32, _e: u32, l: u32, _d: u32) -> u32 {
    ORIGS[l as usize % 4].fetch_add(1, Ordering::SeqCst);
    FAKE_EAX
}
unsafe extern "thiscall" fn fake_integrate(veh: u32, _r: u32, _l: u32, _d: u32, vec: u32) -> u32 {
    assert_eq!(veh, addr(&w().veh));
    ORIGS[3].fetch_add(1, Ordering::SeqCst);
    assert_eq!(vec, addr(&w().vec));
    for e in &mut w().entries {
        // C skips an entry whose `+4` differs from `+0` (the marker).
        if e[0] == e[1] {
            e[1] = (f32::from_bits(e[0]) + 1.0).to_bits();
        }
    }
    FAKE_EAX
}
unsafe extern "thiscall" fn fake_signal(_veh: u32, _a: u32) {
    SIGNALS.fetch_add(1, Ordering::SeqCst);
}
unsafe extern "thiscall" fn fake_reserve(
    _v: u32,
    _a: u32,
    _r: u32,
    _e: u32,
    _l: u32,
    _d: u32,
) -> u32 {
    RESERVES.fetch_add(1, Ordering::SeqCst);
    0xFFFF_FF00
}

fn call(stub: u32, ecx: u32, frame: &[u32]) -> Probe {
    let mut p = Probe {
        stub,
        ecx,
        eax_in: EAX_IN,
        eax: 0,
        ebx: 0,
        esi: 0,
        edi: 0,
        ebp: 0,
        delta: 0,
        resumed: 9,
        frame: [0; 48],
    };
    p.frame[..frame.len()].copy_from_slice(frame);
    // SAFETY: the stubs are entered with a well-formed frame; their
    // originals are the fakes above.
    unsafe { probe(&raw mut p) };
    p
}

fn kept(p: &Probe) {
    assert_eq!((p.ebx, p.edi, p.ebp), (EBX, EDI, EBP));
}

/// A's frame at `0x7353f6` for entry `i` (`[S + 4 + 4k] = frame[k]`).
fn a_frame(i: usize) -> [u32; 48] {
    let mut f = [0u32; 48];
    let s = |off: u32| (off / 4 - 1) as usize;
    let e = addr(&w().entries[i]);
    f[0] = e + E_TIDX;
    f[s(S_ENTRY)] = e;
    f[s(S_REC)] = addr(&w().recs) + (i as u32 + 1) * REC_STRIDE;
    f[s(S_LINK)] = 0;
    f[s(S_DIR)] = 0;
    f[s(S_LANES)] = 1;
    // Lane 0's slot: car 1 (the head) ahead of car 2.
    f[s(S_SLOT)] = agent(0);
    f[s(S_SLOT) + 1] = 1;
    f[s(S_SLOT) + 2] = w().entries[0][0];
    f
}

pub(crate) fn round_trip() {
    let world = Box::new(World {
        veh: [0; 0x300 / 4],
        recobj: [0; 8],
        recs: [0; (REC_STRIDE as usize / 4) * 4],
        buckets: [0; 5],
        nodes: [[0; 0x400 / 4]; 3],
        vec: [0; 2],
        entries: [[0; 5]; 2],
    });
    WORLD.store(Box::into_raw(world) as usize as u32, Ordering::SeqCst);
    let veh = addr(&w().veh);
    let map = veh + V_MAP;
    w().veh[(V_RECOBJ / 4) as usize] = addr(&w().recobj);
    w().recobj[(RECOBJ_ARRAY / 4) as usize] = addr(&w().recs);
    w().veh[(V_BUCKETS / 4) as usize] = addr(&w().buckets);
    w().veh[(V_COUNT / 4) as usize] = 4;
    w().veh[(V_H / 4) as usize] = 0.011f32.to_bits();
    for i in 0..2usize {
        let t = i as u32 + 1;
        w().entries[i] = [(100.0 - 6.0 * i as f32).to_bits(), 0, 0, 0, t];
        w().entries[i][1] = w().entries[i][0];
        w().nodes[i][0] = t;
        w().buckets[t as usize] = addr(&w().nodes[i]);
        *ag(i, A_FLAGS) = if i == 0 {
            1 | 1 << 7
        } else {
            MUST_SET | 0x4000
        };
        *ag(i, A_PATH_BEGIN) = 0x10;
        *ag(i, A_PATH_END) = 0x20;
        *ag(i, A_T180) = 5.0f32.to_bits();
        *ag(i, A_LEADER) = if i == 0 { u32::MAX } else { 1 };
        let r = (t * REC_STRIDE / 4) as usize;
        w().recs[r + (REC_LIMIT / 4) as usize] = 1e9f32.to_bits();
        w().recs[r + (REC_STAMP / 4) as usize] = 0x70 + t;
    }
    let _ = (A_LANE, A_TRY);
    w().vec = [addr(&w().entries), addr(&w().entries) + 2 * ENTRY_BYTES];
    let fl: unsafe extern "thiscall" fn(u32, *const u32) -> u32 = fake_lookup;
    let f3: unsafe extern "thiscall" fn(u32, u32, u32, u32) -> u32 = fake3;
    let fi: unsafe extern "thiscall" fn(u32, u32, u32, u32, u32) -> u32 = fake_integrate;
    let fs: unsafe extern "thiscall" fn(u32, u32) = fake_signal;
    let fr: unsafe extern "thiscall" fn(u32, u32, u32, u32, u32, u32) -> u32 = fake_reserve;
    let la: unsafe extern "C" fn() = land;
    LOOKUP_ORIG.store(fl as usize as u32, Ordering::SeqCst);
    INT_ORIG.store(fi as usize as u32, Ordering::SeqCst);
    for o in [&HORIZON_ORIG, &INTENTS_ORIG, &WALK_ORIG] {
        o.store(f3 as usize as u32, Ordering::SeqCst);
    }
    SIGNAL_FN.store(fs as usize as u32, Ordering::SeqCst);
    RESERVE_FN.store(fr as usize as u32, Ordering::SeqCst);
    FOLLOW_RESUME.store(la as usize as u32, Ordering::SeqCst);
    LANE_RESUME.store(la as usize as u32, Ordering::SeqCst);
    let [h4, h3, h1a, h1b, h2, h5] = super::stubs();
    super::super::bind(SLEEP_C | SLEEP_A | SLEEP_PRE);

    // Outside a frame: every stub is a tail jump to its original.
    let p = call(h4, map, &a_frame(1));
    assert_eq!(
        (p.eax, p.resumed, p.delta),
        (agent(1), 0, (-192i32 + 4) as u32)
    );
    assert_eq!((p.esi, LAST_MAP.load(Ordering::SeqCst)), (ESI, map));
    kept(&p);
    let e1 = addr(&w().entries[1]);
    let p = call(h1a, veh, &[e1, 2, 0]);
    assert_eq!((p.eax, p.delta), (FAKE_EAX, (-192i32 + 12) as u32));
    // The pass-through reached the fake original of link 2 once; clear it
    // so the piece-1 count below starts from zero.
    assert_eq!(ORIGS[2].swap(0, Ordering::SeqCst), 1);
    let p = call(h5, veh, &[0x11, 3, 0, addr(&w().vec)]);
    assert_eq!((p.eax, p.delta), (FAKE_EAX, (-192i32 + 16) as u32));
    assert_eq!(ORIGS[3].swap(0, Ordering::SeqCst), 1);
    for e in &mut w().entries {
        e[1] = e[0];
    }

    // A frame of three pieces. Piece 1: everyone runs.
    super::frame_begin(veh, true);
    let piece = |n: u32| -> (Probe, Probe, Probe) {
        super::piece_begin(true);
        assert_eq!(PIECE.now().piece, n);
        // The pre-pass of car 2 (H1a, H1b, H2), then H3 with the lane
        // pass's frame: `[S' + 4]` = arg, `[S' + 0x84]` = the entry.
        let pa = call(h1a, veh, &[e1, 2, 0]);
        let pb = call(h1b, veh, &[e1, 2, 0]);
        let pc = call(h2, veh, &[e1, 2, 0]);
        for p in [&pa, &pb, &pc] {
            kept(p);
            assert_eq!(p.esi, ESI);
            assert_eq!(p.delta, (-192i32 + 12) as u32);
        }
        let mut lf = [0u32; 48];
        lf[0] = e1 + E_TIDX;
        lf[(S3_ENTRY / 4 - 1) as usize] = e1;
        let p3 = call(h3, map, &lf);
        kept(&p3);
        assert_eq!(p3.eax, agent(1));
        assert_eq!(p3.delta, (-192i32 + 4) as u32);
        // Car-following of cars 1 and 2.
        let mut f0 = a_frame(0);
        f0[(S_SLOT / 4 - 1) as usize] = 0;
        f0[(S_SLOT / 4) as usize] = u32::MAX;
        let p0 = call(h4, map, &f0);
        assert_eq!((p0.eax, p0.resumed, p0.esi), (agent(0), 0, ESI));
        let p4 = call(h4, map, &a_frame(1));
        kept(&p4);
        assert_eq!(p4.eax, agent(1));
        assert_eq!(p4.delta, (-192i32 + 4) as u32);
        // The integrator, then pose / commit.
        let p5 = call(h5, veh, &[0x11, 3, 0, addr(&w().vec)]);
        kept(&p5);
        assert_eq!((p5.eax, p5.esi), (FAKE_EAX, ESI));
        assert_eq!(p5.delta, (-192i32 + 16) as u32);
        (pa, p3, p4)
    };
    // Piece 1: nothing sleeps; the fake integrator steps both cars, and
    // the commit is skipped so the cars stand (`+4 = +0` again).
    let (_, _, p4) = piece(1);
    assert_eq!(p4.resumed, 0);
    for e in &mut w().entries {
        e[1] = e[0];
    }
    let n = ORIGS[2].swap(0, Ordering::SeqCst);
    assert_eq!(n, 3, "H1a, H1b, H2 of car 2 ran (link 2)");
    // Piece 2: car 2 sleeps at H4 (resume with esi = A) and at H5 (made
    // up, marked, restored: the fake skipped it).
    let t184 = *ag(1, A_T184);
    let (_, _, p4) = piece(2);
    assert_eq!((p4.resumed, p4.esi), (1, agent(1)));
    assert_eq!(RESERVES.swap(0, Ordering::SeqCst), 1);
    assert_eq!(SIGNALS.swap(0, Ordering::SeqCst), 0);
    assert_eq!(w().entries[1][1], w().entries[1][0]);
    assert_ne!(w().entries[1][1], MARKER);
    assert_eq!(*ag(1, A_T184), (0.011f32 + f32::from_bits(t184)).to_bits());
    let rec = RECS.get(2).unwrap();
    assert_eq!(rec.get(R_SLEPT_A), PIECE.now().serial);
    assert_eq!(rec.get(R_SLEPT_C), PIECE.now().serial);
    assert_eq!(
        ORIGS[2].swap(0, Ordering::SeqCst),
        3,
        "piece 2: the pre-pass still runs"
    );
    for e in &mut w().entries {
        e[1] = e[0];
    }
    // Piece 3: the pre-pass of car 2 returns at once (H1a, H1b, H2 `ret
    // 0xc`; H3 resumes into the slot update with esi = A).
    let (pa, p3, p4) = piece(3);
    assert_eq!(ORIGS[2].swap(0, Ordering::SeqCst), 0);
    assert_eq!(
        (pa.eax != FAKE_EAX, p3.resumed, p3.esi),
        (true, 1, agent(1))
    );
    assert_eq!(p4.resumed, 1);
    super::end_frame();
    let s = super::super::STATS.snapshot();
    assert_eq!(s.frames, 1);
    assert_eq!(s.get(Cell::H4Asleep), 2);
    assert_eq!(s.get(Cell::CSkip), 2);
    assert_eq!(s.get(Cell::Restored), 2);
    assert_eq!(s.get(Cell::H1aSkip), 1);
    assert_eq!(s.get(Cell::H3Skip), 1);
    assert_eq!(s.get(Cell::MarkerLost), 0);
    // Another vehicle: everything runs.
    super::frame_begin(veh, true);
    super::piece_begin(true);
    let p = call(h1a, veh + 8, &[e1, 2, 0]);
    assert_eq!(p.eax, FAKE_EAX);
    super::end_frame();
    let _ = CELLS_LIVE.take();
    super::super::unbind();
    // SAFETY: the world boxed above, no longer used.
    drop(unsafe { Box::from_raw(WORLD.swap(0, Ordering::SeqCst) as usize as *mut World) });
}

#[test]
fn sleep_stubs_round_trip() {
    round_trip();
}
