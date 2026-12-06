//! x86 round trip of the §36.19 front ends (Windows only; run from the
//! sequential live test in `runtime`, because the memo statics are
//! process-wide). Every block resets the cells right before it asserts.
//!
//! The find under test is the REAL `0x7232d0` code (all 96 bytes are
//! position-independent) copied into an RWX page, over a fake map with the
//! verified layout. `operator[]`, the erase, the clear and the curve table
//! (with the §36.22 destination index and its hand-written hit path, the
//! `content` index, and the §36.24 `content_big` index with its hit path
//! and its hash text checked against the Rust reference) are fakes that start with the real relocated bytes (and, for the erase
//! and the clear, keep the real instruction at +7), so the 7- and 8-byte
//! trampolines and the clear's `cmp` / `jbe` flags are exercised.

use core::sync::atomic::{AtomicU32, Ordering};

use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

use super::super::{
    AGENT, AGENT_FACTS, AgentCell, CURVE, CURVE_BIG_SETS, CURVE_HASH_MUL, CURVE_HASH_ROT,
    CURVE_HASH_SEED_A, CURVE_HASH_SEED_B, CURVE_IN_WORDS, CURVE_OUT_WORDS, CurveCell, CurveIndex,
    FastMode, IDENT, curve_big_set, curve_dest_set,
};
use super::{
    CLEAR_TRAMP, CURVE_TRAMP, ERASE_TRAMP, FIND_TRAMP, INDEX_TRAMP, bind_kill, current_tid, detours,
};
use crate::hooks::{TRAMPOLINE_LEN, detour_patch_bytes_len, trampoline_bytes_len};
use crate::profiles::{FAST_CLEAR_BYTES, FAST_CURVE_BYTES, FAST_ERASE_BYTES, FAST_FIND_BYTES};

/// One call through [`probe_call`]: inputs and what came back.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Probe {
    stub: u32,      // 0
    nargs: u32,     // 4
    args: [u32; 5], // 8
    ecx_in: u32,    // 28
    eax_in: u32,    // 32
    edx_in: u32,    // 36
    eax: u32,       // 40
    ebx: u32,       // 44
    esi: u32,       // 48
    edi: u32,       // 52
    ebp: u32,       // 56
    esp_delta: u32, // 60
    ecx: u32,       // 64
    edx: u32,       // 68
    xmm7: u32,      // 72
    sw0: u32,       // 76: x87 status word before
    sw1: u32,       // 80: after
    esp_call: u32,  // 84: esp right before the `call`
}

const EBX: u32 = 0x0B0B_0B0B;
const ESI: u32 = 0x0515_1515;
const EDI: u32 = 0x0D1D_1D1D;
const EBP: u32 = 0x0EBE_BEBE;
const XMM7: u32 = 0x7777_7A7A;

static PP: AtomicU32 = AtomicU32::new(0);
static SP0: AtomicU32 = AtomicU32::new(0);
static SP1: AtomicU32 = AtomicU32::new(0);
static TARGET: AtomicU32 = AtomicU32::new(0);

/// A fake call site: pushes `nargs` arguments (`args[0]` nearest the
/// return address), loads markers into `ebx/esi/edi/ebp` and `xmm7`,
/// `eax_in` / `ecx_in` / `edx_in`, calls `stub`, then records every
/// register, `xmm7`, the x87 status word and the stack pointer change.
#[unsafe(naked)]
unsafe extern "C" fn probe_call(_p: *mut Probe) {
    core::arch::naked_asm!(
        "push ebp",
        "push ebx",
        "push esi",
        "push edi",
        "mov edx, dword ptr [esp + 20]",
        "mov dword ptr [{pp}], edx",
        "mov eax, dword ptr [edx]",
        "mov dword ptr [{target}], eax",
        "fnstsw ax",
        "movzx eax, ax",
        "mov dword ptr [edx + 76], eax",
        "mov dword ptr [{sp0}], esp",
        "mov ecx, dword ptr [edx + 4]",
        "2:",
        "test ecx, ecx",
        "jz 3f",
        "push dword ptr [edx + ecx*4 + 4]",
        "dec ecx",
        "jmp 2b",
        "3:",
        "mov eax, {x7}",
        "movd xmm7, eax",
        "mov ebx, {ebx}",
        "mov esi, {esi}",
        "mov edi, {edi}",
        "mov ebp, {ebp}",
        "mov dword ptr [edx + 84], esp",
        "mov eax, dword ptr [edx + 32]",
        "mov ecx, dword ptr [edx + 28]",
        "mov edx, dword ptr [edx + 36]",
        "call dword ptr [{target}]",
        "mov dword ptr [{sp1}], esp",
        "mov esp, dword ptr [{sp0}]",
        "push eax",
        "mov eax, dword ptr [{pp}]",
        "mov dword ptr [eax + 44], ebx",
        "mov dword ptr [eax + 48], esi",
        "mov dword ptr [eax + 52], edi",
        "mov dword ptr [eax + 56], ebp",
        "mov dword ptr [eax + 64], ecx",
        "mov dword ptr [eax + 68], edx",
        "movd ecx, xmm7",
        "mov dword ptr [eax + 72], ecx",
        "pop ecx",
        "mov dword ptr [eax + 40], ecx",
        "mov edx, eax",
        "fnstsw ax",
        "movzx eax, ax",
        "mov dword ptr [edx + 80], eax",
        "mov ecx, dword ptr [{sp1}]",
        "sub ecx, dword ptr [{sp0}]",
        "mov dword ptr [edx + 60], ecx",
        "pop edi",
        "pop esi",
        "pop ebx",
        "pop ebp",
        "ret",
        pp = sym PP,
        sp0 = sym SP0,
        sp1 = sym SP1,
        target = sym TARGET,
        ebx = const EBX,
        esi = const ESI,
        edi = const EDI,
        ebp = const EBP,
        x7 = const XMM7,
    )
}

/// Runs the text of `curve_big_hash_asm!` (the `content_big` hit path's
/// hash) on `bez`; returns its `edi` (the set).
#[unsafe(naked)]
unsafe extern "C" fn big_hash_asm(_bez: *const u32) -> u32 {
    core::arch::naked_asm!(
        "push esi",
        "push edi",
        "mov ecx, dword ptr [esp + 12]",
        curve_big_hash_asm!(),
        "mov eax, edi",
        "pop edi",
        "pop esi",
        "ret",
        h_seed_a = const CURVE_HASH_SEED_A,
        h_seed_b = const CURVE_HASH_SEED_B,
        h_rot = const CURVE_HASH_ROT,
        h_mul = const CURVE_HASH_MUL as i32,
        h_shift = const 32 - CURVE_BIG_SETS.trailing_zeros(),
    )
}

fn probe(stub: u32, ecx: u32, args: &[u32]) -> Probe {
    let mut p = Probe {
        stub,
        nargs: args.len() as u32,
        ecx_in: ecx,
        eax_in: 0x00EA_A5ED,
        edx_in: 0x00ED_ED0E,
        ..Probe::default()
    };
    p.args[..args.len()].copy_from_slice(args);
    // SAFETY: `stub` is a front end under test (or a fake) taking
    // `args.len()` stack arguments it pops itself.
    unsafe { probe_call(&mut p) };
    p
}

/// Stack, callee-saved registers and the x87 stack as on entry.
fn kept(p: &Probe) {
    assert_eq!(p.esp_delta, 0, "callee popped its arguments");
    assert_eq!((p.ebx, p.esi, p.edi, p.ebp), (EBX, ESI, EDI, EBP));
    assert_eq!((p.sw0 >> 11) & 7, (p.sw1 >> 11) & 7, "x87 stack balanced");
}

/// [`kept`], and `xmm7` too (paths whose fakes keep it: the real find,
/// the `operator[]` fake, the curve fake).
fn kept7(p: &Probe) {
    kept(p);
    assert_eq!(p.xmm7, XMM7, "xmm7 kept");
}

// ---------------------------------------------------------------------------
// Fake game functions.

static FIND_ENTRY: AtomicU32 = AtomicU32::new(0);
static INDEX_CALLS: AtomicU32 = AtomicU32::new(0);
static ERASE_CALLS: AtomicU32 = AtomicU32::new(0);
static CLEAR_CALLS: AtomicU32 = AtomicU32::new(0);
static CURVE_CALLS: AtomicU32 = AtomicU32::new(0);
static SALT: AtomicU32 = AtomicU32::new(0);

/// The rest of a fake `operator[]` (after the relocated `mov eax, fs:[0];
/// push -1`): finds through the (detoured) find entry, returns `node + 4`
/// or 0, `ret 4`.
#[unsafe(naked)]
unsafe extern "C" fn fake_index_rest() {
    core::arch::naked_asm!(
        "add esp, 4",
        "sub esp, 8",
        "mov eax, esp",
        "push dword ptr [esp + 12]",
        "push eax",
        "call dword ptr [{find}]",
        "inc dword ptr [{calls}]",
        "mov eax, dword ptr [esp]",
        "add esp, 8",
        "cmp eax, -1",
        "je 2f",
        "add eax, 4",
        "ret 4",
        "2:",
        "xor eax, eax",
        "ret 4",
        find = sym FIND_ENTRY,
        calls = sym INDEX_CALLS,
    )
}

/// The rest of a fake erase (after the real 11 bytes: `push ecx; push
/// ebx; mov ebx, ecx; mov eax, [ebx+0xc]; mov ecx, [esp+0xc]`).
#[unsafe(naked)]
unsafe extern "C" fn fake_erase_rest() {
    core::arch::naked_asm!(
        "push ecx",
        "mov ecx, ebx",
        "call {imp}",
        "pop ebx",
        "add esp, 4",
        "ret 4",
        imp = sym erase_impl,
    )
}

/// Unlinks every node of `*key` (map `+4` buckets, `+8` count, `+0xc`
/// elements; node `+0` key, `+0x1dc` next). Returns the nodes removed.
unsafe extern "thiscall" fn erase_impl(map: u32, key_ptr: u32) -> u32 {
    ERASE_CALLS.fetch_add(1, Ordering::SeqCst);
    // SAFETY: the test's fake map and nodes.
    unsafe {
        let key = rd(key_ptr);
        let buckets = rd(map + 4);
        let count = rd(map + 8);
        let mut link = buckets + 4 * (key % count);
        let mut n = 0;
        loop {
            let node = rd(link);
            if node == 0 {
                break;
            }
            if rd(node) == key {
                wr(link, rd(node + 0x1dc));
                wr(node, 0xDEAD_0000 | key);
                n += 1;
            } else {
                link = node + 0x1dc;
            }
        }
        wr(map + 0xc, rd(map + 0xc) - n);
        n
    }
}

/// The rest of a fake `DoFreeNodes` (after the real `push ebx; xor ebx,
/// ebx; cmp [esp+0xc], ebx; jbe; push ebp`).
#[unsafe(naked)]
unsafe extern "C" fn fake_clear_rest() {
    core::arch::naked_asm!(
        "push dword ptr [esp + 16]",
        "push dword ptr [esp + 16]",
        "call {imp}",
        "pop ebp",
        "pop ebx",
        "ret 8",
        imp = sym clear_impl,
    )
}

unsafe extern "stdcall" fn clear_impl(buckets: u32, count: u32) {
    CLEAR_CALLS.fetch_add(1, Ordering::SeqCst);
    for i in 0..count {
        // SAFETY: the test's fake bucket array.
        unsafe { wr(buckets + 4 * i, 0) };
    }
}

/// The rest of a fake curve table (after the real `sub esp, 0x20; fldz;
/// xorps xmm0, xmm0`): pops the `fldz`, computes an integer function of
/// the 48 bytes, keeps `edx` / `xmm7`, returns `eax = entry_esp - 0xc`,
/// `ecx = bez`, `ret 8`.
#[unsafe(naked)]
unsafe extern "C" fn fake_curve_rest() {
    core::arch::naked_asm!(
        "fstp st(0)",
        "add esp, 0x20",
        "push edx",
        "sub esp, 16",
        "movdqu xmmword ptr [esp], xmm7",
        "push dword ptr [esp + 28]",
        "push dword ptr [esp + 28]",
        "call {imp}",
        "movdqu xmm7, xmmword ptr [esp]",
        "add esp, 16",
        "pop edx",
        "lea eax, [esp - 12]",
        "mov ecx, dword ptr [esp + 4]",
        "ret 8",
        imp = sym curve_impl,
    )
}

fn curve_of(bez: &[u32; CURVE_IN_WORDS], salt: u32) -> [u32; CURVE_OUT_WORDS] {
    let mut acc = 0u32;
    core::array::from_fn(|i| {
        acc = acc.rotate_left(5) ^ bez[i] ^ bez[i + 2];
        acc.wrapping_add(salt)
    })
}

unsafe extern "stdcall" fn curve_impl(bez: u32, out: u32) {
    CURVE_CALLS.fetch_add(1, Ordering::SeqCst);
    let b: [u32; CURVE_IN_WORDS] = core::array::from_fn(|i| {
        // SAFETY: the test's 48-byte input.
        unsafe { rd(bez + 4 * i as u32) }
    });
    for (i, v) in (0u32..).zip(curve_of(&b, SALT.load(Ordering::SeqCst))) {
        // SAFETY: the test's 40-byte output.
        unsafe { wr(out + 4 * i, v) };
    }
}

unsafe fn rd(a: u32) -> u32 {
    // SAFETY: caller.
    unsafe { core::ptr::read_volatile(a as usize as *const u32) }
}

unsafe fn wr(a: u32, v: u32) {
    // SAFETY: caller.
    unsafe { core::ptr::write_volatile(a as usize as *mut u32, v) }
}

fn leak(words: usize) -> u32 {
    Box::leak(vec![0u32; words].into_boxed_slice()).as_mut_ptr() as usize as u32
}

/// A fake map: `{_, buckets, count, elements}`, buckets `count + 1` words
/// (the last the sentinel), nodes of 0x1e0 bytes.
fn fake_map(count: u32) -> u32 {
    let map = leak(8);
    let b = leak(count as usize + 1);
    // SAFETY: just allocated.
    unsafe {
        wr(b + 4 * count, AGENT_FACTS.sentinel);
        wr(map + 4, b);
        wr(map + 8, count);
    }
    map
}

fn add_node(map: u32, key: u32) -> u32 {
    let node = leak(0x1e0 / 4);
    // SAFETY: the test's fake map and a fresh node.
    unsafe {
        let head = rd(map + 4) + 4 * (key % rd(map + 8));
        wr(node, key);
        wr(node + 0x1dc, rd(head));
        wr(head, node);
        wr(map + 0xc, rd(map + 0xc) + 1);
    }
    node
}

fn write_code(at: u32, bytes: &[u8]) {
    // SAFETY: inside the test's RWX page.
    unsafe {
        core::ptr::copy_nonoverlapping(bytes.as_ptr(), at as usize as *mut u8, bytes.len());
        FlushInstructionCache(GetCurrentProcess(), at as usize as _, bytes.len());
    }
}

fn jmp(from: u32, to: u32) -> [u8; 5] {
    let r = to.wrapping_sub(from + 5).to_le_bytes();
    [0xE9, r[0], r[1], r[2], r[3]]
}

/// Detours `entry` (holding `orig` bytes) to `stub`, `len` bytes
/// relocated into a trampoline at `tramp`; publishes the trampoline.
fn detour(entry: u32, orig: [u8; 8], len: usize, stub: u32, tramp: u32, cell: &AtomicU32) {
    let t = trampoline_bytes_len(tramp, entry, orig, len).unwrap();
    write_code(tramp, &t[..TRAMPOLINE_LEN]);
    cell.store(tramp, Ordering::SeqCst);
    write_code(
        entry,
        &detour_patch_bytes_len(entry, stub, orig, len).unwrap(),
    );
}

fn first8(b: &[u8]) -> [u8; 8] {
    let mut o = [0u8; 8];
    o.copy_from_slice(&b[..8]);
    o
}

static TEST_KILL: AtomicU32 = AtomicU32::new(0);

fn a(c: AgentCell) -> u32 {
    AGENT.cell(c)
}

fn reset_cells() {
    let _ = AGENT.take_cells();
    let _ = CURVE.take_cells();
}

pub(crate) fn round_trip() {
    // SAFETY: a fresh private RWX page for the test code.
    let page = unsafe {
        VirtualAlloc(
            core::ptr::null(),
            4096,
            MEM_COMMIT | MEM_RESERVE,
            PAGE_EXECUTE_READWRITE,
        )
    } as usize as u32;
    assert_ne!(page, 0);
    let [find_s, index_s, erase_s, clear_s, curve_s] = detours();
    // The real find; fakes with the real prologues.
    let find = page;
    write_code(find, &FAST_FIND_BYTES);
    let index = page + 0x100;
    write_code(index, &[0x64, 0xA1, 0, 0, 0, 0, 0x6A, 0xFF]);
    write_code(
        index + 8,
        &jmp(index + 8, fake_index_rest as *const () as usize as u32),
    );
    let erase = page + 0x200;
    write_code(erase, &FAST_ERASE_BYTES);
    write_code(
        erase + 11,
        &jmp(erase + 11, fake_erase_rest as *const () as usize as u32),
    );
    let clear = page + 0x280;
    write_code(clear, &FAST_CLEAR_BYTES);
    write_code(
        clear + 10,
        &jmp(clear + 10, fake_clear_rest as *const () as usize as u32),
    );
    write_code(clear + 0x60, &[0x5B, 0xC2, 0x08, 0x00]); // jbe target: pop ebx; ret 8
    let curve = page + 0x300;
    write_code(curve, &FAST_CURVE_BYTES[..8]);
    write_code(
        curve + 8,
        &jmp(curve + 8, fake_curve_rest as *const () as usize as u32),
    );
    FIND_ENTRY.store(find, Ordering::SeqCst);
    let tr = page + 0x800;
    detour(find, first8(&FAST_FIND_BYTES), 8, find_s, tr, &FIND_TRAMP);
    detour(
        index,
        [0x64, 0xA1, 0, 0, 0, 0, 0x6A, 0xFF],
        8,
        index_s,
        tr + 16,
        &INDEX_TRAMP,
    );
    detour(
        erase,
        first8(&FAST_ERASE_BYTES),
        7,
        erase_s,
        tr + 32,
        &ERASE_TRAMP,
    );
    detour(
        clear,
        first8(&FAST_CLEAR_BYTES),
        7,
        clear_s,
        tr + 48,
        &CLEAR_TRAMP,
    );
    detour(
        curve,
        first8(&FAST_CURVE_BYTES),
        8,
        curve_s,
        tr + 64,
        &CURVE_TRAMP,
    );
    // SAFETY: inside the page.
    let b7 = |va: u32| unsafe { *((va + 7) as usize as *const u8) };
    assert_eq!((b7(erase), b7(clear)), (0x8B, 0x76), "byte +7 kept");

    // The car map and another map, both with the verified layout.
    let map = fake_map(7);
    let other = fake_map(7);
    let n3 = add_node(map, 3);
    let n10 = add_node(map, 10); // bucket 3 too, at its head
    let n5 = add_node(map, 5);
    let n6 = add_node(map, 6);
    let o3 = add_node(other, 3);
    let buckets = || unsafe { rd(map + 4) };
    let out = leak(2);
    let key = leak(1);
    let iter = || unsafe { (rd(out), rd(out + 4)) };
    let set_key = |k: u32| unsafe { wr(key, k) };
    let find_call = |m: u32, k: u32| {
        set_key(k);
        // SAFETY: clears the test's iterator.
        unsafe {
            wr(out, 0);
            wr(out + 4, 0);
        }
        probe(find, m, &[out, key])
    };

    bind_kill(&TEST_KILL);
    TEST_KILL.store(0, Ordering::SeqCst);
    IDENT.bind(0x54AB_DF8C);
    IDENT.car_map.store(map, Ordering::SeqCst);
    IDENT.main_tid.store(current_tid(), Ordering::SeqCst);
    AGENT.arm(FastMode::On);
    CURVE.arm(FastMode::On, CurveIndex::Dest);
    AGENT.active.store(FastMode::On as u32, Ordering::SeqCst);

    // -- find, `on`: miss then hit, exactly the original's found state.
    reset_cells();
    let p = find_call(map, 3);
    assert_eq!(p.eax, out, "eax = out");
    assert_eq!(iter(), (n3, buckets() + 12));
    kept7(&p);
    assert_eq!((a(AgentCell::FindMiss), a(AgentCell::FindStored)), (1, 1));
    let p = find_call(map, 3);
    assert_eq!(iter(), (n3, buckets() + 12));
    assert_eq!(
        (p.eax, p.edx, p.ecx),
        (out, n3, buckets() + 12),
        "as the original"
    );
    kept7(&p);
    assert_eq!(a(AgentCell::FindHit), 1);
    // A second key in the same bucket.
    let _ = find_call(map, 10);
    let p = find_call(map, 10);
    assert_eq!((iter(), p.eax), ((n10, buckets() + 12), out));
    assert_eq!(a(AgentCell::FindHit), 2);
    // Not found: the end iterator, never cached.
    for _ in 0..2 {
        let p = find_call(map, 4);
        assert_eq!(iter(), (0xFFFF_FFFF, buckets() + 28));
        assert_eq!(p.eax, out);
        kept7(&p);
    }
    assert_eq!(a(AgentCell::FindNotFound), 2);
    assert_eq!(a(AgentCell::FindHit), 2);

    // -- pass-throughs: range, other map, other thread, inactive, kill.
    reset_cells();
    let p = find_call(map, 20_000);
    assert_eq!((iter().0, p.eax), (0xFFFF_FFFF, out));
    assert_eq!(a(AgentCell::FindRange), 1);
    let p = find_call(other, 3);
    assert_eq!((iter(), p.eax), ((o3, rd_u(other + 4) + 12), out));
    kept7(&p);
    assert_eq!(a(AgentCell::FindOtherMap), 1);
    let t = std::thread::spawn(move || {
        // SAFETY: the test's buffers.
        unsafe {
            wr(key, 5);
            wr(out, 0);
        }
        probe(find, map, &[out, key])
    })
    .join()
    .unwrap();
    assert_eq!((iter().0, t.eax), (n5, out));
    assert_eq!(a(AgentCell::FindThread), 1);
    assert_eq!(a(AgentCell::FindMiss), 0, "nothing cached from that thread");
    AGENT.active.store(0, Ordering::SeqCst);
    let _ = find_call(map, 3);
    AGENT.active.store(FastMode::On as u32, Ordering::SeqCst);
    TEST_KILL.store(4, Ordering::SeqCst);
    let p = find_call(map, 3);
    TEST_KILL.store(0, Ordering::SeqCst);
    assert_eq!((iter().0, p.eax), (n3, out));
    assert_eq!(a(AgentCell::FindInactive), 2);
    assert_eq!(a(AgentCell::FindHit), 0);

    // -- `[node] == key` fails (a key written behind our back): counted,
    // the original answers, the stale entry is dropped.
    reset_cells();
    // SAFETY: the test's node.
    unsafe { wr(n3, 99) };
    let p = find_call(map, 3);
    assert_eq!(
        (iter().0, p.eax),
        (0xFFFF_FFFF, out),
        "the original's answer"
    );
    assert_eq!(a(AgentCell::FindInsane), 1);
    assert_eq!(a(AgentCell::FindMismatch), 1);
    unsafe { wr(n3, 3) };
    let _ = find_call(map, 3);
    assert_eq!(iter().0, n3);
    assert_eq!(a(AgentCell::FindStored), 1);

    // -- `operator[]`, `on`: a hit returns node + 4 without the original;
    // a miss runs it and its find fills the table.
    reset_cells();
    INDEX_CALLS.store(0, Ordering::SeqCst);
    set_key(3);
    let p = probe(index, map, &[key]);
    assert_eq!(p.eax, n3 + 4);
    kept7(&p);
    assert_eq!(
        (INDEX_CALLS.load(Ordering::SeqCst), a(AgentCell::IndexHit)),
        (0, 1)
    );
    set_key(6);
    let p = probe(index, map, &[key]);
    assert_eq!(p.eax, n6 + 4);
    kept7(&p);
    assert_eq!(INDEX_CALLS.load(Ordering::SeqCst), 1);
    assert_eq!((a(AgentCell::IndexMiss), a(AgentCell::FindStored)), (1, 1));
    let p = probe(index, map, &[key]);
    assert_eq!(p.eax, n6 + 4);
    assert_eq!(
        (INDEX_CALLS.load(Ordering::SeqCst), a(AgentCell::IndexHit)),
        // Cumulative since `reset_cells()`: the key-3 hit and this one.
        (1, 2)
    );
    let p = probe(index, other, &[key]);
    assert_eq!(p.eax, 0, "other map: its own (missing) key");
    assert_eq!(a(AgentCell::IndexOtherMap), 1);

    // -- `verify`: the original always runs and is returned; a poisoned
    // entry is a counted mismatch with a record.
    reset_cells();
    AGENT
        .active
        .store(FastMode::Verify as u32, Ordering::SeqCst);
    let p = find_call(map, 3);
    assert_eq!((iter().0, p.eax), (n3, out));
    kept7(&p);
    assert_eq!(a(AgentCell::FindHit), 1);
    let slot = &AGENT.table[5];
    let e = AGENT.epoch.load(Ordering::SeqCst);
    slot.node.store(n6, Ordering::SeqCst);
    slot.bucket.store(buckets() + 20, Ordering::SeqCst);
    slot.epoch.store(e, Ordering::SeqCst);
    let rec0 = AGENT.records_n.load(Ordering::SeqCst);
    let p = find_call(map, 5);
    assert_eq!((iter().0, p.eax), (n5, out), "the original's result");
    assert_eq!(a(AgentCell::FindMismatch), 1);
    assert_eq!(AGENT.records_n.load(Ordering::SeqCst), rec0 + 1);
    INDEX_CALLS.store(0, Ordering::SeqCst);
    set_key(6);
    let p = probe(index, map, &[key]);
    assert_eq!(p.eax, n6 + 4);
    assert_eq!(
        INDEX_CALLS.load(Ordering::SeqCst),
        1,
        "verify runs operator[]"
    );
    assert_eq!(a(AgentCell::IndexHit), 1);
    AGENT.active.store(FastMode::On as u32, Ordering::SeqCst);

    // -- erase (car map, main thread): the original runs with the real
    // relocated 7 bytes, the key's entry goes, registers kept.
    reset_cells();
    ERASE_CALLS.store(0, Ordering::SeqCst);
    let _ = find_call(map, 10);
    assert!(AGENT.probe(10, buckets(), 7).is_some());
    set_key(10);
    let p = probe(erase, map, &[key]);
    assert_eq!((ERASE_CALLS.load(Ordering::SeqCst), p.eax), (1, 1));
    kept(&p);
    assert!(AGENT.probe(10, buckets(), 7).is_none());
    assert!(AGENT.probe(3, buckets(), 7).is_some(), "other keys stay");
    let _ = find_call(map, 10);
    assert_eq!(iter().0, 0xFFFF_FFFF, "no stale hit");
    assert_eq!((a(AgentCell::EraseCalls), a(AgentCell::EraseCar)), (1, 1));
    // Another map: only counted.
    set_key(3);
    let _ = probe(erase, other, &[key]);
    assert_eq!((a(AgentCell::EraseCalls), a(AgentCell::EraseCar)), (2, 1));
    // The car map from another thread: inactive, flushed, poisoned.
    let n10b = add_node(map, 10);
    let _ = find_call(map, 10);
    let t = std::thread::spawn(move || {
        unsafe { wr(key, 10) };
        probe(erase, map, &[key])
    })
    .join()
    .unwrap();
    assert_eq!(t.eax, 1);
    assert_eq!(a(AgentCell::EraseForeign), 1);
    assert_eq!(AGENT.active.load(Ordering::SeqCst), 0);
    assert_eq!(AGENT.poison.load(Ordering::SeqCst), 1);
    assert!(AGENT.probe(3, buckets(), 7).is_none(), "flushed");
    let _ = n10b;
    assert_eq!(AGENT.begin_frame(false), FastMode::On, "next frame flushes");
    assert_eq!(a(AgentCell::PoisonFlush), 1);

    // -- clear: the original runs (the relocated `cmp` feeds the `jbe`),
    // every entry goes, the saved words are forgotten.
    reset_cells();
    CLEAR_CALLS.store(0, Ordering::SeqCst);
    let _ = find_call(map, 3);
    let _ = find_call(map, 3);
    assert_eq!(a(AgentCell::FindHit), 1);
    let p = probe(clear, map, &[buckets(), 0]);
    assert_eq!(
        CLEAR_CALLS.load(Ordering::SeqCst),
        0,
        "count 0: the jbe path"
    );
    kept(&p);
    assert_eq!(a(AgentCell::ClearCar), 1);
    assert_eq!(AGENT.buckets.load(Ordering::SeqCst), 0, "forgotten");
    let _ = find_call(map, 3);
    assert_eq!(a(AgentCell::BucketFlush), 1);
    // By the bucket array alone (ecx not the map).
    let p = probe(clear, 0x1234, &[buckets(), 7]);
    assert_eq!(CLEAR_CALLS.load(Ordering::SeqCst), 1);
    kept(&p);
    assert_eq!(a(AgentCell::ClearCar), 2);
    let _ = find_call(map, 3);
    assert_eq!(iter().0, 0xFFFF_FFFF, "nodes gone, no stale hit");
    assert_eq!(a(AgentCell::ClearCalls), 2);
    let _ = probe(clear, other, &[rd_u(other + 4), 0]);
    assert_eq!((a(AgentCell::ClearCalls), a(AgentCell::ClearCar)), (3, 2));

    // -- the curve table.
    let bez = leak(CURVE_IN_WORDS);
    let tbl = leak(CURVE_OUT_WORDS + 4);
    let input: [u32; CURVE_IN_WORDS] = core::array::from_fn(|i| 0x3F80_0000 + 0x1111 * i as u32);
    for (i, v) in (0u32..).zip(input) {
        unsafe { wr(bez + 4 * i, v) };
    }
    let out_tbl = || -> [u32; CURVE_OUT_WORDS] {
        core::array::from_fn(|i| unsafe { rd(tbl + 4 * i as u32) })
    };
    let clear_tbl = || {
        for i in 0..CURVE_OUT_WORDS as u32 {
            unsafe { wr(tbl + 4 * i, 0) };
        }
    };
    let ret_ok = |p: &Probe| {
        assert_eq!(p.eax, p.esp_call - 4 - 0xc, "eax = entry esp - 0xc");
        assert_eq!(p.ecx, bez, "ecx = bez");
        assert_eq!(p.edx, p.edx_in, "edx kept");
        kept7(p);
    };
    CURVE.active.store(FastMode::On as u32, Ordering::SeqCst);
    reset_cells();
    CURVE_CALLS.store(0, Ordering::SeqCst);
    SALT.store(0, Ordering::SeqCst);
    clear_tbl();
    let p = probe(curve, 0x0C0C_0C0C, &[bez, tbl]);
    assert_eq!(out_tbl(), curve_of(&input, 0));
    assert_eq!(CURVE_CALLS.load(Ordering::SeqCst), 1);
    ret_ok(&p);
    // The pass-through fake returns the same registers.
    clear_tbl();
    let p = probe(curve, 0x0C0C_0C0C, &[bez, tbl]);
    assert_eq!(out_tbl(), curve_of(&input, 0), "hit");
    assert_eq!(CURVE_CALLS.load(Ordering::SeqCst), 1, "original not run");
    ret_ok(&p);
    assert_eq!(
        (CURVE.cell(CurveCell::Miss), CURVE.cell(CurveCell::Hit)),
        (1, 1)
    );
    // Verify: the original runs; a changed result is a mismatch and the
    // game gets the original's bytes.
    CURVE
        .active
        .store(FastMode::Verify as u32, Ordering::SeqCst);
    SALT.store(5, Ordering::SeqCst);
    let p = probe(curve, 0, &[bez, tbl]);
    assert_eq!(out_tbl(), curve_of(&input, 5));
    assert_eq!(CURVE_CALLS.load(Ordering::SeqCst), 2);
    ret_ok(&p);
    assert_eq!(CURVE.cell(CurveCell::Mismatch), 1);
    assert_eq!(CURVE.cell(CurveCell::X87Moved), 0, "balanced");
    assert!(CURVE.record_at(0).is_some());
    let _ = probe(curve, 0, &[bez, tbl]);
    assert_eq!(
        CURVE.cell(CurveCell::Hit),
        2,
        "the original's bytes were stored"
    );
    CURVE.active.store(FastMode::On as u32, Ordering::SeqCst);
    // Overlap, other thread, inactive, kill: the original runs.
    reset_cells();
    let p = probe(curve, 0, &[bez, bez + 8]);
    assert_eq!(CURVE.cell(CurveCell::Overlap), 1);
    // One more than the `on`-mode calls alone: the verify re-probe above
    // also ran the original (verify always does).
    assert_eq!(CURVE_CALLS.load(Ordering::SeqCst), 4);
    assert_eq!(p.esp_delta, 0);
    for (i, v) in (0u32..).zip(input) {
        unsafe { wr(bez + 4 * i, v) };
    }
    let t = std::thread::spawn(move || probe(curve, 0, &[bez, tbl]))
        .join()
        .unwrap();
    assert_eq!(t.eax, t.esp_call - 4 - 0xc, "the fake's own eax");
    assert_eq!(CURVE.cell(CurveCell::Thread), 1);
    TEST_KILL.store(4, Ordering::SeqCst);
    let _ = probe(curve, 0, &[bez, tbl]);
    TEST_KILL.store(0, Ordering::SeqCst);
    CURVE.active.store(0, Ordering::SeqCst);
    let _ = probe(curve, 0, &[bez, tbl]);
    assert_eq!(CURVE.cell(CurveCell::Inactive), 2);
    assert_eq!(CURVE_CALLS.load(Ordering::SeqCst), 7);
    // An MXCSR control-bit change flushes the cache.
    CURVE.active.store(FastMode::On as u32, Ordering::SeqCst);
    let (mx, _) = crate::hooks::read_fp_env();
    crate::hooks::write_fp_env(mx ^ 0x8000, crate::hooks::read_fp_env().1);
    let _ = probe(curve, 0, &[bez, tbl]);
    crate::hooks::write_fp_env(mx, crate::hooks::read_fp_env().1);
    assert_eq!(
        CURVE_CALLS.load(Ordering::SeqCst),
        8,
        "miss after the flush"
    );
    assert!(CURVE.cell(CurveCell::MxcsrFlush) >= 1);

    // -- §36.22, the destination index and its hand-written hit path.
    // Every block re-arms (empty table, replacement pointers 0, MXCSR
    // not yet recorded: the first call of a block always goes to the Rust
    // body, which records the MXCSR without counting a flush) and resets
    // the cells right before its asserts; the original's calls are
    // asserted as deltas from a value read right after the reset.
    let curve_k = |i: u32| -> [u32; CURVE_IN_WORDS] {
        let mut k = input;
        k[0] ^= i << 8; // curve `i`; curve 0 is `input`
        k
    };
    let read_at = |t: u32| -> [u32; CURVE_OUT_WORDS] {
        core::array::from_fn(|i| unsafe { rd(t + 4 * i as u32) })
    };
    // One call of curve `i` into the table at `t`: the original's bytes
    // and its return state (eax, ecx = bez, edx, xmm7, callee-saved, stack,
    // x87).
    let call = |i: u32, t: u32| {
        let k = curve_k(i);
        for (j, v) in (0u32..).zip(k) {
            unsafe { wr(bez + 4 * j, v) };
        }
        for j in 0..CURVE_OUT_WORDS as u32 {
            unsafe { wr(t + 4 * j, 0) };
        }
        let p = probe(curve, 0, &[bez, t]);
        assert_eq!(read_at(t), curve_of(&k, 0), "curve {i} at {t:#x}");
        ret_ok(&p);
    };
    let calls = || CURVE_CALLS.load(Ordering::SeqCst);
    let cc = |c: CurveCell| CURVE.cell(c);
    let way_of = |i: u32, t: u32| CURVE.peek(&curve_k(i), t).map(|h| h.way);
    let set = curve_dest_set(tbl);
    let ptr = || CURVE.victim[set].load(Ordering::SeqCst);
    // A second table, in another set.
    let tbl2 = {
        let base = leak(64);
        (0..6)
            .map(|j| base + 0x28 * j)
            .find(|&t| curve_dest_set(t) != set)
            .expect("a table address in another set")
    };
    SALT.store(0, Ordering::SeqCst);

    // Same 48 bytes through two tables: two independent entries, both
    // answered exactly by the hit path.
    CURVE.arm(FastMode::On, CurveIndex::Dest);
    CURVE.active.store(FastMode::On as u32, Ordering::SeqCst);
    reset_cells();
    let c0 = calls();
    call(0, tbl); // body (MXCSR recorded), miss, original 1, stored
    call(0, tbl2); // hit path: tbl2's set is empty -> body, miss, original 2
    assert_eq!(calls() - c0, 2);
    assert_eq!(
        (
            cc(CurveCell::Miss),
            cc(CurveCell::Stored),
            cc(CurveCell::Hit)
        ),
        (2, 2, 0)
    );
    call(0, tbl); // hit path, way 0
    call(0, tbl2); // hit path, way 0
    assert_eq!(calls() - c0, 2, "answered without the original");
    assert_eq!(
        (
            cc(CurveCell::Hit),
            cc(CurveCell::HitWay0),
            cc(CurveCell::Miss),
            cc(CurveCell::Evict),
            cc(CurveCell::MxcsrFlush)
        ),
        (2, 2, 2, 0, 0)
    );
    assert_eq!((way_of(0, tbl), way_of(0, tbl2)), (Some(0), Some(0)));

    // Four curves of one table fill ways 0..3; all four hit, one per way.
    CURVE.arm(FastMode::On, CurveIndex::Dest);
    CURVE.active.store(FastMode::On as u32, Ordering::SeqCst);
    reset_cells();
    let c0 = calls();
    for i in 0..4 {
        call(i, tbl); // misses: originals 1..4, stored in way i
    }
    assert_eq!(calls() - c0, 4);
    assert_eq!(
        (
            cc(CurveCell::Miss),
            cc(CurveCell::Stored),
            cc(CurveCell::Evict)
        ),
        (4, 4, 0)
    );
    for i in 0..4 {
        assert_eq!(way_of(i, tbl), Some(i));
    }
    assert_eq!(ptr(), 0, "past way 3");
    reset_cells();
    let c0 = calls();
    for i in 0..4 {
        call(i, tbl); // hit path, way i; the pointer moves off each way
    }
    assert_eq!(calls() - c0, 0, "four hits, no original");
    assert_eq!(
        [
            cc(CurveCell::Hit),
            cc(CurveCell::HitWay0),
            cc(CurveCell::HitWay1),
            cc(CurveCell::HitWay2),
            cc(CurveCell::HitWay3),
            cc(CurveCell::Miss),
            cc(CurveCell::BodyHit),
        ],
        [4, 1, 1, 1, 1, 0, 0]
    );
    assert_eq!(ptr(), 0, "0 -> 1 -> 2 -> 3 -> 0");
    // A fifth curve replaces the oldest (way 0).
    reset_cells();
    let c0 = calls();
    call(4, tbl); // hit path misses all four ways -> body, original 1
    assert_eq!(calls() - c0, 1);
    assert_eq!(
        (
            cc(CurveCell::Miss),
            cc(CurveCell::Stored),
            cc(CurveCell::Evict)
        ),
        (1, 1, 1)
    );
    assert_eq!(way_of(0, tbl), None, "oldest replaced");
    assert_eq!(
        [
            way_of(4, tbl),
            way_of(1, tbl),
            way_of(2, tbl),
            way_of(3, tbl)
        ],
        [Some(0), Some(1), Some(2), Some(3)]
    );
    assert_eq!(ptr(), 1);
    // A hit on the next victim (way 1) moves the pointer: the next new
    // curve replaces way 2.
    reset_cells();
    let c0 = calls();
    call(1, tbl); // hit path, way 1; pointer 1 -> 2
    assert_eq!(ptr(), 2);
    assert_eq!(calls() - c0, 0);
    call(5, tbl); // miss -> body, original 1, replaces way 2
    assert_eq!(calls() - c0, 1);
    assert_eq!(
        [way_of(1, tbl), way_of(2, tbl), way_of(5, tbl)],
        [Some(1), None, Some(2)]
    );
    assert_eq!(ptr(), 3);
    assert_eq!(
        [
            cc(CurveCell::Hit),
            cc(CurveCell::HitWay1),
            cc(CurveCell::Miss),
            cc(CurveCell::Evict),
        ],
        [1, 1, 1, 1]
    );
    // Verify under the destination index: the original always runs (one
    // call per probe) and a match counts its way.
    reset_cells();
    CURVE
        .active
        .store(FastMode::Verify as u32, Ordering::SeqCst);
    let c0 = calls();
    call(1, tbl); // body, original 1, matches the entry in way 1
    assert_eq!(calls() - c0, 1);
    assert_eq!(
        [
            cc(CurveCell::Hit),
            cc(CurveCell::HitWay1),
            cc(CurveCell::Mismatch),
        ],
        [1, 1, 0]
    );

    // `content` (§36.19's table): every call through the Rust body, one
    // entry per 48 bytes whatever the table address.
    CURVE.arm(FastMode::On, CurveIndex::Content);
    CURVE.active.store(FastMode::On as u32, Ordering::SeqCst);
    reset_cells();
    let c0 = calls();
    call(0, tbl); // body: miss, original 1, stored
    call(0, tbl); // body: hit
    call(0, tbl2); // body: the same entry
    assert_eq!(calls() - c0, 1);
    assert_eq!(
        [
            cc(CurveCell::Miss),
            cc(CurveCell::Stored),
            cc(CurveCell::Hit),
            cc(CurveCell::HitWay0),
            cc(CurveCell::BodyHit),
        ],
        [1, 1, 2, 2, 2]
    );
    assert_eq!(way_of(0, tbl2), Some(0));

    // -- §36.24, `content_big` and its hand-written hit path. The hash
    // text the hit path runs, against the Rust reference.
    let mut hashed = 0;
    for i in 0..4096u32 {
        let k: [u32; CURVE_IN_WORDS] = core::array::from_fn(|w| {
            input[w] ^ i.rotate_left(3 * w as u32).wrapping_mul(0x9E37_79B9)
        });
        // SAFETY: reads the 48 bytes of `k` only.
        assert_eq!(
            unsafe { big_hash_asm(k.as_ptr()) },
            curve_big_set(&k) as u32
        );
        hashed += 1;
    }
    for b in 0..CURVE_IN_WORDS * 32 {
        let mut k = [0u32; CURVE_IN_WORDS];
        k[b / 32] = 1 << (b % 32);
        // SAFETY: as above.
        assert_eq!(
            unsafe { big_hash_asm(k.as_ptr()) },
            curve_big_set(&k) as u32
        );
        hashed += 1;
    }
    assert_eq!(hashed, 4096 + 384);
    // Curve 0 and five more curves of its set.
    let bset = curve_big_set(&curve_k(0));
    let bsame: Vec<u32> = (1..1u32 << 22)
        .filter(|&i| curve_big_set(&curve_k(i)) == bset)
        .take(5)
        .collect();
    assert_eq!(bsame.len(), 5);
    let bk = |j: usize| if j == 0 { 0 } else { bsame[j - 1] };
    let bway = |j: usize| CURVE.peek(&curve_k(bk(j)), tbl).map(|h| h.way);
    let bptr = || CURVE.victim[bset].load(Ordering::SeqCst);
    let valid = || {
        CURVE
            .slots
            .iter()
            .filter(|s| s.epoch.load(Ordering::SeqCst) != 0)
            .count()
    };

    // The same 48 bytes through two tables: ONE entry; both calls after
    // the first are answered by the hit path.
    CURVE.arm(FastMode::On, CurveIndex::ContentBig);
    CURVE.active.store(FastMode::On as u32, Ordering::SeqCst);
    reset_cells();
    let c0 = calls();
    call(0, tbl); // hit path: MXCSR not recorded -> body, miss, original 1, way 0
    assert_eq!(calls() - c0, 1);
    assert_eq!(
        [
            cc(CurveCell::Miss),
            cc(CurveCell::Stored),
            cc(CurveCell::Hit)
        ],
        [1, 1, 0]
    );
    call(0, tbl2); // hit path, way 0 (another table, the same entry)
    call(0, tbl); // hit path, way 0
    assert_eq!(calls() - c0, 1, "answered without the original");
    assert_eq!(
        [
            cc(CurveCell::Hit),
            cc(CurveCell::HitWay0),
            cc(CurveCell::BodyHit),
            cc(CurveCell::Miss),
            cc(CurveCell::Stored),
            cc(CurveCell::Evict),
            cc(CurveCell::MxcsrFlush),
        ],
        [2, 2, 0, 1, 1, 0, 0]
    );
    assert_eq!((bway(0), way_of(0, tbl2)), (Some(0), Some(0)));
    assert_eq!(valid(), 1, "one entry");
    assert_eq!(bptr(), 1, "past way 0; a hit on way 0 leaves it");

    // Four curves of one set fill ways 0..3 (any table); all four hit
    // through the hit path, one per way.
    CURVE.arm(FastMode::On, CurveIndex::ContentBig);
    CURVE.active.store(FastMode::On as u32, Ordering::SeqCst);
    reset_cells();
    let c0 = calls();
    for j in 0..4 {
        // j = 0: body (MXCSR recorded), miss, way 0. j = 1..3: the hit
        // path compares the valid ways, misses -> body, miss, way j.
        call(bk(j), tbl);
    }
    assert_eq!(calls() - c0, 4);
    assert_eq!(
        [
            cc(CurveCell::Miss),
            cc(CurveCell::Stored),
            cc(CurveCell::Evict),
            cc(CurveCell::Hit)
        ],
        [4, 4, 0, 0]
    );
    for j in 0..4 {
        assert_eq!(bway(j), Some(j as u32));
    }
    assert_eq!(bptr(), 0, "past way 3");
    reset_cells();
    let c0 = calls();
    for j in 0..4 {
        call(bk(j), tbl2); // hit path, way j; the pointer moves off each way
    }
    assert_eq!(calls() - c0, 0, "four hits, no original");
    assert_eq!(
        [
            cc(CurveCell::Hit),
            cc(CurveCell::HitWay0),
            cc(CurveCell::HitWay1),
            cc(CurveCell::HitWay2),
            cc(CurveCell::HitWay3),
            cc(CurveCell::Miss),
            cc(CurveCell::BodyHit),
        ],
        [4, 1, 1, 1, 1, 0, 0]
    );
    assert_eq!(bptr(), 0, "0 -> 1 -> 2 -> 3 -> 0");
    // A fifth curve of the set replaces the oldest (way 0).
    reset_cells();
    let c0 = calls();
    call(bk(4), tbl); // hit path misses all four ways -> body, original 1
    assert_eq!(calls() - c0, 1);
    assert_eq!(
        [
            cc(CurveCell::Miss),
            cc(CurveCell::Stored),
            cc(CurveCell::Evict)
        ],
        [1, 1, 1]
    );
    assert_eq!(bway(0), None, "oldest replaced");
    assert_eq!(
        [bway(4), bway(1), bway(2), bway(3)],
        [Some(0), Some(1), Some(2), Some(3)]
    );
    assert_eq!(bptr(), 1);
    // A hit on the next victim (way 1) moves the pointer: the next new
    // curve replaces way 2.
    reset_cells();
    let c0 = calls();
    call(bk(1), tbl2); // hit path, way 1; pointer 1 -> 2
    assert_eq!(bptr(), 2);
    assert_eq!(calls() - c0, 0);
    call(bk(5), tbl); // miss -> body, original 1, replaces way 2
    assert_eq!(calls() - c0, 1);
    assert_eq!([bway(1), bway(2), bway(5)], [Some(1), None, Some(2)]);
    assert_eq!(bptr(), 3);
    assert_eq!(
        [
            cc(CurveCell::Hit),
            cc(CurveCell::HitWay1),
            cc(CurveCell::BodyHit),
            cc(CurveCell::Miss),
            cc(CurveCell::Evict),
        ],
        [1, 1, 0, 1, 1]
    );
    // Verify under `content_big`: the original always runs (one call per
    // probe); a match counts its way (not a body hit); a miss stores.
    reset_cells();
    CURVE
        .active
        .store(FastMode::Verify as u32, Ordering::SeqCst);
    let c0 = calls();
    call(bk(1), tbl2); // body, original 1, matches way 1 (pointer 3 stays)
    call(bk(0), tbl); // body, original 2, miss, set full: way 3 replaced
    assert_eq!(calls() - c0, 2);
    assert_eq!(
        [
            cc(CurveCell::Hit),
            cc(CurveCell::HitWay1),
            cc(CurveCell::Mismatch),
            cc(CurveCell::Miss),
            cc(CurveCell::Stored),
            cc(CurveCell::Evict),
            cc(CurveCell::BodyHit),
        ],
        [1, 1, 0, 1, 1, 1, 0]
    );
    assert_eq!([bway(0), bway(3)], [Some(3), None]);
    assert_eq!(bptr(), 0);
    CURVE.arm(FastMode::On, CurveIndex::Dest);

    // -- the frame scope with the real statics.
    reset_cells();
    AGENT.active.store(0, Ordering::SeqCst);
    CURVE.active.store(0, Ordering::SeqCst);
    IDENT.car_this.store(map - 0x1d0, Ordering::SeqCst);
    let frames0 = super::super::STATS.snapshot(&super::super::FP_WATCH).frames;
    assert!(super::frame_begin(map - 0x1d0, false));
    assert_eq!(AGENT.active.load(Ordering::SeqCst), FastMode::On as u32);
    assert_eq!(CURVE.active.load(Ordering::SeqCst), FastMode::On as u32);
    super::frame_end(true);
    assert_eq!(AGENT.active.load(Ordering::SeqCst), 0);
    assert_eq!(
        super::super::STATS.snapshot(&super::super::FP_WATCH).frames,
        frames0 + 1
    );
    assert!(!super::frame_begin(map, false), "another object");
    TEST_KILL.store(4, Ordering::SeqCst);
    assert!(super::frame_begin(map - 0x1d0, true));
    assert_eq!(AGENT.active.load(Ordering::SeqCst), 0, "tripped: inactive");
    super::frame_end(true);
    TEST_KILL.store(0, Ordering::SeqCst);

    // Disarm: every front end passes through at once.
    super::super::scope().disarm();
    assert!(!super::frame_begin(map - 0x1d0, false));
    AGENT.arm(FastMode::Off);
    CURVE.arm(FastMode::Off, CurveIndex::Dest);
    IDENT.unbind();
    super::super::STATS.reset();
    super::super::FP_WATCH.reset();
    bind_kill(crate::runtime::KILL.reason_cell());
}

fn rd_u(a: u32) -> u32 {
    // SAFETY: the test's fake map.
    unsafe { rd(a) }
}
