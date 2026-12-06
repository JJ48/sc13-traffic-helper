//! Engine address-space access.
//!
//! Every engine address is a `u32` (the game is a 32-bit process), so the
//! profile resolver, the mirror and the BPR writer are written against the
//! [`EngineMemory`] trait and unit-test on any host with [`SparseMemory`].
//! The live in-process implementation (`InProcessMemory`, Windows only) checks
//! every range with `VirtualQuery` (cached per tick) before touching it.

/// Plain-old-data engine types that may be copied from raw bytes.
///
/// # Safety
/// Implementors must be `#[repr(C)]` (or primitive), contain no padding that
/// matters, no pointers/references/`bool`/enums, and be valid for every bit
/// pattern.
pub unsafe trait Pod: Copy + 'static {}

// SAFETY: primitives valid for every bit pattern.
unsafe impl Pod for u8 {}
// SAFETY: as above.
unsafe impl Pod for u16 {}
// SAFETY: as above.
unsafe impl Pod for u32 {}
// SAFETY: as above.
unsafe impl Pod for i32 {}
// SAFETY: as above.
unsafe impl Pod for f32 {}
// SAFETY: arrays of Pod are Pod.
unsafe impl<T: Pod, const N: usize> Pod for [T; N] {}

/// Read/write access to the engine's (32-bit) address space.
pub trait EngineMemory {
    /// Copies `out.len()` bytes starting at `addr`. Returns `false` (and leaves
    /// `out` unspecified) if any byte of the range is not readable.
    fn read_bytes(&self, addr: u32, out: &mut [u8]) -> bool;

    /// Writes `data` at `addr`. Returns `false` (writing nothing) if any byte
    /// of the range is not writable.
    fn write_bytes(&mut self, addr: u32, data: &[u8]) -> bool;
}

/// Byte view of a `Pod` slice.
fn pod_bytes_mut<T: Pod>(items: &mut [T]) -> &mut [u8] {
    // SAFETY: T is Pod (every bit pattern valid, no references), the slice is
    // exclusively borrowed and the byte length is exact.
    unsafe { core::slice::from_raw_parts_mut(items.as_mut_ptr().cast::<u8>(), size_of_val(items)) }
}

fn pod_bytes<T: Pod>(items: &[T]) -> &[u8] {
    // SAFETY: as above, shared borrow.
    unsafe { core::slice::from_raw_parts(items.as_ptr().cast::<u8>(), size_of_val(items)) }
}

/// Typed helpers over [`EngineMemory`].
pub trait EngineMemoryExt: EngineMemory {
    /// Reads one `T`.
    fn read_pod<T: Pod + Default>(&self, addr: u32) -> Option<T> {
        let mut v = [T::default()];
        self.read_slice(addr, &mut v).then_some(v[0])
    }

    /// Fills `out` from consecutive `T`s at `addr`.
    fn read_slice<T: Pod>(&self, addr: u32, out: &mut [T]) -> bool {
        if out.is_empty() {
            return true;
        }
        if range_end(addr, size_of_val(out)).is_none() {
            return false;
        }
        self.read_bytes(addr, pod_bytes_mut(out))
    }

    /// Writes one `T`.
    fn write_pod<T: Pod>(&mut self, addr: u32, value: T) -> bool {
        self.write_bytes(addr, pod_bytes(&[value]))
    }

    /// Reads `count` bytes as an ASCII signature/string compare target.
    fn bytes_equal(&self, addr: u32, expected: &[u8], scratch: &mut [u8]) -> bool {
        let Some(buf) = scratch.get_mut(..expected.len()) else {
            return false;
        };
        self.read_bytes(addr, buf) && buf == expected
    }
}

impl<M: EngineMemory + ?Sized> EngineMemoryExt for M {}

/// §36.35: unchecked word reads for the hot paths that a fail-closed
/// window has already covered (the car-vector walk of the census and of
/// two-rate stepping). Live: a plain load ([`live::RawProcess`]); host
/// tests: [`SparseMemory`], which panics on an unmapped word (a test bug:
/// the walk only reads what its window and guards allow).
pub trait RawWords {
    /// The little-endian word at `addr`.
    ///
    /// # Safety
    /// `[addr, addr + 4)` must be readable memory of the engine (the caller
    /// shows why: a window validated this frame, or memory the game itself
    /// reads in the same call).
    unsafe fn word(&self, addr: u32) -> u32;
}

impl RawWords for SparseMemory {
    unsafe fn word(&self, addr: u32) -> u32 {
        match self.read_pod::<u32>(addr) {
            Some(v) => v,
            None => panic!("raw read outside mapped memory at {addr:#x}"),
        }
    }
}

/// End address (exclusive) of `[addr, addr + len)`, if it fits in 32 bits.
#[must_use]
pub fn range_end(addr: u32, len: usize) -> Option<u32> {
    u32::try_from(len).ok().and_then(|l| addr.checked_add(l))
}

/// Sparse in-memory address space for tests and offline image analysis.
///
/// Holds disjoint regions; a read or write must fall inside one region.
#[derive(Clone, Debug, Default)]
pub struct SparseMemory {
    regions: Vec<Region>,
}

#[derive(Clone, Debug)]
struct Region {
    base: u32,
    bytes: Vec<u8>,
    writable: bool,
}

impl SparseMemory {
    /// Empty address space.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Maps `bytes` at `base` (writable). Replaces nothing: overlapping maps
    /// are a test bug and panic.
    pub fn map(&mut self, base: u32, bytes: Vec<u8>) {
        self.map_with(base, bytes, true);
    }

    /// Maps read-only bytes at `base`.
    pub fn map_readonly(&mut self, base: u32, bytes: Vec<u8>) {
        self.map_with(base, bytes, false);
    }

    fn map_with(&mut self, base: u32, bytes: Vec<u8>, writable: bool) {
        let end = u64::from(base) + bytes.len() as u64;
        for r in &self.regions {
            let r_end = u64::from(r.base) + r.bytes.len() as u64;
            assert!(
                end <= u64::from(r.base) || u64::from(base) >= r_end,
                "overlapping test mapping at {base:#x}"
            );
        }
        self.regions.push(Region {
            base,
            bytes,
            writable,
        });
    }

    /// Every mapped region as `(base, bytes)`, in mapping order (test
    /// fixtures, e.g. serialising a synthetic world into an offline
    /// snapshot file).
    pub fn regions(&self) -> impl Iterator<Item = (u32, &[u8])> + '_ {
        self.regions.iter().map(|r| (r.base, r.bytes.as_slice()))
    }

    /// Maps `count` zeroed bytes at `base`.
    pub fn map_zeroed(&mut self, base: u32, count: usize) {
        self.map(base, vec![0; count]);
    }

    /// Writes a `Pod` slice (test setup, ignores write protection).
    pub fn poke_slice<T: Pod>(&mut self, addr: u32, items: &[T]) {
        let bytes = pod_bytes(items);
        let r = self
            .find_mut(addr, bytes.len())
            .unwrap_or_else(|| panic!("poke outside mapped memory at {addr:#x}"));
        r.copy_from_slice(bytes);
    }

    /// Writes one `Pod` (test setup).
    pub fn poke<T: Pod>(&mut self, addr: u32, value: T) {
        self.poke_slice(addr, &[value]);
    }

    fn find(&self, addr: u32, len: usize) -> Option<(&Region, usize)> {
        let end = u64::from(addr) + len as u64;
        self.regions.iter().find_map(|r| {
            let r_end = u64::from(r.base) + r.bytes.len() as u64;
            (addr >= r.base && end <= r_end).then(|| (r, (addr - r.base) as usize))
        })
    }

    fn find_mut(&mut self, addr: u32, len: usize) -> Option<&mut [u8]> {
        let end = u64::from(addr) + len as u64;
        self.regions.iter_mut().find_map(|r| {
            let r_end = u64::from(r.base) + r.bytes.len() as u64;
            if addr >= r.base && end <= r_end {
                let off = (addr - r.base) as usize;
                r.bytes.get_mut(off..off + len)
            } else {
                None
            }
        })
    }
}

impl EngineMemory for SparseMemory {
    fn read_bytes(&self, addr: u32, out: &mut [u8]) -> bool {
        match self.find(addr, out.len()) {
            Some((r, off)) => match r.bytes.get(off..off + out.len()) {
                Some(src) => {
                    out.copy_from_slice(src);
                    true
                }
                None => false,
            },
            None => false,
        }
    }

    fn write_bytes(&mut self, addr: u32, data: &[u8]) -> bool {
        let writable = self.find(addr, data.len()).is_some_and(|(r, _)| r.writable);
        if !writable {
            return false;
        }
        match self.find_mut(addr, data.len()) {
            Some(dst) => {
                dst.copy_from_slice(data);
                true
            }
            None => false,
        }
    }
}

/// Live access to the current (game) process, for the in-process DLL.
#[cfg(windows)]
pub mod live {
    use core::cell::Cell;
    use core::sync::atomic::{AtomicU32, Ordering};

    use super::{EngineMemory, range_end};
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
        PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
        PAGE_WRITECOPY, VirtualQuery,
    };

    const CACHE: usize = 16;

    #[derive(Clone, Copy, Default)]
    struct CachedRegion {
        base: u32,
        end: u32,
        readable: bool,
        writable: bool,
    }

    impl CachedRegion {
        const EMPTY: Self = Self {
            base: 0,
            end: 0,
            readable: false,
            writable: false,
        };
    }

    /// In-process memory with a small per-tick `VirtualQuery` region cache.
    ///
    /// Call [`InProcessMemory::begin_tick`] at the start of every hook tick:
    /// the cache never outlives one main-thread tick, so a heap region the
    /// engine frees between ticks is queried again. Not `Sync` (cell cache);
    /// owned by the main-thread engine state.
    pub struct InProcessMemory {
        cache: [Cell<CachedRegion>; CACHE],
        len: Cell<usize>,
        next: Cell<usize>,
    }

    impl Default for InProcessMemory {
        fn default() -> Self {
            Self::new()
        }
    }

    impl InProcessMemory {
        /// Empty cache.
        #[must_use]
        pub const fn new() -> Self {
            Self {
                cache: [const { Cell::new(CachedRegion::EMPTY) }; CACHE],
                len: Cell::new(0),
                next: Cell::new(0),
            }
        }

        /// Drops cached region information (start of a main-thread tick).
        pub fn begin_tick(&self) {
            self.len.set(0);
            self.next.set(0);
        }

        fn region_for(&self, addr: u32) -> Option<CachedRegion> {
            if let Some(r) = self
                .cache
                .iter()
                .take(self.len.get())
                .map(Cell::get)
                .find(|r| addr >= r.base && addr < r.end)
            {
                return Some(r);
            }
            // SAFETY: all-zero is a valid MEMORY_BASIC_INFORMATION (plain
            // integers and nullable pointers).
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { core::mem::zeroed() };
            // SAFETY: VirtualQuery only inspects the address; `info` is a
            // valid out buffer of the exact size passed.
            let got = unsafe {
                VirtualQuery(
                    addr as usize as *const core::ffi::c_void,
                    &mut info,
                    size_of::<MEMORY_BASIC_INFORMATION>(),
                )
            };
            if got == 0 || info.State != MEM_COMMIT {
                return None;
            }
            let p = info.Protect;
            let readable = p & (PAGE_GUARD | PAGE_NOACCESS) == 0
                && p & (PAGE_READONLY
                    | PAGE_READWRITE
                    | PAGE_WRITECOPY
                    | PAGE_EXECUTE_READ
                    | PAGE_EXECUTE_READWRITE
                    | PAGE_EXECUTE_WRITECOPY)
                    != 0;
            let writable =
                p & PAGE_GUARD == 0 && p & (PAGE_READWRITE | PAGE_EXECUTE_READWRITE) != 0;
            let base = u32::try_from(info.BaseAddress as usize).ok()?;
            let end = u32::try_from((info.BaseAddress as usize).saturating_add(info.RegionSize))
                .unwrap_or(u32::MAX);
            let r = CachedRegion {
                base,
                end,
                readable,
                writable,
            };
            let i = if self.len.get() < CACHE {
                self.len.set(self.len.get() + 1);
                self.len.get() - 1
            } else {
                self.next.set((self.next.get() + 1) % CACHE);
                self.next.get()
            };
            if let Some(c) = self.cache.get(i) {
                c.set(r);
            }
            Some(r)
        }

        /// The number of bytes readable from `addr` through contiguous
        /// committed readable regions (the rules of [`Self::check`]),
        /// capped at `cap`; 0 if `addr` itself is not readable. A slow path
        /// (one `VirtualQuery` per region not cached): §36.25 refreshes the
        /// trip-record window with it about once per cartraffic frame.
        #[must_use]
        pub fn readable_len(&self, addr: u32, cap: u32) -> u32 {
            if addr < 0x1_0000 {
                return 0;
            }
            let end = addr.saturating_add(cap);
            let mut a = addr;
            while a < end {
                let Some(r) = self.region_for(a) else {
                    break;
                };
                if !r.readable || r.end <= a {
                    break;
                }
                a = r.end;
            }
            a.min(end) - addr
        }

        /// Checks that every byte of `[addr, addr+len)` is committed and
        /// readable (or writable).
        fn check(&self, addr: u32, len: usize, write: bool) -> bool {
            if addr < 0x1_0000 {
                return false;
            }
            let Some(end) = range_end(addr, len) else {
                return false;
            };
            let mut a = addr;
            while a < end {
                let Some(r) = self.region_for(a) else {
                    return false;
                };
                if !(if write { r.writable } else { r.readable }) || r.end <= a {
                    return false;
                }
                a = r.end;
            }
            true
        }
    }

    impl EngineMemory for InProcessMemory {
        fn read_bytes(&self, addr: u32, out: &mut [u8]) -> bool {
            if !self.check(addr, out.len(), false) {
                return false;
            }
            // SAFETY: the whole range is committed and readable in this
            // process (checked above, this tick, on the main thread that owns
            // the engine data).
            unsafe {
                core::ptr::copy_nonoverlapping(
                    addr as usize as *const u8,
                    out.as_mut_ptr(),
                    out.len(),
                );
            }
            true
        }

        fn write_bytes(&mut self, addr: u32, data: &[u8]) -> bool {
            self.write_shared(addr, data)
        }
    }

    impl InProcessMemory {
        /// [`EngineMemory::write_bytes`] through a shared reference (the
        /// region cache is interior-mutable; the write targets process
        /// memory, never `self`).
        fn write_shared(&self, addr: u32, data: &[u8]) -> bool {
            if !self.check(addr, data.len(), true) {
                return false;
            }
            // SAFETY: the whole range is committed and writable (checked
            // above); engine data is only written on the main thread.
            unsafe {
                core::ptr::copy_nonoverlapping(data.as_ptr(), addr as usize as *mut u8, data.len());
            }
            true
        }
    }

    /// A shared [`InProcessMemory`] (the per-thread tick cache of
    /// [`with_tick_memory`]) is itself engine memory, writes included.
    impl EngineMemory for &InProcessMemory {
        fn read_bytes(&self, addr: u32, out: &mut [u8]) -> bool {
            (**self).read_bytes(addr, out)
        }

        fn write_bytes(&mut self, addr: u32, data: &[u8]) -> bool {
            self.write_shared(addr, data)
        }
    }

    /// Engine tick epoch: bumped at the start of every hooked `DtUpdate`
    /// ([`begin_hook_tick`]); a [`with_tick_memory`] cache from an older
    /// epoch is dropped before use.
    static TICK_EPOCH: AtomicU32 = AtomicU32::new(0);

    /// Starts a new engine tick for every thread's [`with_tick_memory`]
    /// cache (call at the top of each hooked `DtUpdate`, before the engine
    /// runs any hooked call site). Lock-free, zero-alloc.
    pub fn begin_hook_tick() {
        TICK_EPOCH.fetch_add(1, Ordering::AcqRel);
    }

    struct TickMemory {
        epoch: Cell<u32>,
        mem: InProcessMemory,
    }

    std::thread_local! {
        // `const`-initialised, no destructor: native TLS, never allocates.
        static TICK_MEM: TickMemory = const {
            TickMemory {
                epoch: Cell::new(u32::MAX),
                mem: InProcessMemory::new(),
            }
        };
    }

    /// Runs `f` with this thread's per-tick [`InProcessMemory`]: its
    /// `VirtualQuery` region cache is kept across every hook call of one
    /// engine tick (no `VirtualQuery` storm, no allocation) and dropped as
    /// soon as [`begin_hook_tick`] started a new tick, so a region the
    /// engine frees between ticks is always queried again (the same
    /// invariant as the main-thread [`InProcessMemory::begin_tick`]).
    /// Re-entrant (the cache is interior-mutable).
    ///
    /// §36.28: never panics. The thread-local is reached with `try_with`
    /// (not `with`, whose `expect` links `panic_access_error` into every
    /// hook-path caller); if it is not available, `f` gets a fresh
    /// uncached reader ([`with_uncached_memory`]): the same fail-closed
    /// checks, only without the tick cache.
    pub fn with_tick_memory<R>(f: impl FnOnce(&InProcessMemory) -> R) -> R {
        match TICK_MEM.try_with(core::ptr::from_ref) {
            Ok(p) => {
                // SAFETY: `TICK_MEM` is const-initialised and has no
                // destructor (asserted below), so this thread's value is
                // valid for the rest of the thread's life; it is only used
                // on this thread, by shared reference (interior-mutable).
                let t = unsafe { &*p };
                let e = TICK_EPOCH.load(Ordering::Acquire);
                if t.epoch.get() != e {
                    t.mem.begin_tick();
                    t.epoch.set(e);
                }
                f(&t.mem)
            }
            Err(_) => with_uncached_memory(f),
        }
    }

    const _: () = assert!(!core::mem::needs_drop::<TickMemory>());

    /// §36.35: this process's memory read with plain loads (no check). Only
    /// for words a validated window or the game's own use in the same call
    /// covers (see [`super::RawWords::word`]).
    #[derive(Clone, Copy, Debug, Default)]
    pub struct RawProcess;

    impl super::RawWords for RawProcess {
        #[inline(always)]
        unsafe fn word(&self, addr: u32) -> u32 {
            // SAFETY: the caller guarantees `[addr, addr + 4)` is readable
            // (trait contract); an unaligned load is a plain `mov` on x86.
            unsafe { (addr as usize as *const u32).read_unaligned() }
        }
    }

    /// The fallback of [`with_tick_memory`]: `f` with a fresh
    /// [`InProcessMemory`] on the stack (an empty region cache, used for
    /// this call only; every range still checked with `VirtualQuery`).
    #[inline(never)]
    pub fn with_uncached_memory<R>(f: impl FnOnce(&InProcessMemory) -> R) -> R {
        f(&InProcessMemory::new())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_reads_respect_region_bounds() {
        let mut m = SparseMemory::new();
        m.map(0x1000, vec![1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(m.read_pod::<u32>(0x1000), Some(0x0403_0201));
        assert_eq!(m.read_pod::<u32>(0x1004), Some(0x0807_0605));
        assert_eq!(m.read_pod::<u32>(0x1006), None, "straddles the end");
        assert_eq!(m.read_pod::<u32>(0xfff), None);
        let mut out = [0u16; 4];
        assert!(m.read_slice(0x1000, &mut out));
        assert_eq!(out[3], 0x0807);
    }

    #[test]
    fn sparse_writes_respect_protection() {
        let mut m = SparseMemory::new();
        m.map(0x1000, vec![0; 8]);
        m.map_readonly(0x2000, vec![0; 8]);
        assert!(m.write_pod(0x1004, 1.5f32));
        assert_eq!(m.read_pod::<f32>(0x1004), Some(1.5));
        assert!(!m.write_pod(0x2000, 7u32));
        assert_eq!(m.read_pod::<u32>(0x2000), Some(0));
        assert!(!m.write_pod(0x1006, 7u32), "straddles the end");
    }

    #[test]
    fn range_end_detects_wrap() {
        assert_eq!(range_end(0xffff_fff0, 0x10), None);
        assert_eq!(range_end(0xffff_ffe0, 0x10), Some(0xffff_fff0));
    }

    /// §36.28: the fallback of `with_tick_memory` (a fresh uncached
    /// reader) gives the same fail-closed results as the cached path. The
    /// fallback itself cannot be reached from a test (the thread-local has
    /// no destructor, so `try_with` never fails); the i686 release listing
    /// shows that no caller links `panic_access_error` any more.
    #[cfg(all(windows, target_arch = "x86"))]
    #[test]
    fn tick_memory_and_its_uncached_fallback_agree() {
        use live::{with_tick_memory, with_uncached_memory};
        let word = 0x1234_5678u32;
        let at = core::ptr::from_ref(&word) as usize as u32;
        for read in [
            |a: u32| with_tick_memory(|m| m.read_pod::<u32>(a)),
            |a: u32| with_uncached_memory(|m| m.read_pod::<u32>(a)),
        ] {
            assert_eq!(read(at), Some(0x1234_5678));
            assert_eq!(read(0), None, "page 0 fails closed");
            assert_eq!(read(0xffff_fffe), None, "a wrapping range fails closed");
        }
    }
}
