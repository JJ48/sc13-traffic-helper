//! Simoder Native ABI v1 mirror (`Simoder-SDK/Native/abi_v1.h`).
//!
//! Upstream marks the header "U0 candidate ONLY: not a deployed SDK or
//! implemented export", so this module tracks it byte for byte and every
//! layout is pinned by compile-time assertions taken from the header's own
//! `sd_*_size` / `sd_*_offset` checks:
//!
//! * `#pragma pack(push, 4)` → `#[repr(C, packed(4))]`.
//! * `SD_CALL` is `__cdecl` → `extern "C"` (cdecl on `i686`).
//! * `SdResult` / `SdLifecycleState` are C enums (MSVC `int`). They cross the
//!   boundary as transparent `i32` / `u32` newtypes, so an unknown value from
//!   the host is never undefined behaviour.
//!
//! Structs holding pointers only have the header's sizes on 32-bit targets
//! (`SdHostApi == 28` etc.); those checks are gated on
//! `target_pointer_width = "32"`. Pointer-free structs are checked everywhere.
//!
//! The lifecycle state machine behind the exports lives in
//! [`crate::lifecycle`]; the exported `SdPrepare` / `SdAdmit` / `SdQuiesce` /
//! `SdDrain` symbols live in `crate::runtime` (Windows only).

use core::ffi::c_void;
use core::mem::{offset_of, size_of};

/// `SD_ABI_VERSION`.
pub const SD_ABI_VERSION: u32 = 1;

/// `SdResult`: explicit status codes (no C++ exceptions cross the boundary).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SdResult(pub i32);

impl SdResult {
    /// `SD_OK`.
    pub const OK: Self = Self(0);
    /// `SD_INVALID`.
    pub const INVALID: Self = Self(1);
    /// `SD_VERSION`.
    pub const VERSION: Self = Self(2);
    /// `SD_STALE`.
    pub const STALE: Self = Self(3);
    /// `SD_DENIED`.
    pub const DENIED: Self = Self(4);
    /// `SD_NOT_READY`.
    pub const NOT_READY: Self = Self(5);
    /// `SD_BUSY`.
    pub const BUSY: Self = Self(6);
    /// `SD_CONFLICT`.
    pub const CONFLICT: Self = Self(7);
    /// `SD_CANCELLED`.
    pub const CANCELLED: Self = Self(8);
    /// `SD_INDETERMINATE`.
    pub const INDETERMINATE: Self = Self(9);
    /// `SD_RESTART_REQUIRED`.
    pub const RESTART_REQUIRED: Self = Self(10);
    /// `SD_BUFFER_SMALL`.
    pub const BUFFER_SMALL: Self = Self(11);

    /// Returns `true` for `SD_OK`.
    #[must_use]
    pub const fn is_ok(self) -> bool {
        self.0 == 0
    }
}

/// `SdLifecycleState` (observed lifecycle values).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SdLifecycleState(pub u32);

impl SdLifecycleState {
    /// `SD_STATE_COLD`.
    pub const COLD: Self = Self(0);
    /// `SD_STATE_STARTING`.
    pub const STARTING: Self = Self(1);
    /// `SD_STATE_READY`.
    pub const READY: Self = Self(2);
    /// `SD_STATE_STOPPING`.
    pub const STOPPING: Self = Self(3);
    /// `SD_STATE_STOPPED`.
    pub const STOPPED: Self = Self(4);
    /// `SD_STATE_FAULTED`.
    pub const FAULTED: Self = Self(5);
}

/// `SdReadiness` bit flags (independent readiness facts).
pub mod readiness {
    /// `SD_READY_RUNTIME`.
    pub const RUNTIME: u32 = 1;
    /// `SD_READY_MENU`.
    pub const MENU: u32 = 2;
    /// `SD_READY_CITY`.
    pub const CITY: u32 = 4;
}

/// `SdHandle`: host-allocated opaque identity (never a pointer).
#[repr(C, packed(4))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SdHandle {
    /// Slot index.
    pub slot: u32,
    /// Slot generation (ABA protection).
    pub generation: u32,
}

impl SdHandle {
    /// The all-zero handle (never issued by a well-behaved host).
    pub const NULL: Self = Self {
        slot: 0,
        generation: 0,
    };

    /// Creates a handle.
    #[must_use]
    pub const fn new(slot: u32, generation: u32) -> Self {
        Self { slot, generation }
    }
}

/// `SdHeader`: structure negotiation prefix.
#[repr(C, packed(4))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SdHeader {
    /// Byte size of the whole structure.
    pub size: u32,
    /// Structure version (`SD_ABI_VERSION`).
    pub version: u32,
}

impl SdHeader {
    /// Header for a structure of type `T` at [`SD_ABI_VERSION`].
    #[must_use]
    pub const fn for_type<T>() -> Self {
        Self {
            // ABI structs are tiny; the assertions below pin their sizes.
            size: size_of::<T>() as u32,
            version: SD_ABI_VERSION,
        }
    }

    /// Returns `true` if this header names exactly `T` at v1 (the candidate
    /// ABI requires the exact v1 size).
    #[must_use]
    pub const fn is_exact<T>(&self) -> bool {
        let size = self.size;
        let version = self.version;
        size as usize == size_of::<T>() && version == SD_ABI_VERSION
    }
}

/// `SdContext`: host-issued immutable context.
#[repr(C, packed(4))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SdContext {
    /// Negotiation header.
    pub header: SdHeader,
    /// Owner identity.
    pub owner: SdHandle,
    /// Principal identity.
    pub principal: SdHandle,
    /// Session identity.
    pub session: SdHandle,
    /// Lifecycle epoch.
    pub epoch: u64,
    /// Revision.
    pub revision: u64,
    /// Grant generation.
    pub grant_generation: u64,
    /// Operation code.
    pub opcode: u32,
    /// Reserved (zero).
    pub reserved: u32,
}

/// `SdBytes`: caller buffer (callee copies, never retains).
#[repr(C, packed(4))]
#[derive(Clone, Copy, Debug)]
pub struct SdBytes {
    /// Data pointer.
    pub data: *const u8,
    /// Size in bytes.
    pub size: u32,
}

/// `SdState`: lifecycle snapshot.
#[repr(C, packed(4))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SdState {
    /// Negotiation header.
    pub header: SdHeader,
    /// Lifecycle epoch.
    pub epoch: u64,
    /// Sequence number.
    pub sequence: u64,
    /// Revision.
    pub revision: u64,
    /// `SdLifecycleState` value.
    pub lifecycle: u32,
    /// `SdReadiness` flags.
    pub readiness_flags: u32,
}

/// `SdStateCallback`.
pub type SdStateCallback = Option<unsafe extern "C" fn(user: *mut c_void, state: *const SdState)>;

/// `SdLifecycleApi`.
#[repr(C, packed(4))]
#[derive(Clone, Copy, Debug)]
pub struct SdLifecycleApi {
    /// Negotiation header.
    pub header: SdHeader,
    /// `snapshot(owner, out_state)`.
    pub snapshot:
        Option<unsafe extern "C" fn(owner: SdHandle, out_state: *mut SdState) -> SdResult>,
    /// `subscribe_current(owner, callback, user, out_subscription)`.
    pub subscribe_current: Option<
        unsafe extern "C" fn(
            owner: SdHandle,
            callback: SdStateCallback,
            user: *mut c_void,
            out_subscription: *mut SdHandle,
        ) -> SdResult,
    >,
    /// `unsubscribe(subscription)`.
    pub unsubscribe: Option<unsafe extern "C" fn(subscription: SdHandle) -> SdResult>,
}

/// `SdDispatchApi`.
#[repr(C, packed(4))]
#[derive(Clone, Copy, Debug)]
pub struct SdDispatchApi {
    /// Negotiation header.
    pub header: SdHeader,
    /// `submit(context, opcode, request, out_operation)`.
    pub submit: Option<
        unsafe extern "C" fn(
            context: *const SdContext,
            opcode: u32,
            request: SdBytes,
            out_operation: *mut SdHandle,
        ) -> SdResult,
    >,
    /// `poll(context, operation, output, capacity, required)`.
    pub poll: Option<
        unsafe extern "C" fn(
            context: *const SdContext,
            operation: SdHandle,
            output: *mut u8,
            capacity: u32,
            required: *mut u32,
        ) -> SdResult,
    >,
    /// `cancel(context, operation)`.
    pub cancel:
        Option<unsafe extern "C" fn(context: *const SdContext, operation: SdHandle) -> SdResult>,
    /// `release(owner, operation)`.
    pub release: Option<unsafe extern "C" fn(owner: SdHandle, operation: SdHandle) -> SdResult>,
}

/// `SdCredentialApi`.
#[repr(C, packed(4))]
#[derive(Clone, Copy, Debug)]
pub struct SdCredentialApi {
    /// Negotiation header.
    pub header: SdHeader,
    /// `authenticate(owner, credential, channel_proof, out_session)`.
    pub authenticate: Option<
        unsafe extern "C" fn(
            owner: SdHandle,
            credential: SdBytes,
            channel_proof: SdBytes,
            out_session: *mut SdHandle,
        ) -> SdResult,
    >,
    /// `obtain_context(owner, session, opcode, out_context)`.
    pub obtain_context: Option<
        unsafe extern "C" fn(
            owner: SdHandle,
            session: SdHandle,
            opcode: u32,
            out_context: *mut SdContext,
        ) -> SdResult,
    >,
    /// `release_session(owner, session)`.
    pub release_session:
        Option<unsafe extern "C" fn(owner: SdHandle, session: SdHandle) -> SdResult>,
}

/// `SdHostApi`: borrowed host interfaces handed to `SdPrepare`.
#[repr(C, packed(4))]
#[derive(Clone, Copy, Debug)]
pub struct SdHostApi {
    /// Negotiation header.
    pub header: SdHeader,
    /// Host-issued owner identity of this module.
    pub owner: SdHandle,
    /// Lifecycle interface (borrowed through a successful drain).
    pub lifecycle: *const SdLifecycleApi,
    /// Dispatch interface.
    pub dispatch: *const SdDispatchApi,
    /// Credential interface.
    pub credentials: *const SdCredentialApi,
}

/// `SdPrepare`: `SdResult SD_CALL SdPrepare(const SdHostApi *host)`.
pub type SdPrepareFn = unsafe extern "C" fn(host: *const SdHostApi) -> SdResult;
/// `SdAdmit`: `SdResult SD_CALL SdAdmit(SdHandle owner)`.
pub type SdAdmitFn = unsafe extern "C" fn(owner: SdHandle) -> SdResult;
/// `SdQuiesce`: `SdResult SD_CALL SdQuiesce(SdHandle owner)`.
pub type SdQuiesceFn = unsafe extern "C" fn(owner: SdHandle) -> SdResult;
/// `SdDrain`: `SdResult SD_CALL SdDrain(SdHandle owner)`.
pub type SdDrainFn = unsafe extern "C" fn(owner: SdHandle) -> SdResult;

// ---------------------------------------------------------------------------
// Compile-time wire-layout checks, mirroring the header's typedef'd asserts.

// Pointer-free structs: same layout on every target.
const _: () = assert!(size_of::<SdHandle>() == 8);
const _: () = assert!(size_of::<SdHeader>() == 8);
const _: () = assert!(size_of::<SdContext>() == 64);
const _: () = assert!(offset_of!(SdContext, epoch) == 32);
const _: () = assert!(offset_of!(SdContext, opcode) == 56);
const _: () = assert!(size_of::<SdState>() == 40);
const _: () = assert!(offset_of!(SdState, readiness_flags) == 36);
const _: () = assert!(size_of::<SdResult>() == 4);
const _: () = assert!(size_of::<SdLifecycleState>() == 4);
// pack(4): nothing in the ABI is more than 4-byte aligned, even the u64s.
const _: () = assert!(core::mem::align_of::<SdContext>() == 4);
const _: () = assert!(core::mem::align_of::<SdState>() == 4);
const _: () = assert!(core::mem::align_of::<SdHandle>() == 4);

// Pointer-carrying structs: header sizes hold on the 32-bit (x86) target.
#[cfg(target_pointer_width = "32")]
const _: () = {
    assert!(size_of::<SdBytes>() == 8);
    assert!(size_of::<SdHostApi>() == 28);
    assert!(size_of::<SdLifecycleApi>() == 20);
    assert!(size_of::<SdDispatchApi>() == 24);
    assert!(size_of::<SdCredentialApi>() == 20);
    assert!(offset_of!(SdHostApi, owner) == 8);
    assert!(offset_of!(SdHostApi, lifecycle) == 16);
    assert!(offset_of!(SdHostApi, credentials) == 24);
};

// On 64-bit hosts (tests only) the pointer structs still pack to 4.
#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<SdBytes>() == 12);
    assert!(size_of::<SdHostApi>() == 40);
    assert!(core::mem::align_of::<SdHostApi>() == 4);
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_exactness_is_size_and_version() {
        let h = SdHeader::for_type::<SdState>();
        assert_eq!({ h.size }, 40);
        assert!(h.is_exact::<SdState>());
        assert!(!h.is_exact::<SdContext>());
        let wrong_version = SdHeader {
            size: 40,
            version: 2,
        };
        assert!(!wrong_version.is_exact::<SdState>());
    }

    #[test]
    fn context_field_offsets_match_header() {
        assert_eq!(offset_of!(SdContext, owner), 8);
        assert_eq!(offset_of!(SdContext, principal), 16);
        assert_eq!(offset_of!(SdContext, session), 24);
        assert_eq!(offset_of!(SdContext, revision), 40);
        assert_eq!(offset_of!(SdContext, grant_generation), 48);
        assert_eq!(offset_of!(SdContext, reserved), 60);
        assert_eq!(offset_of!(SdState, epoch), 8);
        assert_eq!(offset_of!(SdState, lifecycle), 32);
    }

    #[test]
    fn result_codes_match_header_enum() {
        let all = [
            SdResult::OK,
            SdResult::INVALID,
            SdResult::VERSION,
            SdResult::STALE,
            SdResult::DENIED,
            SdResult::NOT_READY,
            SdResult::BUSY,
            SdResult::CONFLICT,
            SdResult::CANCELLED,
            SdResult::INDETERMINATE,
            SdResult::RESTART_REQUIRED,
            SdResult::BUFFER_SMALL,
        ];
        for (i, r) in all.iter().enumerate() {
            assert_eq!(r.0 as usize, i);
        }
        assert!(SdResult::OK.is_ok() && !SdResult::BUSY.is_ok());
    }
}
