//! Small numeric and memory-accounting helpers shared by all modules.
//!
//! These helpers keep 32-bit hygiene in one place: lossy conversions are
//! explicit and saturate, and byte counts never overflow `usize` on `i686`.

/// Reports the heap memory a buffer owns, in bytes.
///
/// The value uses capacity, not length, because capacity is what stays
/// reserved in the 32-bit address space between ticks.
pub trait HeapBytes {
    /// Heap bytes owned by `self`.
    fn heap_bytes(&self) -> u64;
}

impl<T> HeapBytes for Vec<T> {
    fn heap_bytes(&self) -> u64 {
        (self.capacity() as u64).saturating_mul(std::mem::size_of::<T>() as u64)
    }
}

impl<T> HeapBytes for std::collections::BinaryHeap<T> {
    fn heap_bytes(&self) -> u64 {
        (self.capacity() as u64).saturating_mul(std::mem::size_of::<T>() as u64)
    }
}

/// Converts bytes to mebibytes for reports.
#[must_use]
pub fn bytes_to_mib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

/// Converts a length or index to `u32`.
///
/// Returns `None` when the value does not fit, or when it equals `u32::MAX`,
/// which the crate reserves as the "no slot" sentinel.
#[must_use]
pub fn to_u32(value: usize) -> Option<u32> {
    u32::try_from(value).ok().filter(|&v| v != u32::MAX)
}

/// Rounds a float to `u32`, saturating at both ends. `NaN` becomes 0.
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn f32_to_u32_sat(value: f32) -> u32 {
    // `as` from float to int saturates and maps NaN to 0 since Rust 1.45.
    value.round() as u32
}

/// Rounds a float to `u16`, saturating at both ends. `NaN` becomes 0.
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn f32_to_u16_sat(value: f32) -> u16 {
    value.round() as u16
}

/// Rounds a float to `i32`, saturating at both ends. `NaN` becomes 0.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn f32_to_i32_sat(value: f32) -> i32 {
    value.round() as i32
}

/// Narrows a `u32` to `u16`, saturating at `u16::MAX`.
#[must_use]
pub fn u32_to_u16_sat(value: u32) -> u16 {
    u16::try_from(value).unwrap_or(u16::MAX)
}

/// Narrows a `u64` to `u32`, saturating at `u32::MAX`.
#[must_use]
pub fn u64_to_u32_sat(value: u64) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conversions_saturate() {
        assert_eq!(f32_to_u32_sat(-5.0), 0);
        assert_eq!(f32_to_u32_sat(f32::NAN), 0);
        assert_eq!(f32_to_u32_sat(1e20), u32::MAX);
        assert_eq!(f32_to_u16_sat(70_000.0), u16::MAX);
        assert_eq!(u32_to_u16_sat(70_000), u16::MAX);
        assert_eq!(u64_to_u32_sat(u64::MAX), u32::MAX);
        assert_eq!(to_u32(u32::MAX as usize), None);
        assert_eq!(to_u32(7), Some(7));
    }

    #[test]
    fn heap_bytes_uses_capacity() {
        let v: Vec<u32> = Vec::with_capacity(10);
        assert_eq!(v.heap_bytes(), 40);
    }
}
