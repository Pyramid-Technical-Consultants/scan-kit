//! Heap-canary allocator for hunting wasm memory corruption.
//!
//! The wasm heap has no guard pages, so an out-of-bounds write only surfaces
//! later, when dlmalloc's `validate_size` trips over the clobbered chunk header
//! of an unrelated victim allocation. That crash names the victim, never the
//! culprit. This wrapper puts a magic header and 32-byte guard bands around
//! every allocation and checks them on free, which identifies *which*
//! allocation was overflowed and whether the write ran past its front or back.
//!
//! Diagnostic use only — it costs 80+ bytes and two scans per allocation.
//! Build the wasm with it explicitly:
//!
//! ```sh
//! cargo build -p scan-kit-plot --target wasm32-unknown-unknown --release \
//!   --features canary-heap
//! ```
//!
//! or `npm run wasm:canary` in `apps/desktop`. Allocations aligned past 16
//! bytes pass straight through to the system allocator; they are rare in
//! practice and keeping them out keeps the layout arithmetic simple.

use std::alloc::{GlobalAlloc, Layout, System};

const ALIGN: usize = 16;
const HEADER: usize = 16;
const GUARD: usize = 32;
const PREFIX: usize = HEADER + GUARD;
const MAGIC: u64 = 0xC0FF_EE11_CA11_AB1E;
const FILL: u8 = 0x5A;

pub struct CanaryAlloc;

fn total_layout(size: usize) -> Option<Layout> {
    let total = PREFIX
        .checked_add(size)?
        .checked_add(GUARD)?
        .checked_add(ALIGN - 1)?
        & !(ALIGN - 1);
    Layout::from_size_align(total, ALIGN).ok()
}

/// Panics with the allocation size, which guard was hit, and the first bad
/// offset when the band around `base` no longer holds the written pattern.
///
/// # Safety
/// `base` must be a live allocation from this allocator for `size` bytes.
unsafe fn check(base: *const u8, size: usize) {
    unsafe {
        if base.cast::<u64>().read_unaligned() != MAGIC {
            panic!(
                "heap canary: allocation of {size} bytes lost its header — \
                 the memory before it was overwritten or it was freed twice"
            );
        }
        if base.add(8).cast::<u64>().read_unaligned() != size as u64 {
            panic!("heap canary: allocation of {size} bytes has a clobbered size field");
        }
        for offset in 0..GUARD {
            if base.add(HEADER + offset).read() != FILL {
                panic!(
                    "heap canary: front guard of a {size}-byte allocation \
                     overwritten at -{} bytes from its start",
                    GUARD - offset
                );
            }
        }
        let rear = base.add(PREFIX + size);
        for offset in 0..GUARD {
            if rear.add(offset).read() != FILL {
                panic!(
                    "heap canary: rear guard of a {size}-byte allocation \
                     overwritten at +{offset} bytes past its end"
                );
            }
        }
    }
}

// The writes below stay inside one larger System allocation, so the guard
// pokes never touch memory outside the block. `check` runs on free, before
// the bytes go back — the earliest point safe Rust can observe the clobber.
unsafe impl GlobalAlloc for CanaryAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.align() > ALIGN {
            return unsafe { System.alloc(layout) };
        }
        let Some(total) = total_layout(layout.size()) else {
            return std::ptr::null_mut();
        };
        let base = unsafe { System.alloc(total) };
        if base.is_null() {
            return base;
        }
        unsafe {
            std::ptr::write(base.cast::<u64>(), MAGIC);
            std::ptr::write(base.add(8).cast::<u64>(), layout.size() as u64);
            std::ptr::write_bytes(base.add(HEADER), FILL, GUARD);
            let user = base.add(PREFIX);
            std::ptr::write_bytes(user.add(layout.size()), FILL, GUARD);
            user
        }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if layout.align() > ALIGN {
            return unsafe { System.dealloc(ptr, layout) };
        }
        unsafe {
            let base = ptr.sub(PREFIX);
            check(base, layout.size());
            if let Some(total) = total_layout(layout.size()) {
                System.dealloc(base, total);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout(size: usize) -> Layout {
        Layout::from_size_align(size, 8).unwrap()
    }

    #[test]
    fn allocations_round_trip_and_stay_aligned() {
        let alloc = CanaryAlloc;
        for size in [1, 7, 16, 100, 4096] {
            let layout = layout(size);
            unsafe {
                let ptr = alloc.alloc(layout);
                assert!(!ptr.is_null());
                assert_eq!(ptr as usize % 16, 0, "{size}-byte user pointer");
                std::ptr::write_bytes(ptr, 0xFF, size);
                alloc.dealloc(ptr, layout);
            }
        }
    }

    // A panicking dealloc never ran the real free, so the block is still ours
    // to repair and release. A dealloc that did not panic already freed it.
    #[test]
    fn a_rear_guard_write_panics_naming_the_size() {
        let alloc = CanaryAlloc;
        let layout = layout(64);
        unsafe {
            let ptr = alloc.alloc(layout);
            // One byte past the user region is inside this allocator's own
            // guard band, so the poke itself touches only our memory.
            ptr.add(64).write(0);
            let hit = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                alloc.dealloc(ptr, layout);
            }));
            if hit.is_ok() {
                panic!("rear guard overwrite was not detected");
            }
            ptr.add(64).write(FILL);
            alloc.dealloc(ptr, layout);
        }
    }

    #[test]
    fn a_front_guard_write_panics() {
        let alloc = CanaryAlloc;
        let layout = layout(32);
        unsafe {
            let ptr = alloc.alloc(layout);
            ptr.sub(1).write(0);
            let hit = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                alloc.dealloc(ptr, layout);
            }));
            if hit.is_ok() {
                panic!("front guard overwrite was not detected");
            }
            ptr.sub(1).write(FILL);
            alloc.dealloc(ptr, layout);
        }
    }

    #[test]
    fn overaligned_allocations_pass_through() {
        let alloc = CanaryAlloc;
        let layout = Layout::from_size_align(64, 64).unwrap();
        unsafe {
            let ptr = alloc.alloc(layout);
            assert!(!ptr.is_null());
            assert_eq!(ptr as usize % 64, 0);
            alloc.dealloc(ptr, layout);
        }
    }
}
