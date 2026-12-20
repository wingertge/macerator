use core::mem::{align_of, size_of};

use bytemuck::Zeroable;
use half::{bf16, f16};

use crate::{backend::scalar::Fallback, vload_partial, vstore_partial, Scalar, Simd, Vector};

#[repr(align(8))]
struct AlignedBuf<const N: usize>([u8; N]);

fn verify_lanes_and_pod<T: Scalar>() {
    assert!(T::lanes::<Fallback>() * size_of::<T>() == size_of::<u64>());

    let z = Vector::<Fallback, T>::zeroed();
    let z_bytes = bytemuck::bytes_of(&z);
    for i in 0..8 {
        assert!(z_bytes[i] == 0);
    }

    let raw: [u8; 8] = kani::any();
    let v: Vector<Fallback, T> = bytemuck::cast(raw);
    let v_bytes = bytemuck::bytes_of(&v);
    for i in 0..8 {
        assert!(v_bytes[i] == raw[i]);
    }
}

#[kani::proof]
fn verify_vector_lanes_and_pod() {
    verify_lanes_and_pod::<u8>();
    verify_lanes_and_pod::<i8>();
    verify_lanes_and_pod::<u16>();
    verify_lanes_and_pod::<i16>();
    verify_lanes_and_pod::<f16>();
    verify_lanes_and_pod::<bf16>();
    verify_lanes_and_pod::<u32>();
    verify_lanes_and_pod::<i32>();
    verify_lanes_and_pod::<f32>();
    verify_lanes_and_pod::<u64>();
    verify_lanes_and_pod::<i64>();
    verify_lanes_and_pod::<f64>();
}

fn verify_partial_load_for<T: Scalar>() {
    let lanes = T::lanes::<Fallback>();
    let elem = size_of::<T>();
    let n: usize = kani::any();
    let k = n.min(lanes);
    let byte_len = k * elem;

    // Place the `byte_len` readable bytes flush against the end of an 8-byte
    // aligned buffer so any out-of-bounds read even 1 byte past `min(n, lanes)`
    // elements fails CBMC's pointer bounds check. `start = 9 - byte_len` is
    // misaligned to 8 bytes whenever `byte_len != 1`.
    let buf = AlignedBuf::<9>(kani::any());
    let start = buf.0.len() - byte_len;
    let ptr = buf.0[start..].as_ptr().cast::<T>();

    let loaded = unsafe { vload_partial::<Fallback, T>(ptr, n) };
    let out = bytemuck::bytes_of(&loaded);
    for i in 0..8 {
        if i < byte_len {
            assert!(out[i] == buf.0[start + i]);
        } else {
            assert!(out[i] == 0);
        }
    }
}

fn verify_partial_store_for<T: Scalar>() {
    let lanes = T::lanes::<Fallback>();
    let elem = size_of::<T>();
    let n: usize = kani::any();
    let k = n.min(lanes);
    let byte_len = k * elem;

    let raw: [u8; 8] = kani::any();
    let v: Vector<Fallback, T> = bytemuck::cast(raw);

    // Place the `byte_len` writable bytes flush against the end of `buf` so any
    // write past `min(n, lanes)` elements fails CBMC's bounds check, and verify
    // the leading guard bytes are untouched.
    let sentinel: u8 = kani::any();
    let mut buf = AlignedBuf([sentinel; 9]);
    let start = buf.0.len() - byte_len;
    let ptr = buf.0[start..].as_mut_ptr().cast::<T>();

    unsafe { vstore_partial::<Fallback, T>(ptr, v, n) };

    for i in 0..9 {
        if i < start {
            assert!(buf.0[i] == sentinel);
        } else {
            assert!(buf.0[i] == raw[i - start]);
        }
    }
}

#[kani::proof]
fn verify_vload_partial_8bit() {
    verify_partial_load_for::<u8>();
    verify_partial_load_for::<i8>();
}

#[kani::proof]
fn verify_vload_partial_16bit() {
    verify_partial_load_for::<u16>();
    verify_partial_load_for::<i16>();
    verify_partial_load_for::<f16>();
    verify_partial_load_for::<bf16>();
}

#[kani::proof]
fn verify_vload_partial_32bit() {
    verify_partial_load_for::<u32>();
    verify_partial_load_for::<i32>();
    verify_partial_load_for::<f32>();
}

#[kani::proof]
fn verify_vload_partial_64bit() {
    verify_partial_load_for::<u64>();
    verify_partial_load_for::<i64>();
    verify_partial_load_for::<f64>();
}

#[kani::proof]
fn verify_vstore_partial_8bit() {
    verify_partial_store_for::<u8>();
    verify_partial_store_for::<i8>();
}

#[kani::proof]
fn verify_vstore_partial_16bit() {
    verify_partial_store_for::<u16>();
    verify_partial_store_for::<i16>();
    verify_partial_store_for::<f16>();
    verify_partial_store_for::<bf16>();
}

#[kani::proof]
fn verify_vstore_partial_32bit() {
    verify_partial_store_for::<u32>();
    verify_partial_store_for::<i32>();
    verify_partial_store_for::<f32>();
}

#[kani::proof]
fn verify_vstore_partial_64bit() {
    verify_partial_store_for::<u64>();
    verify_partial_store_for::<i64>();
    verify_partial_store_for::<f64>();
}

#[kani::proof]
fn verify_vector_load_store_and_align_to_u32() {
    let data: [u32; 7] = kani::any();
    let start: usize = kani::any();
    let end: usize = kani::any();
    kani::assume(start <= end && end <= data.len());

    let slice = &data[start..end];
    let (head, mid, tail) = u32::align_to::<Fallback>(slice);
    let lanes = u32::lanes::<Fallback>();
    let align_off = slice
        .as_ptr()
        .align_offset(align_of::<Vector<Fallback, u32>>());

    // Verify completeness and pin std's current maximal `slice::align_to` split
    // so the proof cannot pass vacuously on `(slice, &[], &[])`.
    assert!(head.len() == align_off.min(slice.len()));
    assert!(mid.len() == (slice.len() - head.len()) / lanes);
    assert!(tail.len() == (slice.len() - head.len()) % lanes);
    assert!(
        mid.as_ptr()
            .align_offset(align_of::<Vector<Fallback, u32>>())
            == 0
    );

    for i in 0..7 {
        if i < head.len() {
            assert!(head[i] == slice[i]);
        }
    }

    let mut idx = head.len();
    for i in 0..4 {
        if i < mid.len() {
            let mut unpacked = [0u32; 2];
            mid[i].store(&mut unpacked);
            assert!(unpacked[0] == slice[idx]);
            assert!(unpacked[1] == slice[idx + 1]);
            idx += lanes;
        }
    }

    for i in 0..7 {
        if i < tail.len() {
            assert!(tail[i] == slice[idx + i]);
        }
    }

    if slice.len() >= lanes {
        let loaded = Vector::<Fallback, u32>::load(slice);
        let mut out = [0u32; 2];
        loaded.store(&mut out);
        assert!(out[0] == slice[0]);
        assert!(out[1] == slice[1]);
    }
}

#[kani::proof]
fn verify_align_to_u8() {
    let data = AlignedBuf::<19>(kani::any());
    let start: usize = kani::any();
    let end: usize = kani::any();
    kani::assume(start <= end && end <= data.0.len());

    let slice = &data.0[start..end];
    let (head, mid, tail) = u8::align_to::<Fallback>(slice);
    let lanes = u8::lanes::<Fallback>();
    let align_off = slice
        .as_ptr()
        .align_offset(align_of::<Vector<Fallback, u8>>());

    // Pin std's current maximal `slice::align_to` split so the proof cannot
    // pass vacuously on `(slice, &[], &[])`.
    assert!(head.len() == align_off.min(slice.len()));
    assert!(mid.len() == (slice.len() - head.len()) / lanes);
    assert!(tail.len() == (slice.len() - head.len()) % lanes);
    assert!(
        mid.as_ptr()
            .align_offset(align_of::<Vector<Fallback, u8>>())
            == 0
    );

    for i in 0..19 {
        if i < head.len() {
            assert!(head[i] == slice[i]);
        }
    }

    let mut idx = head.len();
    for i in 0..3 {
        if i < mid.len() {
            let mut unpacked = [0u8; 8];
            mid[i].store(&mut unpacked);
            for j in 0..8 {
                assert!(unpacked[j] == slice[idx + j]);
            }
            idx += lanes;
        }
    }

    for i in 0..19 {
        if i < tail.len() {
            assert!(tail[i] == slice[idx + i]);
        }
    }
}

#[kani::proof]
fn verify_fallback_load_store_halves() {
    // `&low_src.0[1..]` is misaligned to 8 bytes (offset 1 from an 8-byte aligned base).
    // `load_low` must only read 4 bytes and zero the upper 4 bytes.
    let low_src = AlignedBuf::<5>(kani::any());
    let low = unsafe { Fallback::load_low::<u8>(low_src.0[1..].as_ptr()) };
    let low_bytes = bytemuck::bytes_of(&low);
    for i in 0..4 {
        assert!(low_bytes[i] == low_src.0[1 + i]);
        assert!(low_bytes[4 + i] == 0);
    }

    // `load_high` takes a misaligned pointer to an 8-byte allocation, loads
    // bytes 4..8 into the upper half, and zeroes bytes 0..4.
    let high_src = AlignedBuf::<9>(kani::any());
    let high = unsafe { Fallback::load_high::<u8>(high_src.0[1..].as_ptr()) };
    let high_bytes = bytemuck::bytes_of(&high);
    for i in 0..4 {
        assert!(high_bytes[i] == 0);
        assert!(high_bytes[4 + i] == high_src.0[5 + i]);
    }

    let raw: [u8; 8] = kani::any();
    let v: Vector<Fallback, u8> = bytemuck::cast(raw);
    let sentinel: u8 = kani::any();

    // `store_low` writes only bytes 0..4 (flush at end of buffer to catch OOB).
    let mut dst_low = AlignedBuf([sentinel; 5]);
    unsafe { Fallback::store_low::<u8>(dst_low.0[1..].as_mut_ptr(), v) };
    assert!(dst_low.0[0] == sentinel);
    for i in 0..4 {
        assert!(dst_low.0[1 + i] == raw[i]);
    }

    // `store_high` writes only bytes 4..8 and leaves 0..4 and trailing byte intact.
    let mut dst_high = AlignedBuf([sentinel; 10]);
    unsafe { Fallback::store_high::<u8>(dst_high.0[1..].as_mut_ptr(), v) };
    for i in 0..5 {
        assert!(dst_high.0[i] == sentinel);
    }
    for i in 0..4 {
        assert!(dst_high.0[5 + i] == raw[4 + i]);
    }
    assert!(dst_high.0[9] == sentinel);
}

#[kani::proof]
fn verify_fallback_mask_store_as_bool_and_ops() {
    // 8-bit masks (8 lanes): arbitrary bytes and boolean algebra round-trip.
    let raw8: [u8; 8] = kani::any();
    let mask8: <Fallback as Simd>::Mask8 = bytemuck::cast(raw8);
    let mut out8 = [false; 8];
    unsafe { Fallback::mask_store_as_bool_8(out8.as_mut_ptr(), mask8) };
    for i in 0..8 {
        assert!(out8[i] == (raw8[i] & 1 != 0));
    }
    let a8: [bool; 8] = kani::any();
    let b8: [bool; 8] = kani::any();
    let m8 = (!Fallback::mask_from_bools_8(&a8) & Fallback::mask_from_bools_8(&b8))
        | (Fallback::mask_from_bools_8(&a8) ^ Fallback::mask_from_bools_8(&b8));
    unsafe { Fallback::mask_store_as_bool_8(out8.as_mut_ptr(), m8) };
    for i in 0..8 {
        assert!(out8[i] == ((!a8[i] & b8[i]) | (a8[i] ^ b8[i])));
    }

    // 16-bit masks (4 lanes)
    let raw16: [u8; 4] = kani::any();
    let mask16: <Fallback as Simd>::Mask16 = bytemuck::cast(raw16);
    let mut out16 = [false; 4];
    unsafe { Fallback::mask_store_as_bool_16(out16.as_mut_ptr(), mask16) };
    for i in 0..4 {
        assert!(out16[i] == (raw16[i] & 1 != 0));
    }
    let a16: [bool; 4] = kani::any();
    let b16: [bool; 4] = kani::any();
    let m16 = (!Fallback::mask_from_bools_16(&a16) & Fallback::mask_from_bools_16(&b16))
        | (Fallback::mask_from_bools_16(&a16) ^ Fallback::mask_from_bools_16(&b16));
    unsafe { Fallback::mask_store_as_bool_16(out16.as_mut_ptr(), m16) };
    for i in 0..4 {
        assert!(out16[i] == ((!a16[i] & b16[i]) | (a16[i] ^ b16[i])));
    }

    // 32-bit masks (2 lanes)
    let raw32: [u8; 2] = kani::any();
    let mask32: <Fallback as Simd>::Mask32 = bytemuck::cast(raw32);
    let mut out32 = [false; 2];
    unsafe { Fallback::mask_store_as_bool_32(out32.as_mut_ptr(), mask32) };
    for i in 0..2 {
        assert!(out32[i] == (raw32[i] & 1 != 0));
    }
    let a32: [bool; 2] = kani::any();
    let b32: [bool; 2] = kani::any();
    let m32 = (!Fallback::mask_from_bools_32(&a32) & Fallback::mask_from_bools_32(&b32))
        | (Fallback::mask_from_bools_32(&a32) ^ Fallback::mask_from_bools_32(&b32));
    unsafe { Fallback::mask_store_as_bool_32(out32.as_mut_ptr(), m32) };
    for i in 0..2 {
        assert!(out32[i] == ((!a32[i] & b32[i]) | (a32[i] ^ b32[i])));
    }

    // 64-bit masks (1 lane)
    let raw64: [u8; 1] = kani::any();
    let mask64: <Fallback as Simd>::Mask64 = bytemuck::cast(raw64);
    let mut out64 = [false; 1];
    unsafe { Fallback::mask_store_as_bool_64(out64.as_mut_ptr(), mask64) };
    assert!(out64[0] == (raw64[0] & 1 != 0));
    let a64: [bool; 1] = kani::any();
    let b64: [bool; 1] = kani::any();
    let m64 = (!Fallback::mask_from_bools_64(&a64) & Fallback::mask_from_bools_64(&b64))
        | (Fallback::mask_from_bools_64(&a64) ^ Fallback::mask_from_bools_64(&b64));
    unsafe { Fallback::mask_store_as_bool_64(out64.as_mut_ptr(), m64) };
    assert!(out64[0] == ((!a64[0] & b64[0]) | (a64[0] ^ b64[0])));
}

#[cfg(any(aarch64, x86))]
mod arch_dispatch {
    use core::cell::Cell;
    use core::mem::size_of;

    use half::{bf16, f16};

    #[cfg(aarch64)]
    use crate::backend::aarch64::NeonFma as TargetSimd;
    #[cfg(x86)]
    use crate::backend::x86::V2 as TargetSimd;
    use crate::{Scalar, Simd};

    const FASTCALL_LIMIT: usize = 8 * size_of::<usize>();

    #[repr(C)]
    struct Padded {
        a: u8,
        b: u64,
        c: u8,
    }

    #[repr(align(32))]
    struct OverAligned {
        x: u32,
        y: u64,
    }

    struct DropTracker<'a> {
        drops: &'a Cell<u32>,
        val: u32,
    }

    impl Drop for DropTracker<'_> {
        fn drop(&mut self) {
            self.drops.set(self.drops.get() + 1);
        }
    }

    fn verify_target_lanes<T: Scalar>() {
        assert!(
            T::lanes::<TargetSimd>() * size_of::<T>()
                == size_of::<<TargetSimd as Simd>::Register>()
        );
    }

    #[kani::proof]
    fn verify_target_simd_lanes() {
        verify_target_lanes::<u8>();
        verify_target_lanes::<i8>();
        verify_target_lanes::<u16>();
        verify_target_lanes::<i16>();
        verify_target_lanes::<f16>();
        verify_target_lanes::<bf16>();
        verify_target_lanes::<u32>();
        verify_target_lanes::<i32>();
        verify_target_lanes::<f32>();
        verify_target_lanes::<u64>();
        verify_target_lanes::<i64>();
        verify_target_lanes::<f64>();
    }

    #[kani::proof]
    fn verify_run_vectorized_zst_and_padded() {
        // ZST closure (takes the direct `imp` branch)
        let zst_fn = || 42u32;
        assert!(core::mem::size_of_val(&zst_fn) == 0);
        let zst_out = unsafe { TargetSimd::run_vectorized(zst_fn) };
        assert!(zst_out == 42);

        // Small struct with internal padding bytes (takes `imp_fastcall`)
        let a: u8 = kani::any();
        let b: u64 = kani::any();
        let c: u8 = kani::any();
        let padded = Padded { a, b, c };
        let padded_fn = move || {
            let p = padded;
            (p.a, p.b, p.c)
        };
        assert!(core::mem::size_of_val(&padded_fn) == size_of::<Padded>());
        assert!(core::mem::size_of_val(&padded_fn) <= FASTCALL_LIMIT);
        let padded_out = unsafe { TargetSimd::run_vectorized(padded_fn) };
        assert!(padded_out == (a, b, c));
    }

    #[kani::proof]
    fn verify_run_vectorized_overaligned() {
        let x: u32 = kani::any();
        let y: u64 = kani::any();
        let aligned = OverAligned { x, y };
        let aligned_fn = move || {
            assert!((&aligned as *const OverAligned as usize) % 32 == 0);
            (aligned.x, aligned.y)
        };
        assert!(core::mem::align_of_val(&aligned_fn) >= 32);
        assert!(core::mem::size_of_val(&aligned_fn) <= FASTCALL_LIMIT);
        let aligned_out = unsafe { TargetSimd::run_vectorized(aligned_fn) };
        assert!(aligned_out == (x, y));
    }

    #[kani::proof]
    fn verify_run_vectorized_drop_cell_and_boundaries() {
        // Exact-once `Drop` and reference provenance through `imp_fastcall`.
        let drops = Cell::new(0u32);
        let val: u32 = kani::any();
        let tracker = DropTracker { drops: &drops, val };
        let tracked_fn = move || {
            let t = tracker;
            t.val
        };
        assert!(core::mem::size_of_val(&tracked_fn) <= FASTCALL_LIMIT);
        let tracked_out = unsafe { TargetSimd::run_vectorized(tracked_fn) };
        assert!(tracked_out == val);
        assert!(drops.get() == 1);

        // Smoke-test a by-value `!Freeze` (`Cell<u32>`) capture through `imp_fastcall`.
        let cell = Cell::new(val);
        let cell_fn = move || {
            let next = cell.get().wrapping_add(1);
            cell.set(next);
            cell.get()
        };
        assert!(core::mem::size_of_val(&cell_fn) == size_of::<Cell<u32>>());
        assert!(core::mem::size_of_val(&cell_fn) <= FASTCALL_LIMIT);
        let cell_out = unsafe { TargetSimd::run_vectorized(cell_fn) };
        assert!(cell_out == val.wrapping_add(1));

        // Exact fastcall upper bound: `size_of::<F>() == 8 * size_of::<usize>()`.
        let exact: [usize; 8] = kani::any();
        let exact_fn = move || exact[0].wrapping_add(exact[7]);
        assert!(core::mem::size_of_val(&exact_fn) == FASTCALL_LIMIT);
        let exact_out = unsafe { TargetSimd::run_vectorized(exact_fn) };
        assert!(exact_out == exact[0].wrapping_add(exact[7]));

        // One byte over the fastcall limit: takes the direct `imp` branch.
        let over: [u8; FASTCALL_LIMIT + 1] = kani::any();
        let over_fn = move || over[0].wrapping_add(over[FASTCALL_LIMIT]);
        assert!(core::mem::size_of_val(&over_fn) == FASTCALL_LIMIT + 1);
        let over_out = unsafe { TargetSimd::run_vectorized(over_fn) };
        assert!(over_out == over[0].wrapping_add(over[FASTCALL_LIMIT]));
    }
}
