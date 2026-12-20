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
    let ma8 = Fallback::mask_from_bools_8(&a8);
    let mb8 = Fallback::mask_from_bools_8(&b8);
    let m8 = (!ma8 & mb8) | (ma8 ^ mb8);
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
    let ma16 = Fallback::mask_from_bools_16(&a16);
    let mb16 = Fallback::mask_from_bools_16(&b16);
    let m16 = (!ma16 & mb16) | (ma16 ^ mb16);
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
    let ma32 = Fallback::mask_from_bools_32(&a32);
    let mb32 = Fallback::mask_from_bools_32(&b32);
    let m32 = (!ma32 & mb32) | (ma32 ^ mb32);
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
    let ma64 = Fallback::mask_from_bools_64(&a64);
    let mb64 = Fallback::mask_from_bools_64(&b64);
    let m64 = (!ma64 & mb64) | (ma64 ^ mb64);
    unsafe { Fallback::mask_store_as_bool_64(out64.as_mut_ptr(), m64) };
    assert!(out64[0] == ((!a64[0] & b64[0]) | (a64[0] ^ b64[0])));
}

#[cfg(any(aarch64, x86))]
mod arch_dispatch {
    use core::cell::Cell;
    use core::mem::size_of;

    #[cfg(aarch64)]
    use crate::backend::aarch64::NeonFma as TargetSimd;
    #[cfg(x86)]
    use crate::backend::x86::V2 as TargetSimd;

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

#[kani::proof]
fn verify_saturate_f32_i32_and_f64_i64() {
    // For any `f32`/`f64` input and arbitrary hardware instruction output
    // (`junk32`/`junk64`) on out-of-range or NaN lanes, `saturate_f32_i32` and
    // `saturate_f64_i64` must match Rust's saturating `as i32`/`as i64`.
    // In-range lanes pass `converted` through unchanged, which is why the same
    // saturation covers both truncating and round-to-nearest callers.
    let x32: [f32; 2] = kani::any();
    let junk32: [i32; 2] = kani::any();
    let converted32 = [
        if x32[0] >= -2147483648.0 && x32[0] < 2147483648.0 {
            x32[0] as i32
        } else {
            junk32[0]
        },
        if x32[1] >= -2147483648.0 && x32[1] < 2147483648.0 {
            x32[1] as i32
        } else {
            junk32[1]
        },
    ];
    let res32: [i32; 2] = bytemuck::cast(crate::backend::saturate_f32_i32::<Fallback>(
        bytemuck::cast(x32),
        bytemuck::cast(converted32),
    ));
    assert!(res32[0] == x32[0] as i32);
    assert!(res32[1] == x32[1] as i32);

    let x64: f64 = kani::any();
    let junk64: i64 = kani::any();
    let converted64 = if x64 >= -9223372036854775808.0 && x64 < 9223372036854775808.0 {
        x64 as i64
    } else {
        junk64
    };
    let res64: i64 = bytemuck::cast(crate::backend::saturate_f64_i64::<Fallback>(
        x64.to_bits(),
        converted64 as u64,
    ));
    assert!(res64 == x64 as i64);
}

#[kani::proof]
fn verify_i64_to_f64_bit_hack() {
    let x: i64 = kani::any();
    let got = f64::from_bits(crate::backend::i64_to_f64::<Fallback>(x as u64));
    let expected = x as f64;
    assert!(got.to_bits() == expected.to_bits());
}

#[kani::proof]
fn verify_f64_to_i64_emulated() {
    let x: f64 = kani::any();
    let got = crate::backend::f64_to_i64::<Fallback>(x.to_bits()) as i64;
    #[cfg(feature = "std")]
    let expected = x.round_ties_even() as i64;
    // Under `no_std` (compile-checked only in CI), fall back to the crate's own
    // soft-rounding helper since `f64::round_ties_even` lives in `std`.
    #[cfg(not(feature = "std"))]
    let expected = crate::backend::RoundTiesEven::round_ties_even_soft(x) as i64;
    assert!(got == expected);
}

#[cfg(feature = "std")]
#[kani::proof]
fn verify_round_ties_even_soft() {
    let x32: f32 = kani::any();
    let got32 = crate::backend::RoundTiesEven::round_ties_even_soft(x32);
    let expected32 = x32.round_ties_even();
    if expected32.is_nan() {
        assert!(got32.is_nan());
    } else {
        assert!(got32.to_bits() == expected32.to_bits());
    }

    let x64: f64 = kani::any();
    let got64 = crate::backend::RoundTiesEven::round_ties_even_soft(x64);
    let expected64 = x64.round_ties_even();
    if expected64.is_nan() {
        assert!(got64.is_nan());
    } else {
        assert!(got64.to_bits() == expected64.to_bits());
    }
}

#[kani::proof]
fn verify_fallback_select_and_mask_reduce() {
    // 8-bit lanes
    let m8_raw: [u8; 8] = kani::any();
    let t8: [u8; 8] = kani::any();
    let f8: [u8; 8] = kani::any();
    let m8: <Fallback as Simd>::Mask8 = bytemuck::cast(m8_raw);
    let s8: [u8; 8] = bytemuck::cast(Fallback::select_8(
        m8,
        bytemuck::cast(t8),
        bytemuck::cast(f8),
    ));
    let mut any8 = false;
    let mut all8 = true;
    for i in 0..8 {
        let bit = m8_raw[i] & 1 != 0;
        assert!(s8[i] == if bit { t8[i] } else { f8[i] });
        any8 |= bit;
        all8 &= bit;
    }
    assert!(Fallback::mask_any_8(m8) == any8);
    assert!(Fallback::mask_all_8(m8) == all8);

    // 16-bit lanes
    let m16_raw: [u8; 4] = kani::any();
    let t16: [u16; 4] = kani::any();
    let f16_v: [u16; 4] = kani::any();
    let m16: <Fallback as Simd>::Mask16 = bytemuck::cast(m16_raw);
    let s16: [u16; 4] = bytemuck::cast(Fallback::select_16(
        m16,
        bytemuck::cast(t16),
        bytemuck::cast(f16_v),
    ));
    let mut any16 = false;
    let mut all16 = true;
    for i in 0..4 {
        let bit = m16_raw[i] & 1 != 0;
        assert!(s16[i] == if bit { t16[i] } else { f16_v[i] });
        any16 |= bit;
        all16 &= bit;
    }
    assert!(Fallback::mask_any_16(m16) == any16);
    assert!(Fallback::mask_all_16(m16) == all16);

    // 32-bit lanes
    let m32_raw: [u8; 2] = kani::any();
    let t32: [u32; 2] = kani::any();
    let f32_v: [u32; 2] = kani::any();
    let m32: <Fallback as Simd>::Mask32 = bytemuck::cast(m32_raw);
    let s32: [u32; 2] = bytemuck::cast(Fallback::select_32(
        m32,
        bytemuck::cast(t32),
        bytemuck::cast(f32_v),
    ));
    let mut any32 = false;
    let mut all32 = true;
    for i in 0..2 {
        let bit = m32_raw[i] & 1 != 0;
        assert!(s32[i] == if bit { t32[i] } else { f32_v[i] });
        any32 |= bit;
        all32 &= bit;
    }
    assert!(Fallback::mask_any_32(m32) == any32);
    assert!(Fallback::mask_all_32(m32) == all32);

    // 64-bit lane
    let m64_raw: [u8; 1] = kani::any();
    let t64: u64 = kani::any();
    let f64_v: u64 = kani::any();
    let m64: <Fallback as Simd>::Mask64 = bytemuck::cast(m64_raw);
    let s64 = Fallback::select_64(m64, t64, f64_v);
    let bit64 = m64_raw[0] & 1 != 0;
    assert!(s64 == if bit64 { t64 } else { f64_v });
    assert!(Fallback::mask_any_64(m64) == bit64);
    assert!(Fallback::mask_all_64(m64) == bit64);
}

#[kani::proof]
fn verify_fallback_dot_i8() {
    let a: [[i8; 4]; 2] = kani::any();
    let b: [[i8; 4]; 2] = kani::any();
    let acc: [i32; 2] = kani::any();
    let got: [i32; 2] = bytemuck::cast(Fallback::dot_i8(
        bytemuck::cast(a),
        bytemuck::cast(b),
        bytemuck::cast(acc),
    ));
    for k in 0..2 {
        let sum = (a[k][0] as i32) * (b[k][0] as i32)
            + (a[k][1] as i32) * (b[k][1] as i32)
            + (a[k][2] as i32) * (b[k][2] as i32)
            + (a[k][3] as i32) * (b[k][3] as i32);
        assert!(got[k] == acc[k].wrapping_add(sum));
    }
}

#[kani::proof]
fn verify_widen_narrow_and_shift_lanes() {
    // u8 <-> u16: widen and arbitrary truncating narrow
    let a8: [u8; 8] = kani::any();
    let [lo16, hi16] = crate::backend::widen_lanes::<Fallback, u8>(bytemuck::cast(a8));
    let lo16_arr: [u16; 4] = bytemuck::cast(lo16);
    let hi16_arr: [u16; 4] = bytemuck::cast(hi16);
    for i in 0..4 {
        assert!(lo16_arr[i] == a8[i] as u16);
        assert!(hi16_arr[i] == a8[4 + i] as u16);
    }
    let w16_lo: [u16; 4] = kani::any();
    let w16_hi: [u16; 4] = kani::any();
    let n8: [u8; 8] = bytemuck::cast(crate::backend::narrow_lanes::<Fallback, u8>(
        bytemuck::cast(w16_lo),
        bytemuck::cast(w16_hi),
    ));
    for i in 0..4 {
        assert!(n8[i] == w16_lo[i] as u8);
        assert!(n8[4 + i] == w16_hi[i] as u8);
    }

    // i16 <-> i32: widen and arbitrary truncating narrow
    let a16: [i16; 4] = kani::any();
    let [lo32, hi32] = crate::backend::widen_lanes::<Fallback, i16>(bytemuck::cast(a16));
    let lo32_arr: [i32; 2] = bytemuck::cast(lo32);
    let hi32_arr: [i32; 2] = bytemuck::cast(hi32);
    for i in 0..2 {
        assert!(lo32_arr[i] == a16[i] as i32);
        assert!(hi32_arr[i] == a16[2 + i] as i32);
    }
    let w32_lo: [i32; 2] = kani::any();
    let w32_hi: [i32; 2] = kani::any();
    let n16: [i16; 4] = bytemuck::cast(crate::backend::narrow_lanes::<Fallback, i16>(
        bytemuck::cast(w32_lo),
        bytemuck::cast(w32_hi),
    ));
    for i in 0..2 {
        assert!(n16[i] == w32_lo[i] as i16);
        assert!(n16[2 + i] == w32_hi[i] as i16);
    }

    // i32 <-> i64: widen and arbitrary truncating narrow
    let a32: [i32; 2] = kani::any();
    let [lo64, hi64] = crate::backend::widen_lanes::<Fallback, i32>(bytemuck::cast(a32));
    assert!(lo64 as i64 == a32[0] as i64);
    assert!(hi64 as i64 == a32[1] as i64);
    let w64_lo: i64 = kani::any();
    let w64_hi: i64 = kani::any();
    let n32: [i32; 2] = bytemuck::cast(crate::backend::narrow_lanes::<Fallback, i32>(
        w64_lo as u64,
        w64_hi as u64,
    ));
    assert!(n32[0] == w64_lo as i32 && n32[1] == w64_hi as i32);

    // Real `Simd::shl_lanes_u16` and `Simd::shr_lanes_i16` default impls (which
    // delegate to `shift_lanes` with wrapping shifts).
    let vals_u16: [u16; 4] = kani::any();
    let counts_u16: [u16; 4] = kani::any();
    let shl_u16: [u16; 4] = bytemuck::cast(Fallback::shl_lanes_u16(
        bytemuck::cast(vals_u16),
        bytemuck::cast(counts_u16),
    ));
    for i in 0..4 {
        assert!(shl_u16[i] == vals_u16[i].wrapping_shl(counts_u16[i] as u32));
    }

    let vals_i16: [i16; 4] = kani::any();
    let counts_i16: [i16; 4] = kani::any();
    let shr_i16: [i16; 4] = bytemuck::cast(Fallback::shr_lanes_i16(
        bytemuck::cast(vals_i16),
        bytemuck::cast(counts_i16),
    ));
    for i in 0..4 {
        assert!(shr_i16[i] == vals_i16[i].wrapping_shr(counts_i16[i] as u32));
    }
}
