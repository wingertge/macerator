use crate::{
    backend::{Simd, Vector},
    seal::Sealed,
    Mask, MaskOps,
};
use bytemuck::{NoUninit, Pod, Zeroable};
use core::ptr;
use half::{bf16, f16};
use paste::paste;

pub trait Scalar: Sized + Copy + Pod + NoUninit + Default + Send + Sync + Sealed {
    type Mask<S: Simd>: MaskOps;

    fn lanes<S: Simd>() -> usize;

    /// Split `data` into a prefix slice, a middle slice of aligned vectors,
    /// and a suffix slice of leftover elements. As with [`slice::align_to`],
    /// the middle slice is not guaranteed to be maximal.
    #[inline(always)]
    fn align_to<S: Simd>(data: &[Self]) -> (&[Self], &[Vector<S, Self>], &[Self]) {
        bytemuck::pod_align_to(data)
    }
    /// Load a vector from an aligned element pointer. Must be aligned to the
    /// whole vector.
    ///
    /// # Safety
    ///
    /// Same safety requirements as [`read`](std::ptr::read), with the
    /// additional requirement that the entire vector must be aligned and
    /// valid, not just the element at `ptr`.
    unsafe fn vload<S: Simd>(ptr: *const Self) -> Vector<S, Self>;
    /// Load a vector from an unaligned element pointer.
    ///
    /// # Safety
    ///
    /// Same safety requirements as
    /// [`read_unaligned`](std::ptr::read_unaligned), with the additional
    /// requirement that the entire vector must be valid, not just the
    /// element at `ptr`.
    unsafe fn vload_unaligned<S: Simd>(ptr: *const Self) -> Vector<S, Self>;
    /// Load the lower half of a vector from an unaligned element pointer. The
    /// upper half of the result is zeroed.
    ///
    /// # Safety
    ///
    /// Same safety requirements as
    /// [`read_unaligned`](std::ptr::read_unaligned), with the additional
    /// requirement that the lower half of the vector must be valid, not just
    /// the element at `ptr`.
    unsafe fn vload_low<S: Simd>(ptr: *const Self) -> Vector<S, Self>;
    /// Load the upper half of a vector. `ptr` points to the start of the whole
    /// vector, so the half is read from `ptr` plus half the vector width. The
    /// lower half of the result is zeroed.
    ///
    /// # Safety
    ///
    /// Same safety requirements as
    /// [`read_unaligned`](std::ptr::read_unaligned), with the additional
    /// requirement that `ptr` points to the start of a whole vector in one
    /// allocation and the upper half of that vector is valid. The lower half is
    /// not accessed.
    unsafe fn vload_high<S: Simd>(ptr: *const Self) -> Vector<S, Self>;
    /// Store a vector to an aligned element pointer. Must be
    /// aligned to the whole vector.
    ///
    /// # Safety
    ///
    /// Same safety requirements as
    /// [`write`](std::ptr::write), with the additional
    /// requirement that the entire vector must be valid and aligned to the size
    /// of the full vector, not just the element at `ptr`.
    unsafe fn vstore<S: Simd>(ptr: *mut Self, value: Vector<S, Self>);
    /// Store a vector to an unaligned element pointer.
    ///
    /// # Safety
    ///
    /// Same safety requirements as
    /// [`write_unaligned`](std::ptr::write_unaligned), with the additional
    /// requirement that the entire vector must be valid, not just
    /// the element at `ptr`.
    unsafe fn vstore_unaligned<S: Simd>(ptr: *mut Self, value: Vector<S, Self>);
    /// Store the lower half of a vector to an unaligned element pointer.
    ///
    /// # Safety
    ///
    /// Same safety requirements as
    /// [`write_unaligned`](std::ptr::write_unaligned), with the additional
    /// requirement that the lower half of the vector must be valid, not just
    /// the element at `ptr`.
    unsafe fn vstore_low<S: Simd>(ptr: *mut Self, value: Vector<S, Self>);
    /// Store the upper half of a vector. `ptr` points to the start of the whole
    /// vector, so the half is written to `ptr` plus half the vector width.
    ///
    /// # Safety
    ///
    /// Same safety requirements as
    /// [`write_unaligned`](std::ptr::write_unaligned), with the additional
    /// requirement that `ptr` points to the start of a whole vector in one
    /// allocation and the upper half of that vector is valid. The lower half is
    /// not accessed.
    unsafe fn vstore_high<S: Simd>(ptr: *mut Self, value: Vector<S, Self>);

    /// Store a `Mask` as a set of booleans of `lanes` width, converting as
    /// necessary.
    ///
    /// # SAFETY
    /// `out` must be valid for `lanes` contiguous values.
    unsafe fn mask_store_as_bool<S: Simd>(out: *mut bool, mask: Mask<S, Self>);
    /// Converts a slice of booleans to a mask. Slice length must be equal to
    /// `lanes`.
    fn mask_from_bools<S: Simd>(bools: &[bool]) -> Mask<S, Self>;
    /// Create a vector with the scalar `value` in each element.
    fn splat<S: Simd>(self) -> Vector<S, Self>;
}

macro_rules! impl_vectorizable {
    ($ty: ty, $bits: literal) => {
        paste! {
            impl Sealed for $ty {}
            impl Scalar for $ty {
                type Mask<S: Simd> = S::[<Mask $bits>];

                #[inline(always)]
                fn lanes<S: Simd>() -> usize {
                    S::[<lanes $bits>]()
                }

                #[inline(always)]
                unsafe fn vload<S: Simd>(ptr: *const Self) -> Vector<S, Self> {
                    unsafe { S::load(ptr) }
                }
                #[inline(always)]
                unsafe fn vload_unaligned<S: Simd>(ptr: *const Self) -> Vector<S, Self> {
                    unsafe { S::load_unaligned(ptr) }
                }
                #[inline(always)]
                unsafe fn vload_low<S: Simd>(ptr: *const Self) -> Vector<S, Self> {
                    unsafe { S::load_low(ptr) }
                }
                #[inline(always)]
                unsafe fn vload_high<S: Simd>(ptr: *const Self) -> Vector<S, Self> {
                    unsafe { S::load_high(ptr) }
                }
                #[inline(always)]
                unsafe fn vstore<S: Simd>(ptr: *mut Self, value: Vector<S, Self>) {
                    unsafe { S::store(ptr, value) }
                }
                #[inline(always)]
                unsafe fn vstore_unaligned<S: Simd>(ptr: *mut Self, value: Vector<S, Self>) {
                    unsafe { S::store_unaligned(ptr, value) }
                }
                #[inline(always)]
                unsafe fn vstore_low<S: Simd>(ptr: *mut Self, value: Vector<S, Self>) {
                    unsafe { S::store_low(ptr, value) }
                }
                #[inline(always)]
                unsafe fn vstore_high<S: Simd>(ptr: *mut Self, value: Vector<S, Self>) {
                    unsafe { S::store_high(ptr, value) }
                }
                #[inline(always)]
                unsafe fn mask_store_as_bool<S: Simd>(out: *mut bool, mask: Mask<S, Self>) {
                    S::[<mask_store_as_bool_ $bits>](out, *mask);
                }
                #[inline(always)]
                fn mask_from_bools<S: Simd>(bools: &[bool]) -> Mask<S, Self> {
                    Mask(S::[<mask_from_bools_ $bits>](bools))
                }
                #[inline(always)]
                fn splat<S: Simd>(self) -> Vector<S, Self> {
                    S::typed(S::[<splat_ $ty>](self))
                }
            }
        }
    };
}

impl_vectorizable!(u8, 8);
impl_vectorizable!(i8, 8);
impl_vectorizable!(u16, 16);
impl_vectorizable!(i16, 16);
impl_vectorizable!(u32, 32);
impl_vectorizable!(i32, 32);
impl_vectorizable!(f16, 16);
impl_vectorizable!(bf16, 16);
impl_vectorizable!(f32, 32);
impl_vectorizable!(u64, 64);
impl_vectorizable!(i64, 64);
impl_vectorizable!(f64, 64);

/// Load a vector from an aligned element pointer. Must be aligned to the
/// whole vector.
///
/// # Safety
///
/// Same safety requirements as [`read`](std::ptr::read), with the
/// additional requirement that the entire vector must be aligned and
/// valid, not just the element at `ptr`.
#[inline(always)]
pub unsafe fn vload<S: Simd, T: Scalar>(ptr: *const T) -> Vector<S, T> {
    unsafe { T::vload(ptr) }
}
/// Load a vector from an unaligned element pointer.
///
/// # Safety
///
/// Same safety requirements as
/// [`read_unaligned`](std::ptr::read_unaligned), with the additional
/// requirement that the entire vector must be valid, not just the
/// element at `ptr`.
#[inline(always)]
pub unsafe fn vload_unaligned<S: Simd, T: Scalar>(ptr: *const T) -> Vector<S, T> {
    unsafe { T::vload_unaligned(ptr) }
}
/// Load the lower half of a vector from an unaligned element pointer. The
/// upper half of the result is zeroed.
///
/// A half is half the vector's bytes, so with a single 64-bit lane, as on the
/// scalar fallback, it splits the element. `lanes / 2` is 0 there but this
/// still touches the half, so generic code that steps by `lanes / 2` needs to
/// check `lanes > 1` first.
///
/// # Safety
///
/// Same safety requirements as
/// [`read_unaligned`](std::ptr::read_unaligned), with the additional
/// requirement that the lower half of the vector must be valid, not just
/// the element at `ptr`.
#[inline(always)]
pub unsafe fn vload_low<S: Simd, T: Scalar>(ptr: *const T) -> Vector<S, T> {
    unsafe { T::vload_low(ptr) }
}
/// Load the upper half of a vector. `ptr` points to the start of the whole
/// vector, so the half is read from `ptr` plus half the vector width. The
/// lower half of the result is zeroed.
///
/// See [`vload_low`] for vectors with a single lane.
///
/// # Safety
///
/// Same safety requirements as
/// [`read_unaligned`](std::ptr::read_unaligned), with the additional
/// requirement that `ptr` points to the start of a whole vector in one
/// allocation and the upper half of that vector is valid. The lower half is
/// not accessed.
#[inline(always)]
pub unsafe fn vload_high<S: Simd, T: Scalar>(ptr: *const T) -> Vector<S, T> {
    unsafe { T::vload_high(ptr) }
}
/// Store a vector to an aligned element pointer. Must be
/// aligned to the whole vector.
///
/// # Safety
///
/// Same safety requirements as
/// [`write`](std::ptr::write), with the additional
/// requirement that the entire vector must be valid and aligned to the size
/// of the full vector, not just the element at `ptr`.
#[inline(always)]
pub unsafe fn vstore<S: Simd, T: Scalar>(ptr: *mut T, value: Vector<S, T>) {
    unsafe { T::vstore(ptr, value) };
}
/// Store a vector to an unaligned element pointer.
///
/// # Safety
///
/// Same safety requirements as
/// [`write_unaligned`](std::ptr::write_unaligned), with the additional
/// requirement that the entire vector must be valid, not just
/// the element at `ptr`.
#[inline(always)]
pub unsafe fn vstore_unaligned<S: Simd, T: Scalar>(ptr: *mut T, value: Vector<S, T>) {
    unsafe { T::vstore_unaligned(ptr, value) };
}
/// Store the lower half of a vector to an unaligned element pointer.
///
/// See [`vload_low`] for vectors with a single lane.
///
/// # Safety
///
/// Same safety requirements as
/// [`write_unaligned`](std::ptr::write_unaligned), with the additional
/// requirement that the lower half of the vector must be valid, not just
/// the element at `ptr`.
#[inline(always)]
pub unsafe fn vstore_low<S: Simd, T: Scalar>(ptr: *mut T, value: Vector<S, T>) {
    unsafe { T::vstore_low(ptr, value) };
}
/// Store the upper half of a vector. `ptr` points to the start of the whole
/// vector, so the half is written to `ptr` plus half the vector width.
///
/// See [`vload_low`] for vectors with a single lane.
///
/// # Safety
///
/// Same safety requirements as
/// [`write_unaligned`](std::ptr::write_unaligned), with the additional
/// requirement that `ptr` points to the start of a whole vector in one
/// allocation and the upper half of that vector is valid. The lower half is
/// not accessed.
#[inline(always)]
pub unsafe fn vstore_high<S: Simd, T: Scalar>(ptr: *mut T, value: Vector<S, T>) {
    unsafe { T::vstore_high(ptr, value) };
}

/// The bytes a partial load or store of `n` elements touches: no more than
/// `n` elements and no more than a vector.
#[inline(always)]
fn partial_bytes<S: Simd, T: Scalar>(n: usize) -> usize {
    n.min(T::lanes::<S>()) * size_of::<T>()
}

/// Load `min(n, T::lanes::<S>())` elements from `ptr` into the low lanes of a
/// vector. The other lanes are zero, and nothing past them is read.
///
/// # Safety
///
/// `ptr` must be valid for reads of `min(n, T::lanes::<S>())` elements. It
/// need not be aligned.
#[inline(always)]
pub unsafe fn vload_partial<S: Simd, T: Scalar>(ptr: *const T, n: usize) -> Vector<S, T> {
    let bytes = partial_bytes::<S, T>(n);
    let mut buf = S::Register::zeroed();
    let buf = bytemuck::bytes_of_mut(&mut buf);
    // SAFETY: the caller makes `min(n, lanes)` elements at `ptr` readable,
    // which is all `bytes` covers, and `buf` is a whole register.
    unsafe {
        ptr::copy_nonoverlapping(ptr.cast::<u8>(), buf.as_mut_ptr(), bytes);
        T::vload_unaligned(buf.as_ptr().cast())
    }
}

/// Store the first `min(n, T::lanes::<S>())` lanes of `value` to `ptr`, and
/// nothing past them.
///
/// # Safety
///
/// `ptr` must be valid for writes of `min(n, T::lanes::<S>())` elements. It
/// need not be aligned.
#[inline(always)]
pub unsafe fn vstore_partial<S: Simd, T: Scalar>(ptr: *mut T, value: Vector<S, T>, n: usize) {
    let bytes = partial_bytes::<S, T>(n);
    let mut buf = S::Register::zeroed();
    let buf = bytemuck::bytes_of_mut(&mut buf);
    // SAFETY: `buf` is a whole register, and the caller makes `min(n, lanes)`
    // elements at `ptr` writable, which is all `bytes` covers.
    unsafe {
        T::vstore_unaligned(buf.as_mut_ptr().cast(), value);
        ptr::copy_nonoverlapping(buf.as_ptr(), ptr.cast::<u8>(), bytes);
    }
}

impl<S: Simd, T: Scalar> Vector<S, T> {
    /// Load a vector from the first `T::lanes::<S>()` elements of `src`.
    ///
    /// # Panics
    ///
    /// If `src` is shorter than `T::lanes::<S>()`.
    #[inline(always)]
    pub fn load(src: &[T]) -> Self {
        assert!(src.len() >= T::lanes::<S>(), "slice shorter than a vector");
        // SAFETY: `src` holds at least a whole vector.
        unsafe { T::vload_unaligned(src.as_ptr()) }
    }

    /// Store every lane into the first `T::lanes::<S>()` elements of `dst`.
    ///
    /// # Panics
    ///
    /// If `dst` is shorter than `T::lanes::<S>()`.
    #[inline(always)]
    pub fn store(self, dst: &mut [T]) {
        assert!(dst.len() >= T::lanes::<S>(), "slice shorter than a vector");
        // SAFETY: `dst` has room for a whole vector.
        unsafe { T::vstore_unaligned(dst.as_mut_ptr(), self) }
    }
}
