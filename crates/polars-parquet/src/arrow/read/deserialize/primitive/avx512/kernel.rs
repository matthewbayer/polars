use std::arch::x86_64::*;

/// # Safety
/// Requires AVX-512F. `keys` has popcount(mask) readable entries, `dict` has
/// `len` entries, and `out` can hold 16 values of the selected width.
#[inline]
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn expand16<const WIDE: bool>(
    keys: *const u32,
    mask: u16,
    dict: *const i32,
    len: i32,
    out: *mut i32,
) -> bool {
    let ids = unsafe { _mm512_maskz_expandloadu_epi32(mask, keys.cast()) };
    if _mm512_cmpge_epu32_mask(ids, _mm512_set1_epi32(len)) != 0 {
        return false;
    }

    let values = unsafe { _mm512_i32gather_epi32::<4>(ids, dict) };
    if WIDE {
        unsafe { store_wide(values, out) };
    } else {
        unsafe { _mm512_storeu_si512(out.cast(), values) };
    }
    true
}

/// # Safety
/// Requires AVX-512F, popcount(mask) readable INT32s and space for 16 i128s.
#[inline]
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn plain16(values: *const u8, mask: u16, out: *mut i32) {
    let expanded = unsafe { _mm512_maskz_expandloadu_epi32(mask, values.cast()) };
    unsafe { store_wide(expanded, out) };
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn store_wide(values: __m512i, out: *mut i32) {
    let sign = _mm512_srai_epi32::<31>(values);
    // Each i128 is a low dword from values and three copies of its sign.
    let selectors = _mm512_setr_epi32(0, 16, 16, 16, 1, 17, 17, 17, 2, 18, 18, 18, 3, 19, 19, 19);
    for i in 0..4 {
        let indices = _mm512_add_epi32(selectors, _mm512_set1_epi32((4 * i) as i32));
        let wide = _mm512_permutex2var_epi32(values, indices, sign);
        unsafe { _mm512_storeu_si512(out.add(16 * i).cast(), wide) };
    }
}
