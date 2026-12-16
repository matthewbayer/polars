use std::arch::x86_64::*;

#[target_feature(enable = "avx512f")]
pub(super) fn pack20(deltas: &[i32; 256], min: i32, dst: &mut [u8; 640]) {
    // Output word j starts at value floor(32*j/20), bit 32*j mod 20.
    // Up to three consecutive values contribute. Shifts >= 32 give zero.
    let first = _mm512_setr_epi32(0, 1, 3, 4, 6, 8, 9, 11, 12, 14, 0, 0, 0, 0, 0, 0);
    let second = _mm512_add_epi32(first, _mm512_set1_epi32(1));
    let third = _mm512_add_epi32(first, _mm512_set1_epi32(2));
    let offset = _mm512_setr_epi32(0, 12, 4, 16, 8, 0, 12, 4, 16, 8, 0, 0, 0, 0, 0, 0);
    let mid = _mm512_sub_epi32(_mm512_set1_epi32(20), offset);
    let high = _mm512_sub_epi32(_mm512_set1_epi32(40), offset);
    for (input, out) in deltas.chunks_exact(16).zip(dst.chunks_exact_mut(40)) {
        // SAFETY: load 16 i32s and store only the first ten packed words.
        unsafe {
            let v = _mm512_sub_epi32(
                _mm512_loadu_si512(input.as_ptr().cast()),
                _mm512_set1_epi32(min),
            );
            let a = _mm512_srlv_epi32(_mm512_permutexvar_epi32(first, v), offset);
            let b = _mm512_sllv_epi32(_mm512_permutexvar_epi32(second, v), mid);
            let c = _mm512_sllv_epi32(_mm512_permutexvar_epi32(third, v), high);
            let words = _mm512_or_si512(a, _mm512_or_si512(b, c));
            _mm512_mask_storeu_epi32(out.as_mut_ptr().cast(), 0x03ff, words);
        }
    }
}

#[target_feature(enable = "avx512f,avx512vbmi")]
pub(super) fn pack20_vbmi(deltas: &[i32; 256], min: i32, dst: &mut [u8; 640]) {
    const SELECT: [u8; 64] = {
        let mut bytes = [0; 64];
        let mut i = 0;
        while i < 40 {
            bytes[i] = ((i / 5) * 8 + i % 5) as u8;
            i += 1;
        }
        bytes
    };
    // SAFETY: SELECT contains exactly 64 bytes.
    let select = unsafe { _mm512_loadu_si512(SELECT.as_ptr().cast()) };
    for (input, out) in deltas.chunks_exact(16).zip(dst.chunks_exact_mut(40)) {
        // SAFETY: load 16 i32s and store only the first ten packed words.
        unsafe {
            let v = _mm512_sub_epi32(
                _mm512_loadu_si512(input.as_ptr().cast()),
                _mm512_set1_epi32(min),
            );
            // Keep the low 20 bits and shift the odd value next to its partner.
            let pairs = _mm512_ternarylogic_epi64::<0xca>(
                _mm512_set1_epi64(0xfffff),
                v,
                _mm512_srli_epi64::<12>(v),
            );
            let bytes = _mm512_permutexvar_epi8(select, pairs);
            _mm512_mask_storeu_epi32(out.as_mut_ptr().cast(), 0x03ff, bytes);
        }
    }
}

#[cfg(test)]
#[test]
fn pack20_matches_portable() {
    if !polars_utils::cpuid::is_avx512_enabled() {
        return;
    }

    let mut seed = 741u32;
    for base in [-329000, 0, 58] {
        let codes: [u32; 256] = std::array::from_fn(|i| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            match i % 17 {
                0 => 0,
                1 => 0xfffff,
                _ => seed & 0xfffff,
            }
        });
        let deltas = codes.map(|v| v as i32 + base);
        let mut expected = [0; 640];
        crate::parquet::encoding::bitpacked::encode(&codes, 20, &mut expected);
        let mut actual = [0xaa; 640];
        // SAFETY: Each kernel runs only when its target features are available.
        unsafe {
            pack20(&deltas, base, &mut actual);
            assert_eq!(actual, expected);
            if std::arch::is_x86_feature_detected!("avx512vbmi") {
                actual.fill(0xaa);
                pack20_vbmi(&deltas, base, &mut actual);
                assert_eq!(actual, expected);
            }
        }
    }
}
