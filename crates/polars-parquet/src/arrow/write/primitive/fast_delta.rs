use polars_arrow::array::{Array, Int32Array};
use polars_arrow::datatypes::ArrowDataType;
use polars_compute::min_max::MinMaxKernel;
use polars_error::PolarsResult;

use crate::parquet::encoding::{Encoding, bitpacked, uleb128, zigzag_leb128};
use crate::parquet::page::Page;
use crate::parquet::schema::types::PrimitiveType;
use crate::write::WriteOptions;

#[cfg(all(target_arch = "x86_64", feature = "simd"))]
mod avx512;

pub(crate) fn prefer_delta(array: &dyn Array) -> bool {
    let n = array.len();
    if array.dtype() != &ArrowDataType::Int32
        || array.null_count() != 0
        || !(2048..=262144).contains(&n)
    {
        return false;
    }
    let array = array.as_any().downcast_ref::<Int32Array>().unwrap();
    let (min, max) = array.min_max_ignore_nan_kernel().unwrap();
    let span = max.abs_diff(min);
    if span <= u16::MAX as u32 || span >= (1 << 23) {
        return false;
    }

    // Collisions only reduce this lower bound on the number of distinct values.
    const BUCKETS: usize = 1 << 17;
    let mut occupied = [0u64; BUCKETS / 64];
    for &value in array.values().as_slice() {
        let bucket = value as usize & (BUCKETS - 1);
        occupied[bucket >> 6] |= 1u64 << (bucket & 63);
    }
    let distinct: usize = occupied.iter().map(|word| word.count_ones() as usize).sum();
    let bits = (usize::BITS - distinct.saturating_sub(1).leading_zeros()) as usize;
    // Compare dictionary entries plus packed indices with PLAIN, before RLE and compression.
    32 * distinct + bits * n > 32 * n
}

pub(crate) fn page(
    array: &dyn Array,
    options: WriteOptions,
    type_: PrimitiveType,
) -> PolarsResult<Page> {
    let values = array.as_any().downcast_ref::<Int32Array>().unwrap();
    super::basic::array_to_page::<i32, i32, _>(
        values,
        options,
        type_,
        Encoding::DeltaBinaryPacked,
        |a, _, mut buffer| {
            encode(a.values().as_slice(), &mut buffer);
            buffer
        },
    )
    .map(Page::Data)
}

fn varint(value: u64, buffer: &mut Vec<u8>) {
    let mut bytes = [0u8; 10];
    let n = uleb128::encode(value, &mut bytes);
    buffer.extend_from_slice(&bytes[..n]);
}

fn signed(value: i32, buffer: &mut Vec<u8>) {
    let (bytes, n) = zigzag_leb128::encode(i64::from(value));
    buffer.extend_from_slice(&bytes[..n]);
}

#[cfg(all(feature = "simd", target_arch = "aarch64", target_endian = "little"))]
fn pack20(deltas: &[i32; 256], min: i32, buffer: &mut Vec<u8>) {
    use std::arch::aarch64::*;
    let start = buffer.len();
    buffer.resize(start + 640 + 6, 0);
    // SAFETY: Each group of four lanes produces ten bytes. The six overlapping
    // bytes are overwritten by the next store or trimmed at the end.
    unsafe {
        let shifts = vld1q_s32([0, -12, 0, -12].as_ptr());
        let select = vld1q_u8(
            [
                0, 1, 2, 3, 4, 8, 9, 10, 11, 12, 255, 255, 255, 255, 255, 255,
            ]
            .as_ptr(),
        );
        let base = vdupq_n_s32(min);
        let out = buffer.as_mut_ptr().add(start);
        for i in 0..64 {
            let v = vsubq_s32(vld1q_s32(deltas.as_ptr().add(4 * i)), base);
            let x = vreinterpretq_u32_s32(v);
            let pair = vorrq_u32(vshlq_u32(x, shifts), vshlq_n_u32::<20>(vrev64q_u32(x)));
            let bytes = vqtbl1q_u8(vreinterpretq_u8_u32(pair), select);
            vst1q_u8(out.add(10 * i), bytes);
        }
    }
    buffer.truncate(start + 640);
}

fn encode(values: &[i32], buffer: &mut Vec<u8>) {
    const BLOCK: usize = 256;
    buffer.reserve(16 + values.len().div_ceil(BLOCK) * (BLOCK * 4 + 6));
    varint(BLOCK as u64, buffer);
    varint(1, buffer);
    varint(values.len() as u64, buffer);
    signed(values.first().copied().unwrap_or(0), buffer);
    if values.len() < 2 {
        return;
    }
    #[cfg(all(target_arch = "x86_64", feature = "simd"))]
    let use_avx512 = polars_utils::cpuid::is_avx512_enabled();
    let mut packed = [0u32; BLOCK];
    let mut deltas = [0i32; BLOCK];
    for (block, next) in values[1..].chunks(BLOCK).enumerate() {
        let n = next.len();
        let previous = &values[block * BLOCK..][..n];
        for i in 0..n {
            deltas[i] = next[i].wrapping_sub(previous[i]);
        }
        let min = deltas[..n].iter().copied().fold(i32::MAX, i32::min);
        let max = deltas[..n].iter().copied().fold(i32::MIN, i32::max);
        let width = (32 - max.abs_diff(min).leading_zeros()) as usize;
        signed(min, buffer);
        buffer.push(width as u8);
        if width == 0 {
            continue;
        }
        #[cfg(all(feature = "simd", target_arch = "aarch64", target_endian = "little"))]
        if width == 20 && n == BLOCK {
            pack20(&deltas, min, buffer);
            continue;
        }
        #[cfg(all(target_arch = "x86_64", feature = "simd"))]
        if width == 20 && n == BLOCK && use_avx512 {
            let offset = buffer.len();
            buffer.resize(offset + 640, 0);
            let dst = (&mut buffer[offset..]).try_into().unwrap();
            // SAFETY: runtime dispatch checks AVX-512F and respects POLARS_DISABLE_AVX512.
            unsafe {
                if std::arch::is_x86_feature_detected!("avx512vbmi") {
                    avx512::pack20_vbmi(&deltas, min, dst);
                } else {
                    avx512::pack20(&deltas, min, dst);
                }
            }
            continue;
        }
        for i in 0..n {
            packed[i] = deltas[i].wrapping_sub(min) as u32;
        }
        packed[n..].fill(0);
        let offset = buffer.len();
        buffer.resize(offset + BLOCK / 8 * width, 0);
        bitpacked::encode(&packed, width, &mut buffer[offset..]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parquet::encoding::delta_bitpacked::Decoder;

    #[test]
    fn delta_roundtrip() {
        let mut seed = 12345u32;
        let data: Vec<i32> = (0..4097)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed % 330000) as i32 - 165000
            })
            .collect();
        assert!(prefer_delta(&Int32Array::from_slice(&data)));
        for input in [
            data,
            vec![i32::MIN; 513],
            (0..513).map(|v| i32::MAX - v).collect(),
            (0..513).map(|v| i32::MIN + v).collect(),
        ] {
            for len in [1, 2, 31, 32, 255, 256, 257, 258, 512, input.len()] {
                let mut bytes = vec![];
                encode(&input[..len], &mut bytes);
                let (decoder, tail) = Decoder::try_new(&bytes).unwrap();
                assert!(tail.is_empty());
                let actual = decoder.collect::<Vec<_>>().unwrap();
                assert!(
                    actual
                        .iter()
                        .copied()
                        .eq(input[..len].iter().copied().map(i64::from))
                );
            }
        }
    }

    #[test]
    fn keep_dictionary_or_plain_fallbacks() {
        let repeated = (0..4096).map(|i| (i % 32) << 17).collect::<Vec<i32>>();
        assert!(!prefer_delta(&Int32Array::from_slice(repeated)));
        assert!(!prefer_delta(&Int32Array::from_slice(
            [i32::MIN, i32::MAX].repeat(2048)
        )));
        assert!(!prefer_delta(&Int32Array::from_slice(
            (0..4096).collect::<Vec<_>>()
        )));
        let nullable = (0..4096)
            .map(|i| (i != 15).then_some(i * 35))
            .collect::<Vec<_>>();
        assert!(!prefer_delta(&Int32Array::from(nullable)));
    }
}
