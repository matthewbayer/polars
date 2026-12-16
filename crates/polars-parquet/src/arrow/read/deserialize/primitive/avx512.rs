use polars_arrow::bitmap::Bitmap;
use polars_arrow::bitmap::bitmask::BitMask;
use polars_arrow::types::NativeType;

use crate::parquet::encoding::hybrid_rle::{HybridRleChunk, HybridRleDecoder};
use crate::parquet::error::ParquetResult;
use crate::read::deserialize::dictionary_encoded::{no_more_bitpacked_values, oob_dict_idx};

mod kernel;

#[inline]
pub(super) fn enabled() -> bool {
    polars_utils::cpuid::is_avx512_enabled() && std::arch::is_x86_feature_detected!("popcnt")
}

/// # Safety
/// The caller must check AVX-512F and POPCNT support.
#[target_feature(enable = "avx512f,popcnt")]
pub(super) unsafe fn plain_decimal<T: NativeType>(
    values: &[u8],
    validity: &Bitmap,
    target: &mut Vec<T>,
) -> bool {
    assert_eq!(size_of::<T>(), 16);
    if validity.set_bits().checked_mul(4) != Some(values.len()) {
        return false;
    }
    let mask = BitMask::from_bitmap(validity);
    let base = target.len();
    target.reserve(mask.len());
    let bulk = mask.len() / 16 * 16;
    let mut offset = 0;
    for row in (0..bulk).step_by(16) {
        let bits = mask.get_u32(row) as u16;
        // SAFETY: Each set bit consumes exactly one INT32. All 16 output
        // slots fit the reservation, including nulls.
        unsafe {
            kernel::plain16(
                values.as_ptr().add(offset),
                bits,
                target.as_mut_ptr().add(base + row).cast(),
            );
        }
        offset += bits.count_ones() as usize * 4;
    }
    // SAFETY: Each group of 16 initialized all its output slots.
    unsafe { target.set_len(base + bulk) };
    let mut tail = mask.get_u32(bulk);
    for _ in bulk..mask.len() {
        let value = if tail & 1 != 0 {
            let word = i32::from_le_bytes(values[offset..offset + 4].try_into().unwrap());
            offset += 4;
            i128::from(word)
        } else {
            0
        };
        target.push(bytemuck::cast(value));
        tail >>= 1;
    }
    true
}

/// # Safety
/// The caller must check AVX-512F and POPCNT support.
#[target_feature(enable = "avx512f,popcnt")]
pub(super) unsafe fn decode<T: NativeType>(
    values: HybridRleDecoder<'_>,
    dict: &[T],
    compact: &[i32],
    validity: &Bitmap,
    target: &mut Vec<T>,
) -> ParquetResult<()> {
    assert!(matches!(size_of::<T>(), 4 | 16));
    assert_eq!(dict.len(), compact.len());
    if dict.is_empty() || dict.len() > i32::MAX as usize {
        return Err(oob_dict_idx());
    }
    let mut mask = BitMask::from_bitmap(validity);
    let mut keys = [0u32; 512];
    target.reserve(mask.len());
    let mut remaining = validity.set_bits();
    for chunk in values.into_chunk_iter() {
        let chunk = chunk?;
        if chunk.len() == 0 {
            continue;
        }
        remaining = remaining
            .checked_sub(chunk.len())
            .ok_or_else(no_more_bitpacked_values)?;
        match chunk {
            HybridRleChunk::Rle(key, count) => {
                let value = *dict.get(key as usize).ok_or_else(oob_dict_idx)?;
                let rows = mask
                    .nth_set_bit_idx(count - 1, 0)
                    .ok_or_else(no_more_bitpacked_values)?
                    + 1;
                target.resize(target.len() + rows, value);
                mask.advance_by(rows);
            },
            HybridRleChunk::Bitpacked(mut decoder) => {
                let mut chunks = decoder.chunked();
                while chunks.decoder.len() > 0 {
                    let n = chunks.decoder.len().min(keys.len());
                    for block in keys[..n.next_multiple_of(32)].chunks_exact_mut(32) {
                        chunks
                            .next_into(block.try_into().unwrap())
                            .ok_or_else(no_more_bitpacked_values)?;
                    }
                    let mut bulk = 0;
                    let base = target.len();
                    let mut read = 0;
                    while read < n && bulk + 16 <= mask.len() {
                        let bits = mask.get_u32(bulk) as u16;
                        let next = read + bits.count_ones() as usize;
                        if next > n {
                            break;
                        }
                        // SAFETY: Only set lanes read keys, and the remaining
                        // validity mask covers 16 slots in the reserved output.
                        let ok = unsafe {
                            let input = keys.as_ptr().add(read);
                            let out = target.as_mut_ptr().add(base + bulk).cast();
                            let len = compact.len() as i32;
                            if size_of::<T>() == 16 {
                                kernel::expand16::<true>(input, bits, compact.as_ptr(), len, out)
                            } else {
                                kernel::expand16::<false>(input, bits, compact.as_ptr(), len, out)
                            }
                        };
                        if !ok {
                            return Err(oob_dict_idx());
                        }
                        read = next;
                        bulk += 16;
                    }
                    // SAFETY: Every successful expand stored 16 initialized values.
                    unsafe { target.set_len(base + bulk) };
                    if read < n {
                        let mut tail = mask.get_u32(bulk);
                        while read < n {
                            if tail == 0 {
                                return Err(no_more_bitpacked_values());
                            }
                            let key = keys[read] as usize;
                            target.push(*dict.get(key).ok_or_else(oob_dict_idx)?);
                            read += (tail & 1) as usize;
                            tail >>= 1;
                            bulk += 1;
                        }
                    }
                    mask.advance_by(bulk);
                }
            },
        }
    }
    if remaining != 0 {
        return Err(no_more_bitpacked_values());
    }
    target.resize(target.len() + mask.len(), T::default());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parquet::encoding::hybrid_rle::Encoder;

    #[test]
    fn plain_decimal_offsets_and_tails() {
        if !enabled() {
            return;
        }
        for offset in 0..8 {
            for len in 0..65 {
                let validity: Bitmap = (0..offset + len).map(|i| i % 5 != 0 && i < 36).collect();
                let validity = validity.sliced(offset, len);
                let mut bytes = vec![0u8];
                let mut expected = vec![41i128];
                for (i, valid) in validity.iter().enumerate() {
                    let value = [i32::MIN, -5, 0, i32::MAX][i % 4];
                    if valid {
                        bytes.extend(value.to_le_bytes());
                    }
                    expected.push(if valid { i128::from(value) } else { 0 });
                }
                let mut out = vec![41i128];
                assert!(!unsafe { plain_decimal(&bytes, &validity, &mut out) });
                assert!(unsafe { plain_decimal(&bytes[1..], &validity, &mut out) });
                assert_eq!(out, expected);
            }
        }
    }

    #[test]
    fn expand_masks() {
        if !enabled() {
            return;
        }
        let dict = [i32::MIN, 17, -1, 0, 1, i32::MAX];
        let keys: [u32; 16] = std::array::from_fn(|i| ((i * 5 + 1) % dict.len()) as u32);
        let mut narrow = [0i32; 18];
        let mut wide = [0i128; 18];
        for mask in 0..=u16::MAX {
            unsafe {
                assert!(kernel::expand16::<false>(
                    keys.as_ptr(),
                    mask,
                    dict.as_ptr(),
                    6,
                    narrow.as_mut_ptr().add(1)
                ));
                assert!(kernel::expand16::<true>(
                    keys.as_ptr(),
                    mask,
                    dict.as_ptr(),
                    6,
                    wide.as_mut_ptr().add(1).cast()
                ));
            }
            let mut i = 0;
            for bit in 0..16 {
                if mask & (1 << bit) != 0 {
                    assert_eq!(narrow[1 + bit], dict[keys[i] as usize]);
                    assert_eq!(wide[1 + bit], i128::from(dict[keys[i] as usize]));
                    i += 1;
                }
            }
            assert_eq!((narrow[0], narrow[17], wide[0], wide[17]), (0, 0, 0, 0));
        }
    }

    #[test]
    fn nullable_mixed_runs() {
        if !enabled() {
            return;
        }
        let dict = [i32::MIN, -8, i32::MAX, 0, 42, -41];
        let wide = dict.map(i128::from);
        for offset in 0..8 {
            for n in [1, 15, 16, 17, 31, 32, 33, 55, 56, 57, 511, 512, 513, 4097] {
                let mut encoded = Vec::new();
                u32::bitpacked_encode(&mut encoded, (0..24u32).map(|i| i % 6), 3).unwrap();
                u32::run_length_encode(&mut encoded, 19, 3, 3).unwrap();
                u32::bitpacked_encode(&mut encoded, (0..n).map(|i| i as u32 % 6), 3).unwrap();
                let ids = (0..24)
                    .map(|i| i % 6)
                    .chain(std::iter::repeat_n(3, 19))
                    .chain((0..n).map(|i| i % 6));
                let mut reference = vec![Some(41)];
                for (i, id) in ids.enumerate() {
                    if i % 17 == 0 {
                        reference.extend(std::iter::repeat_n(None, 21));
                    }
                    reference.push(Some(dict[id]));
                }
                reference.extend([None; 5]);
                let validity: Bitmap = std::iter::repeat_n(false, offset)
                    .chain(reference[1..].iter().map(Option::is_some))
                    .collect();
                let validity = validity.sliced(offset, reference.len() - 1);
                let mut a = vec![41i32];
                let mut b = vec![41i128];
                let values = HybridRleDecoder::new(&encoded, 3, validity.set_bits());
                unsafe {
                    decode(values.clone(), &dict, &dict, &validity, &mut a).unwrap();
                    decode(values, &wide, &dict, &validity, &mut b).unwrap();
                }
                assert_eq!((a.len(), b.len()), (reference.len(), reference.len()));
                for (i, value) in reference.iter().enumerate() {
                    if let Some(value) = value {
                        assert_eq!(a[i], *value);
                        assert_eq!(b[i], i128::from(*value));
                    }
                }
            }
        }
    }

    #[test]
    fn rejects_bad_ids_and_short_inputs() {
        if !enabled() {
            return;
        }
        let dict = [1, 2, 3i32];
        let mut keys = [0u32; 16];
        let mut out = [41i32; 16];
        for id in [3, 1 << 31, u32::MAX] {
            keys[1] = id;
            assert!(!unsafe {
                kernel::expand16::<false>(keys.as_ptr(), 0x8001, dict.as_ptr(), 3, out.as_mut_ptr())
            });
            assert_eq!(out, [41; 16]);
        }
        let mask = Bitmap::new_with_value(true, 17);
        for id in [0, 15, 16, 17] {
            let mut data = Vec::new();
            u32::bitpacked_encode(
                &mut data,
                (0..17).map(|i| if i == id { 3u32 } else { 1 }),
                2,
            )
            .unwrap();
            if id == 17 {
                data.truncate(3);
            }
            let values = HybridRleDecoder::new(&data, 2, 17);
            assert!(unsafe { decode(values, &dict, &dict, &mask, &mut Vec::new()) }.is_err());
        }
    }
}
