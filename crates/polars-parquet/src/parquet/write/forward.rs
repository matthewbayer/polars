use std::io::Cursor;

use polars_buffer::Buffer;

use crate::parquet::error::ParquetResult;
use crate::parquet::metadata::ColumnChunkMetadata;
use crate::parquet::page::{
    CompressedPage, DataPage, DataPageHeader, FormatEncoding, Page, split_buffer,
};
use crate::parquet::read::{PageReader, decompress};
use crate::write::{
    ParquetPhysicalType, ParquetType, StatisticsOptions, Version, WriteOptions, compress,
};

/// Transcode one intact, flat column chunk, retaining its value encoding and page boundaries.
/// Returns `None` if reproducing the requested output requires the column values.
pub fn try_forward_column(
    bytes: Buffer<u8>,
    source: &ColumnChunkMetadata,
    target: &ParquetType,
    rows: usize,
    options: WriteOptions,
) -> ParquetResult<Option<Vec<CompressedPage>>> {
    let descriptor = &source.descriptor().descriptor;
    let ParquetType::PrimitiveType(target) = target else {
        return Ok(None);
    };
    let source_type = &descriptor.primitive_type;
    if descriptor.max_rep_level != 0
        || descriptor.max_def_level > 1
        || target.physical_type != source_type.physical_type
        || target.logical_type != source_type.logical_type
        || target.converted_type != source_type.converted_type
        || target.field_info.repetition != source_type.field_info.repetition
        || source.is_encrypted()
        || options.version != Version::V1
        || options.data_page_size.is_some()
        || !(options.statistics == StatisticsOptions::default() || options.statistics.is_empty())
    {
        return Ok(None);
    }

    let reader = PageReader::new(Cursor::new(bytes), source, vec![], usize::MAX)?;
    let mut pages = Vec::new();
    let mut remaining = rows;
    for page in reader {
        let page = page?;
        if matches!(&page, CompressedPage::Data(data) if !matches!(data.header(), DataPageHeader::V1(_)))
        {
            return Ok(None);
        }
        let mut page = decompress(page, &mut Vec::new())?;
        if let Page::Data(data) = &mut page {
            if !prepare_data_page(data, source, rows, options.statistics)?
                || data.num_values() > remaining
            {
                return Ok(None);
            }
            remaining -= data.num_values();
        }
        pages.push(compress(page, vec![], options.compression)?);
    }
    Ok((remaining == 0).then_some(pages))
}

fn prepare_data_page(
    page: &mut DataPage,
    chunk: &ColumnChunkMetadata,
    rows: usize,
    requested: StatisticsOptions,
) -> ParquetResult<bool> {
    let DataPageHeader::V1(header) = page.header() else {
        return Ok(false);
    };
    if header.definition_level_encoding != FormatEncoding::RLE
        || header.repetition_level_encoding != FormatEncoding::RLE
    {
        return Ok(false);
    }
    let n = usize::try_from(header.num_values)?;
    let stats = header.statistics.as_ref();
    let nulls = if page.descriptor.max_def_level == 0 {
        0
    } else if let Some(nulls) = stats.and_then(|s| s.null_count) {
        usize::try_from(nulls)?
    } else {
        return Ok(false);
    };
    if nulls > n {
        return Ok(false);
    }

    let byte_array = chunk.physical_type() == ParquetPhysicalType::ByteArray;
    if !requested.is_empty() {
        let Some(stats) = stats else { return Ok(false) };
        let limit = if byte_array {
            requested.binary_statistics_truncate_length_usize()
        } else {
            None
        };
        let exact_bound = |bytes: Option<&[u8]>, exact: Option<bool>| {
            bytes.is_some_and(|b| limit.is_none_or(|limit| b.len() <= limit))
                && exact != Some(false)
        };
        if n > nulls
            && (!exact_bound(stats.min_value.as_deref(), stats.is_min_value_exact)
                || !exact_bound(stats.max_value.as_deref(), stats.is_max_value_exact))
        {
            return Ok(false);
        }
    }

    if byte_array {
        let size = if header.encoding == FormatEncoding::PLAIN {
            // PLAIN stores one four-byte length prefix per present value.
            let values = split_buffer(page)?.values;
            let Some(size) = (n - nulls)
                .checked_mul(4)
                .and_then(|prefixes| values.len().checked_sub(prefixes))
            else {
                return Ok(false);
            };
            i64::try_from(size)?
        } else if n == rows
            && let Some(size) = chunk.unencoded_byte_array_data_bytes()?
            && size >= 0
        {
            size
        } else {
            return Ok(false);
        };
        page.unencoded_byte_array_data_bytes = Some(size);
    }
    page.num_rows = Some(n);
    page.num_nulls = Some(nulls);
    let DataPageHeader::V1(header) = &mut page.header else {
        unreachable!()
    };
    if requested.is_empty() {
        header.statistics = None;
    } else if let Some(stats) = &mut header.statistics {
        stats.null_count = Some(nulls as i64);
        stats.distinct_count = None;
    }
    Ok(true)
}
