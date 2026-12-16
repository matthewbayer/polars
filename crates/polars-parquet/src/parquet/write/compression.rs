use crate::parquet::compression::CompressionOptions;
use crate::parquet::error::{ParquetError, ParquetResult};
use crate::parquet::page::{
    CompressedDataPage, CompressedDictPage, CompressedPage, DataPage, DataPageHeader, DictPage,
    Page,
};
use crate::parquet::{CowBuffer, FallibleStreamingIterator, compression};

// Single-segment Zstandard frame with a four-byte content size and raw blocks.
fn store_zstd_blocks(src: &[u8], out: &mut Vec<u8>) {
    const BLOCK: usize = 128 * 1024;
    out.reserve(9 + 3 * src.len().div_ceil(BLOCK) + src.len());
    out.extend_from_slice(&[0x28, 0xb5, 0x2f, 0xfd, 0xa0]);
    out.extend_from_slice(&(src.len() as u32).to_le_bytes());
    let mut chunks = src.chunks(BLOCK).peekable();
    while let Some(chunk) = chunks.next() {
        let header = ((chunk.len() as u32) << 3) | u32::from(chunks.peek().is_none());
        out.extend_from_slice(&header.to_le_bytes()[..3]);
        out.extend_from_slice(chunk);
    }
}

/// Compresses a [`DataPage`] into a [`CompressedDataPage`].
fn compress_data(
    page: DataPage,
    mut compressed_buffer: Vec<u8>,
    compression: CompressionOptions,
) -> ParquetResult<CompressedDataPage> {
    let try_raw = matches!(compression, CompressionOptions::Zstd(Some(level)) if level.compression_level() == 1)
        && page.buffer().len() >= 64 * 1024
        && page.encoding() == crate::parquet::encoding::Encoding::DeltaBinaryPacked
        && page.descriptor.primitive_type.physical_type
            == crate::parquet::schema::types::PhysicalType::Int32
        && page.descriptor.primitive_type.logical_type.is_none()
        && page.descriptor.primitive_type.converted_type.is_none()
        && page.descriptor.max_rep_level == 0
        && page.num_nulls == Some(0)
        && u32::try_from(page.buffer().len()).is_ok()
        && std::env::var("POLARS_PARQUET_INT32_DELTA").is_ok_and(|v| v == "1")
        && std::env::var("POLARS_PARQUET_INT32_RAW_ZSTD").is_ok_and(|v| v == "1");
    let DataPage {
        mut buffer,
        header,
        descriptor,
        num_rows,
        num_nulls,
        unencoded_byte_array_data_bytes,
        shared_capacity: _,
    } = page;
    let uncompressed_page_size = buffer.len();
    let num_rows = num_rows.expect("We should have num_rows when we are writing");
    let num_nulls = num_nulls.expect("We should have num_nulls when we are writing");
    if compression != CompressionOptions::Uncompressed {
        match &header {
            DataPageHeader::V1(_) if try_raw => {
                let sample = &buffer[..8192];
                let start = compressed_buffer.len();
                compression::compress(compression, sample, &mut compressed_buffer)?;
                let no_savings = compressed_buffer.len() - start >= sample.len();
                compressed_buffer.truncate(start);
                if no_savings {
                    store_zstd_blocks(&buffer, &mut compressed_buffer);
                } else {
                    compression::compress(compression, &buffer, &mut compressed_buffer)?;
                }
            },
            DataPageHeader::V1(_) => {
                compression::compress(compression, &buffer, &mut compressed_buffer)?;
            },
            DataPageHeader::V2(header) => {
                let levels_byte_length = (header.repetition_levels_byte_length
                    + header.definition_levels_byte_length)
                    as usize;
                compressed_buffer.extend_from_slice(&buffer[..levels_byte_length]);
                compression::compress(
                    compression,
                    &buffer[levels_byte_length..],
                    &mut compressed_buffer,
                )?;
            },
        };
    } else {
        std::mem::swap(buffer.to_mut(), &mut compressed_buffer);
    }

    let mut page = CompressedDataPage::new(
        header,
        CowBuffer::Owned(compressed_buffer),
        compression.into(),
        uncompressed_page_size,
        descriptor,
        num_rows,
        num_nulls,
    );
    page.unencoded_byte_array_data_bytes = unencoded_byte_array_data_bytes;
    Ok(page)
}

fn compress_dict(
    page: DictPage,
    mut compressed_buffer: Vec<u8>,
    compression: CompressionOptions,
) -> ParquetResult<CompressedDictPage> {
    let DictPage {
        buffer,
        num_values,
        is_sorted,
    } = page;

    let uncompressed_page_size = buffer.len();
    let compressed_buffer = if compression != CompressionOptions::Uncompressed {
        compression::compress(compression, &buffer, &mut compressed_buffer)?;
        CowBuffer::Owned(compressed_buffer)
    } else {
        buffer
    };

    Ok(CompressedDictPage::new(
        compressed_buffer,
        compression.into(),
        uncompressed_page_size,
        num_values,
        is_sorted,
    ))
}

/// Compresses an [`EncodedPage`] into a [`CompressedPage`] using `compressed_buffer` as the
/// intermediary buffer.
///
/// `compressed_buffer` is taken by value because it becomes owned by [`CompressedPage`]
///
/// # Errors
/// Errors if the compressor fails
pub fn compress(
    page: Page,
    compressed_buffer: Vec<u8>,
    compression: CompressionOptions,
) -> ParquetResult<CompressedPage> {
    match page {
        Page::Data(page) => {
            compress_data(page, compressed_buffer, compression).map(CompressedPage::Data)
        },
        Page::Dict(page) => {
            compress_dict(page, compressed_buffer, compression).map(CompressedPage::Dict)
        },
    }
}

/// A [`FallibleStreamingIterator`] that consumes [`Page`] and yields [`CompressedPage`]
/// holding a reusable buffer ([`Vec<u8>`]) for compression.
pub struct Compressor<I: Iterator<Item = ParquetResult<Page>>> {
    iter: I,
    compression: CompressionOptions,
    buffer: Vec<u8>,
    current: Option<CompressedPage>,
}

impl<I: Iterator<Item = ParquetResult<Page>>> Compressor<I> {
    /// Creates a new [`Compressor`]
    pub fn new(iter: I, compression: CompressionOptions, buffer: Vec<u8>) -> Self {
        Self {
            iter,
            compression,
            buffer,
            current: None,
        }
    }

    /// Creates a new [`Compressor`] (same as `new`)
    pub fn new_from_vec(iter: I, compression: CompressionOptions, buffer: Vec<u8>) -> Self {
        Self::new(iter, compression, buffer)
    }

    /// Deconstructs itself into its iterator and scratch buffer.
    pub fn into_inner(mut self) -> (I, Vec<u8>) {
        let mut buffer = if let Some(page) = self.current.as_mut() {
            std::mem::take(page.buffer_mut())
        } else {
            std::mem::take(&mut self.buffer)
        };
        buffer.clear();
        (self.iter, buffer)
    }
}

impl<I: Iterator<Item = ParquetResult<Page>>> FallibleStreamingIterator for Compressor<I> {
    type Item = CompressedPage;
    type Error = ParquetError;

    fn advance(&mut self) -> std::result::Result<(), Self::Error> {
        let mut compressed_buffer = if let Some(page) = self.current.as_mut() {
            std::mem::take(page.buffer_mut())
        } else {
            std::mem::take(&mut self.buffer)
        };
        compressed_buffer.clear();

        let next = self
            .iter
            .next()
            .map(|x| x.and_then(|page| compress(page, compressed_buffer, self.compression)))
            .transpose()?;
        self.current = next;
        Ok(())
    }

    fn get(&self) -> Option<&Self::Item> {
        self.current.as_ref()
    }
}

impl<I: Iterator<Item = ParquetResult<Page>>> Iterator for Compressor<I> {
    type Item = ParquetResult<CompressedPage>;

    fn next(&mut self) -> Option<Self::Item> {
        let mut compressed_buffer = if let Some(page) = self.current.as_mut() {
            std::mem::take(page.buffer_mut())
        } else {
            std::mem::take(&mut self.buffer)
        };
        compressed_buffer.clear();

        let page = self.iter.next()?;
        let page = match page {
            Ok(page) => page,
            Err(err) => return Some(Err(err)),
        };

        Some(compress(page, compressed_buffer, self.compression))
    }
}

#[cfg(all(test, feature = "zstd"))]
#[test]
fn raw_zstd_block_boundaries() {
    for n in [65536, 131071, 131072, 131073, 262144, 300000] {
        let input: Vec<_> = (0..n).map(|i| i as u8).collect();
        let mut frame = vec![];
        store_zstd_blocks(&input, &mut frame);
        let mut actual = vec![];
        compression::decompress(compression::Compression::Zstd, &frame, &mut actual, 0, n).unwrap();
        assert_eq!(actual, input);
    }
}
