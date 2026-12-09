use std::borrow::Cow;
use std::io::Cursor;
use std::sync::{Arc, Mutex};

use polars_arrow::datatypes::{ArrowSchema, Field};
use polars_buffer::Buffer;
use polars_core::prelude::*;
use polars_core::runtime::RAYON;
use polars_error::{PolarsResult, polars_ensure};
use polars_expr::planner::{ExpressionConversionState, create_physical_expr};
use polars_expr::prelude::{ExecutionState, PhysicalExpr};
use polars_io::parquet::write::BatchedWriter;
use polars_io::prelude::get_encodings;
use polars_io::utils::file::Writable;
use polars_parquet::parquet::error::ParquetError;
use polars_parquet::read::{ColumnChunkMetadata, RowGroupMetadata, infer_schema, read_metadata};
use polars_parquet::write::{
    CompressedPage, Compressor, Encoding, FileWriter, ParquetType, Version, WriteOptions,
    array_to_columns, to_parquet_schema, try_forward_column,
};
use polars_plan::dsl::{FileScanIR, FileWriteFormat, ScanSources, SinkTarget, SinkTypeIR};
use polars_plan::plans::expr_ir::ExprIR;
use polars_plan::plans::{AExpr, IR, is_elementwise_rec, is_inherently_nondeterministic};
use polars_plan::utils::aexpr_to_leaf_names_iter;
use polars_utils::arena::{Arena, Node};
use polars_utils::mmap::MMapSemaphore;
use rayon::prelude::*;

enum OutputColumn {
    Source(usize),
    Compute(Arc<dyn PhysicalExpr>),
}

struct Projection {
    outputs: Vec<OutputColumn>,
    dep_indices: Vec<usize>,
}

impl Projection {
    fn new(
        exprs: &[ExprIR],
        output_schema: &Schema,
        scan_schema: &Schema,
        expr_arena: &mut Arena<AExpr>,
    ) -> PolarsResult<Self> {
        let mut deps = PlIndexSet::default();
        for expr in exprs {
            if !matches!(expr_arena.get(expr.node()), AExpr::Column(_)) {
                deps.extend(aexpr_to_leaf_names_iter(expr.node(), expr_arena).cloned());
            }
        }
        let input_schema: SchemaRef = Arc::new(
            deps.iter()
                .map(|name| Ok((name.clone(), scan_schema.try_get(name)?.clone())))
                .collect::<PolarsResult<_>>()?,
        );
        let dep_indices = deps
            .iter()
            .map(|name| scan_schema.try_get_full(name).map(|t| t.0))
            .collect::<PolarsResult<Vec<_>>>()?;
        let outputs = output_schema
            .iter_names()
            .map(|name| {
                let source = if let Some(expr) = exprs.iter().find(|e| e.output_name() == name) {
                    match expr_arena.get(expr.node()) {
                        AExpr::Column(input) => input,
                        _ => {
                            return create_physical_expr(
                                expr,
                                expr_arena,
                                &input_schema,
                                &mut ExpressionConversionState::new(false),
                            )
                            .map(OutputColumn::Compute);
                        },
                    }
                } else {
                    name
                };
                Ok(OutputColumn::Source(scan_schema.try_get_full(source)?.0))
            })
            .collect::<PolarsResult<Vec<_>>>()?;
        Ok(Self {
            outputs,
            dep_indices,
        })
    }
}

fn chunk_bytes(file: &Buffer<u8>, chunk: &ColumnChunkMetadata) -> PolarsResult<Buffer<u8>> {
    let range = chunk.byte_range()?;
    polars_ensure!(range.start <= range.end && range.end <= file.len() as u64, ComputeError: "Parquet column chunk outside file");
    Ok(file
        .clone()
        .sliced(range.start as usize..range.end as usize))
}

fn decode(
    file: &Buffer<u8>,
    group: &RowGroupMetadata,
    i: usize,
    schema: &ArrowSchema,
) -> PolarsResult<Column> {
    let field = schema.get_at_index(i).unwrap().1;
    let chunk = &group.parquet_columns()[i];
    let (arrays, _) = polars_io::prelude::_internal::to_deserializer(
        vec![(chunk, chunk_bytes(file, chunk)?)],
        field.clone(),
        None,
    )?;
    Ok(Series::try_from((field, arrays))?.into_column())
}

fn encode(
    column: &Column,
    field: &Field,
    target: &ParquetType,
    encodings: &[Encoding],
    options: WriteOptions,
) -> PolarsResult<Vec<CompressedPage>> {
    let array = column
        .as_materialized_series()
        .rechunk()
        .to_arrow_with_field(0, Cow::Borrowed(field), true)?;
    let mut columns = array_to_columns(array, target.clone(), options, encodings)?;
    let [pages] = columns.as_mut_slice() else {
        unreachable!()
    };
    Ok(Compressor::new_from_vec(
        pages.map(|p| p.map_err(ParquetError::from)),
        options.compression,
        vec![],
    )
    .collect::<Result<_, _>>()?)
}

fn flat_scalar(dtype: &DataType) -> bool {
    dtype.is_primitive() || dtype.is_temporal() || dtype.is_decimal()
}

pub(super) fn try_run(
    root: Node,
    ir: &Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
) -> PolarsResult<bool> {
    let IR::Sink {
        input,
        payload: SinkTypeIR::File(sink),
    } = ir.get(root)
    else {
        return Ok(false);
    };
    #[allow(irrefutable_let_patterns)]
    let FileWriteFormat::Parquet(options) = &sink.file_format else {
        return Ok(false);
    };
    if options.data_page_size.is_some()
        || options.encryption.is_some()
        || options.arrow_schema.is_some()
        || !(options.statistics == Default::default() || options.statistics.is_empty())
        || sink.unified_sink_args.sinked_paths_callback.is_some()
        || polars_config::config().force_async()
        || [
            "POLARS_TRACK_METRICS",
            "POLARS_LOG_METRICS",
            "POLARS_VISUALIZE_IR",
            "POLARS_VISUALIZE_PHYSICAL_PLAN",
        ]
        .iter()
        .any(|name| std::env::var_os(name).is_some())
    {
        return Ok(false);
    }
    let SinkTarget::Path(path) = &sink.target else {
        return Ok(false);
    };
    if path.has_scheme() {
        return Ok(false);
    }

    let output_schema = ir.get(*input).schema(ir).into_owned();
    let (scan, exprs): (_, &[ExprIR]) = match ir.get(*input) {
        IR::HStack { input, exprs, .. } => (*input, exprs),
        IR::Select { input, expr, .. } => (*input, expr),
        IR::SimpleProjection { input, .. } => (*input, &[]),
        IR::Scan { .. } => (*input, &[]),
        _ => return Ok(false),
    };
    if !output_schema.iter_values().all(flat_scalar)
        || exprs.iter().any(|e| {
            !is_elementwise_rec(e.node(), expr_arena)
                || is_inherently_nondeterministic(e.node(), expr_arena)
        })
    {
        return Ok(false);
    }
    let IR::Scan {
        sources,
        scan_type,
        predicate: None,
        hive_parts: None,
        file_info,
        unified_scan_args: args,
        ..
    } = ir.get(scan)
    else {
        return Ok(false);
    };
    let FileScanIR::Parquet {
        options: scan_options,
        ..
    } = scan_type.as_ref()
    else {
        return Ok(false);
    };
    if args.has_row_index_or_slice()
        || scan_options.low_memory
        || args.schema.is_some()
        || scan_options.schema.is_some()
        || scan_options.decryption.is_some()
        || args.column_mapping.is_some()
        || args.field_selection.is_some()
        || args.default_values.is_some()
        || args.deletion_files.is_some()
        || args.include_file_paths.is_some()
        || args.hive_partitions.is_some()
        || !file_info.schema.iter_values().all(flat_scalar)
    {
        return Ok(false);
    }

    let projection = Projection::new(exprs, &output_schema, &file_info.schema, expr_arena)?;
    if !projection
        .outputs
        .iter()
        .any(|c| matches!(c, OutputColumn::Source(_)))
    {
        return Ok(false);
    }

    let file = match sources {
        ScanSources::Paths(paths) if paths.len() == 1 && !paths[0].has_scheme() => {
            let file =
                polars_utils::io::open_file(&polars_io::resolve_homedir(paths[0].as_std_path()))?;
            Buffer::from_owner(MMapSemaphore::new_from_file(&file)?)
        },
        ScanSources::Buffers(buffers) if buffers.len() == 1 => buffers[0].clone(),
        _ => return Ok(false),
    };
    let metadata = read_metadata(&mut Cursor::new(file.as_slice()))?;
    let source_schema = infer_schema(&metadata)?;
    if Schema::from_arrow_schema(&source_schema) != *file_info.schema
        || metadata.schema().fields().len() != source_schema.len()
        || metadata
            .schema()
            .fields()
            .iter()
            .zip(source_schema.iter_names())
            .any(|(f, n)| !matches!(f, ParquetType::PrimitiveType(p) if &p.field_info.name == n))
        || metadata.row_groups.iter().any(|g| {
            g.parquet_columns()
                .iter()
                .any(ColumnChunkMetadata::is_encrypted)
        })
    {
        return Ok(false);
    }
    if metadata.row_groups.is_empty()
        || metadata.num_rows > IdxSize::MAX as usize
        || metadata.row_groups.iter().enumerate().any(|(i, g)| {
            let n = g.num_rows();
            n == 0
                || options.row_group_size.is_some_and(|size| {
                    n > size || (i + 1 < metadata.row_groups.len() && n != size)
                })
        })
    {
        return Ok(false);
    }

    let arrow = polars_io::schema_to_arrow_checked(&output_schema, options.compat_level(), "")?;
    let target_schema = to_parquet_schema(&arrow)?;
    let encodings = get_encodings(&arrow);
    let write_options = WriteOptions {
        version: Version::V1,
        statistics: options.statistics,
        compression: options.compression.into(),
        data_page_size: None,
    };

    // Opening a new file atomically also excludes aliases of the mapped input.
    let path = polars_io::resolve_homedir(path.as_std_path());
    if sink.unified_sink_args.mkdir
        && let Some(parent) = path.parent()
    {
        std::fs::create_dir_all(parent)?;
    }
    let mut dest = match std::fs::File::create_new(&path) {
        Ok(file) => Writable::Local(file),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => return Ok(false),
        Err(e) => return Err(e.into()),
    };
    let mut buffered = dest.as_buffered();
    let mut writer = BatchedWriter::new(
        Mutex::new(FileWriter::try_new_with_parquet_schema(
            &mut *buffered,
            arrow.clone(),
            target_schema.clone(),
            write_options,
            None,
        )?),
        encodings.clone(),
        write_options,
        false,
        options.key_value_metadata.clone(),
    );
    let state = ExecutionState::new();
    let mut forwarded = 0;
    for group in &metadata.row_groups {
        let rows = group.num_rows();
        let inputs = RAYON.install(|| {
            projection
                .dep_indices
                .par_iter()
                .map(|&i| decode(&file, group, i, &source_schema))
                .collect::<PolarsResult<Vec<_>>>()
        })?;
        let frame = DataFrame::new(rows, inputs)?;
        let encode_output = |(i, output): (usize, &OutputColumn)| -> PolarsResult<_> {
            let field = arrow.get_at_index(i).unwrap().1;
            let target = &target_schema.fields()[i];
            let column = match output {
                OutputColumn::Source(j) => {
                    let chunk = &group.parquet_columns()[*j];
                    if let Some(pages) = try_forward_column(
                        chunk_bytes(&file, chunk)?,
                        chunk,
                        target,
                        rows,
                        write_options,
                    )? {
                        return Ok((pages, true));
                    }
                    let name = source_schema.get_at_index(*j).unwrap().0;
                    match frame.get_column_index(name) {
                        Some(k) => frame.columns()[k].clone(),
                        None => decode(&file, group, *j, &source_schema)?,
                    }
                },
                OutputColumn::Compute(expr) => {
                    expr.evaluate(&frame, &state)?.broadcast_owned_to(rows)?
                },
            };
            polars_ensure!(column.len() == rows, ShapeMismatch: "Parquet column length does not match row group");
            Ok((
                encode(&column, field, target, &encodings[i], write_options)?,
                false,
            ))
        };
        let columns = RAYON.install(|| {
            projection
                .outputs
                .par_iter()
                .enumerate()
                .map(encode_output)
                .collect::<PolarsResult<Vec<_>>>()
        })?;
        let pages = columns
            .into_iter()
            .map(|(pages, direct)| {
                forwarded += usize::from(direct);
                pages
            })
            .collect::<Vec<_>>();
        writer.write_row_group(rows as u64, &pages)?;
    }
    writer.finish()?;
    drop(writer);
    buffered.flush()?;
    drop(buffered);
    dest.close(sink.unified_sink_args.sync_on_close)?;
    if polars_config::config().verbose() {
        eprintln!("[ParquetSink]: forwarded {forwarded} column chunks");
    }
    Ok(true)
}
