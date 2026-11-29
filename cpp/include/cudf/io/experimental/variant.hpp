/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/io/experimental/variant_spec.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/stream>

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

/**
 * @file
 * @brief Utilities for Parquet VARIANT columns read as `struct` of `list<uint8>` children.
 */

namespace CUDF_EXPORT cudf {
namespace io::parquet::experimental {
/**
 * @addtogroup io_readers
 * @{
 */

/**
 * @brief Extract the raw VARIANT-encoded bytes of a nested field by JSONPath-like path.
 *
 * Path grammar:
 *   path  := "$"? first_step step*
 *   first := name | "." name | "[" index "]"
 *   step  := "." name | "[" index "]"
 *   name  := any sequence of bytes other than '.' or '['
 *   index := non-negative base-10 integer (leading zeros are allowed, e.g. "[01]" == "[1]")
 *
 * Examples:
 *   "x"            -> top-level field "x" (leading $ optional)
 *   "$.foo"        -> top-level field "foo"
 *   "$.foo.bar"    -> object descent foo -> bar
 *   "$[0]"         -> first element of a top-level array
 *   "$.a[0].b"     -> object key "a" -> first array element -> object key "b"
 *
 * @param variant_column Struct column (VARIANT materialization) with `list<uint8>` children
 *                       (`metadata`, `value`), plus optional shredded siblings
 * @param path JSONPath-like path string identifying the target field
 * @param status Optional. When provided, filled with `variant_operation_status` values, one per
 *               row. Must be non-nullable, `UINT8`, and have the same row count as
 *               `variant_column`. Any incoming values are overwritten
 * @param stream CUDA stream
 * @param mr Device memory resource
 * @return `list<uint8>` column with the extracted value's encoded bytes. A row is null when the
 *         input row is null, a name is absent, an index is out of bounds, or a step does not match
 *         the current value.
 *
 * @throws std::invalid_argument on empty path or malformed syntax (`[*]` wildcards, negative
 *         indices, out-of-range indices, and quoted names inside `[...]` are not supported); or if
 *         `status` is provided but is nullable, not `UINT8`, or has a different row count than
 *         `variant_column`
 */
[[nodiscard]] std::unique_ptr<column> get_variant_field(
  column_view const& variant_column,
  std::string_view path,
  std::optional<mutable_column_view> status = std::nullopt,
  cuda::stream_ref stream                   = cudf::get_default_stream(),
  cudf::memory_resources mr                 = cudf::get_current_device_resource_ref());

/**
 * @brief Decode a VARIANT value column's blobs into a typed cuDF column.
 *
 * A null value is produced when the input row is null or the encoded type does not match
 * `desired_type`.
 *
 * For a decimal `desired_type`, every encoded width is accepted and each value is rescaled from its
 * own encoded scale to `desired_type.scale()`, truncating toward zero; a value that no longer fits
 * produces a null row with `variant_operation_status::OVERFLOW`.
 *
 * `TIMESTAMP_MICROSECONDS`/`TIMESTAMP_NANOSECONDS` accept both the timezone-adjusted and the NTZ
 * encoding of the same unit, unchanged; no unit conversion is performed.
 *
 * @param values `list<uint8>` column of VARIANT-encoded value bytes
 * @param desired_type Target cuDF type (`STRING`, `INT8`/`INT16`/`INT32`/`INT64`,
 *        `FLOAT32`/`FLOAT64`, `TIMESTAMP_MICROSECONDS`/`TIMESTAMP_NANOSECONDS`, `BOOL8`, or
 *        `DECIMAL32`/`DECIMAL64`/`DECIMAL128`)
 * @param status Optional in-out parameter, `variant_operation_status` values, one per row. Must be
 *        non-nullable, `UINT8`, and have the same row count as `values`. On input, its existing
 *        values are treated as status from a prior `get_variant_field` call: rows already marked
 *        non-success are propagated directly to the output without decoding. It is then
 *        overwritten in place with the final per-row status. Callers with no prior status to
 *        propagate must initialize every row to `variant_operation_status::SUCCESS` before calling
 * @param stream CUDA stream
 * @param mr Device memory resource
 * @return Typed column decoded from the VARIANT value blobs
 *
 * @throws std::invalid_argument if `values` is not a `list<uint8>` column; if `desired_type`
 *         is not one of the supported types listed above; or if `status`
 *         is provided but is nullable, not `UINT8`, or has a different row count than `values`
 */
[[nodiscard]] std::unique_ptr<column> cast_variant(
  column_view const& values,
  data_type desired_type,
  std::optional<mutable_column_view> status = std::nullopt,
  cuda::stream_ref stream                   = cudf::get_default_stream(),
  cudf::memory_resources mr                 = cudf::get_current_device_resource_ref());

/**
 * @brief Decode a VARIANT value column into a signed integer column, accepting every VARIANT
 * integer encoding.
 *
 * Unlike `cast_variant`, which decodes a row only when its encoded width matches `desired_type`,
 * this decodes a row encoded as any of `INT8`, `INT16`, `INT32` or `INT64`: the value is
 * sign-extended and, when it does not fit `desired_type`, the row is null with
 * `variant_operation_status::OVERFLOW`. All other rows get the same value and status as from
 * `cast_variant`: an encoded Variant null gives `VARIANT_NULL`, any other recognized type, object
 * or array gives `TYPE_MISMATCH`, and an empty or truncated blob or an unknown type ID gives
 * `MALFORMED_VARIANT`.
 *
 * @param values `list<uint8>` column of VARIANT-encoded value bytes
 * @param desired_type Target type: `INT8`, `INT16`, `INT32` or `INT64`
 * @param status Optional in-out parameter, as in `cast_variant`
 * @param stream CUDA stream
 * @param mr Device memory resource
 * @return Integer column of type `desired_type` decoded from the VARIANT value blobs
 *
 * @throws std::invalid_argument if `values` is not a `list<uint8>` column; if `desired_type` is
 *         not a signed integer type; or if `status` is provided but is nullable, not `UINT8`, or
 *         has a different row count than `values`
 */
[[nodiscard]] std::unique_ptr<column> cast_variant_integer(
  column_view const& values,
  data_type desired_type,
  std::optional<mutable_column_view> status = std::nullopt,
  cuda::stream_ref stream                   = cudf::get_default_stream(),
  cudf::memory_resources mr                 = cudf::get_current_device_resource_ref());

/**
 * @brief Count the rows of each `variant_operation_status` in a status column.
 *
 * Reads the column once and copies the counts to the host, so that a caller can learn how many
 * rows hold each status with a single synchronization instead of one reduction per status.
 *
 * @param status Non-nullable `UINT8` column of `variant_operation_status` values, such as the
 *        `status` filled by `get_variant_field`, `get_variant_fields` or `cast_variant`
 * @param stream CUDA stream
 * @return One count per status, indexed by the status value, for every `variant_operation_status`
 *
 * @throws std::invalid_argument if `status` is nullable or not `UINT8`, or if it holds a value
 *         that is not a `variant_operation_status`
 */
[[nodiscard]] std::vector<size_type> count_variant_statuses(
  column_view const& status, cuda::stream_ref stream = cudf::get_default_stream());

/**
 * @brief Convenience wrapper: extract a nested object value by path and decode into a typed column.
 *
 * Semantically equivalent to extracting the field with `get_variant_field` and then decoding
 * the extracted `list<uint8>` values with `cast_variant`.
 *
 * @param variant_column Struct column (VARIANT materialization)
 * @param path JSONPath-like path string (see `get_variant_field` for syntax)
 * @param desired_type Target type (see `cast_variant` for the supported types)
 * @param status Optional. When provided, filled with `variant_operation_status` values, one per
 *               row. Must be non-nullable, `UINT8`, and have the same row count as
 *               `variant_column`. Any incoming values are overwritten
 * @param stream CUDA stream
 * @param mr Device memory resource
 * @return Column of `desired_type`
 *
 * @throws std::invalid_argument on empty path or malformed syntax; or if `status` is provided but
 *         is nullable, not `UINT8`, or has a different row count than `variant_column`
 */
[[nodiscard]] std::unique_ptr<column> extract_variant_field(
  column_view const& variant_column,
  std::string_view path,
  data_type desired_type,
  std::optional<mutable_column_view> status = std::nullopt,
  cuda::stream_ref stream                   = cudf::get_default_stream(),
  cudf::memory_resources mr                 = cudf::get_current_device_resource_ref());

/**
 * @brief Extract the raw VARIANT-encoded bytes of several nested fields in one pass.
 *
 * Equivalent to calling `get_variant_field` once per path, but paths that share a prefix resolve
 * that prefix once per row instead of once per path, and all paths are located by a single kernel
 * and copied together.
 *
 * Temporary memory grows as 8 bytes per (path, row) pair while the paths are located, and as 4
 * bytes per pair, alongside the outputs, while they are copied. Extracting many paths from a large
 * column can be split into several calls over subsets of the paths to bound peak memory.
 *
 * @param variant_column Struct column (VARIANT materialization)
 * @param paths JSONPath-like path strings (see `get_variant_field` for syntax); duplicate and
 *              overlapping paths are allowed
 * @param statuses Optional. When non-empty, one status column per path, each as `status` in
 *                 `get_variant_field`
 * @param stream CUDA stream
 * @param mr Memory resources used for the returned table and temporary allocations
 * @return Table of one `list<uint8>` column per path, in the order the paths were given. Row
 *         nullability matches `get_variant_field`
 *
 * @throws std::invalid_argument if any path is empty or malformed; or if `statuses` is neither
 *         empty nor one column per path, or any of its columns is nullable, not `UINT8`, or has a
 *         different row count than `variant_column`
 */
[[nodiscard]] std::unique_ptr<table> get_variant_fields(
  column_view const& variant_column,
  std::span<std::string_view const> paths,
  std::span<mutable_column_view const> statuses = {},
  cuda::stream_ref stream                       = cudf::get_default_stream(),
  cudf::memory_resources mr                     = cudf::get_current_device_resource_ref());

/**
 * @brief Convenience wrapper: extract several nested fields by path and decode each into a typed
 * column.
 *
 * Semantically equivalent to `extract_variant_field` per path, sharing the work of resolving common
 * path prefixes.
 *
 * Peak memory is that of `get_variant_fields` plus the typed outputs, since the raw bytes of every
 * path are held until all paths are decoded.
 *
 * @param variant_column Struct column (VARIANT materialization)
 * @param paths JSONPath-like path strings (see `get_variant_fields` for syntax and for which path
 *              sets are allowed)
 * @param desired_types Target type of each path's output column; parallels `paths` (see
 *                      `cast_variant` for the supported types)
 * @param statuses Optional. When non-empty, one status column per path, each as `status` in
 *                 `extract_variant_field`
 * @param stream CUDA stream
 * @param mr Memory resources used for the returned table and temporary allocations
 * @return Table of one column per path, in the order the paths were given
 *
 * @throws std::invalid_argument if any path is empty or malformed, if `paths` and `desired_types`
 *         differ in size, if a desired type is unsupported; or if `statuses` is neither empty nor
 *         one column per path, or any of its columns is nullable, not `UINT8`, or has a different
 *         row count than `variant_column`
 */
[[nodiscard]] std::unique_ptr<table> extract_variant_fields(
  column_view const& variant_column,
  std::span<std::string_view const> paths,
  std::span<data_type const> desired_types,
  std::span<mutable_column_view const> statuses = {},
  cuda::stream_ref stream                       = cudf::get_default_stream(),
  cudf::memory_resources mr                     = cudf::get_current_device_resource_ref());

/**
 * @brief How Spark's TRY cast to `STRING` prints a value stored as `DOUBLE` or `FLOAT`, for
 * `extract_variant_fields_options::spark_float_to_string`.
 */
enum class spark_float_to_string_format : uint8_t {
  NONE,    ///< Not converted: such a row stays `TYPE_MISMATCH`
  JAVA17,  ///< As Java 17's `Double.toString` and `Float.toString`, which Spark uses on Java 17-18
};

/**
 * @brief Options for `extract_typed_variant_fields`.
 */
struct extract_variant_fields_options {
  /**
   * @brief Empty, or one flag per path. A set flag decodes that path as `cast_variant_integer`
   * does, accepting every VARIANT integer width; its desired type must then be a signed integer.
   */
  std::vector<bool> any_width_integer{};
  /**
   * @brief Empty, or one flag per path. A set flag makes that path convert a value stored as
   * another type as Spark's `try_variant_get` does: Spark casts the stored value, typed as
   * `BIGINT` (every integer width), `DOUBLE`, `FLOAT`, `DECIMAL(p, s)` of the value, `BOOLEAN` and
   * so on, to the target with `Cast(..., EvalMode.TRY)`. The flagged path's desired type must be
   * `BOOL8`, `INT8`, `INT16`, `INT32`, `INT64`, `FLOAT32`, `FLOAT64` or `STRING`, or a decimal
   * type whose `spark_decimal_precisions` entry is set.
   *
   * Converted natively (see `extract_typed_variant_fields` for the statuses):
   * - to `BOOL8`: integers, `DOUBLE`, `FLOAT` and decimals, true when not zero (NaN is true);
   * - to the integers: integers, checked against the target's range; `DOUBLE` and `FLOAT`,
   *   truncated toward zero once Spark's range check passes (`floor(v) <= MAX && ceil(v) >= MIN`,
   *   so NaN and infinities fail, and a value of 2^63 gives `INT64` max); decimals to `INT64`,
   *   truncated toward zero; decimals to `INT8`, `INT16` and `INT32` as Spark does, through the
   *   correctly rounded `DOUBLE` of the decimal, truncated, so that, for example, a decimal just
   *   below 6 by less than half a `DOUBLE` unit gives 6; booleans, as 1 or 0;
   * - to `FLOAT64`: integers and `FLOAT` exactly as Java converts them; decimals when the result
   *   is provably the correctly rounded one (`BigDecimal.doubleValue`): after dropping the
   *   trailing fractional zeros, scale 0 with a value in the `INT64` range, or an unscaled value
   *   below 2^53 in magnitude with scale at most 22; booleans as 1 or 0;
   * - to `FLOAT32`: integers and `DOUBLE`, rounded to nearest even as Java does; decimals in the
   *   same range as for `FLOAT64`, rounded once more to `FLOAT32` unless the `FLOAT64` result is
   *   exactly halfway between two `FLOAT32` values; booleans as 1 or 0;
   * - to `STRING`: booleans (`true`, `false`), integers (`Long.toString`), decimals as Spark's
   *   cast prints them in `try_variant_get` (the plain digits of the value with its trailing
   *   fractional zeros dropped, never in scientific notation: `0.0000001`, `100`, `1.5`), UUIDs
   *   in their canonical lowercase 8-4-4-4-12 form, and `DOUBLE` and `FLOAT` as
   *   `spark_float_to_string` says;
   * - to a Spark decimal target (`spark_decimal_precisions`): integers and booleans (1 or 0),
   *   exactly, or `OVERFLOW` when the value needs more digits than the target's precision.
   *
   * Other stored types, decimals outside the ranges above, `DOUBLE` and `FLOAT` to decimals (and
   * to `STRING` unless `spark_float_to_string` is set), and dates and timestamps are not converted
   * and keep `TYPE_MISMATCH`.
   */
  std::vector<bool> spark_try_cast{};
  /**
   * @brief Empty, or one precision per path. A nonzero precision `p` makes a path whose desired
   * type is `DECIMAL32`, `DECIMAL64` or `DECIMAL128` with scale `-s` decode as Spark's
   * `try_variant_get(v, path, 'decimal(p, s)')` does; `0` keeps the `cast_variant` decoding,
   * which truncates. `p` must be at most the type's digits (9, 18 or 38), and `s` at least 0 and
   * at most `p`; a nonzero entry for any other type is invalid.
   *
   * A stored decimal of any width is read as Spark reads it (`VariantUtil.checkDecimal`: at most
   * 9, 18 or 38 digits and a scale no larger, for the 4, 8 and 16 byte widths; else
   * `MALFORMED_VARIANT`, since Spark fails the query), rescaled to scale `s` rounding half away
   * from zero (`ROUND_HALF_UP`), and is `OVERFLOW` (null, as Spark's TRY cast gives) when the
   * result needs more than `p` digits. A value of another type is `TYPE_MISMATCH`, unless the
   * path is also flagged in `spark_try_cast` and it is an integer or a boolean.
   */
  std::vector<int32_t> spark_decimal_precisions{};
  /**
   * @brief How a path flagged in `spark_try_cast` whose desired type is `STRING` converts a value
   * stored as `DOUBLE` or `FLOAT`. `NONE`, the default, leaves such a row `TYPE_MISMATCH`.
   *
   * `JAVA17` gives the text that Spark's cast prints when it runs on Java 17 or 18:
   * `Double.toString` of a `DOUBLE` and `Float.toString` of a `FLOAT` (which works on the value's
   * own 24-bit significand, so it differs from `Double.toString` of the widened value), as Java
   * 17's `FloatingDecimal` computes them. Its digits are not always the shortest that round-trip
   * (`1.23456789012345664E17`, `1.23456792E8`, `4.9E-324`); the value is in plain notation when
   * 10^-3 <= |v| < 10^7 (`0.001`, `1234567.0`) and in `d.dddE[-]n` notation otherwise, with at
   * least one digit after the point, and `-0.0`, `NaN`, `Infinity` and `-Infinity` are kept.
   * Java 19 and later print the shortest digits instead (JDK-4511638), so this must not be used
   * for Spark running on them. A truncated payload is `MALFORMED_VARIANT`.
   */
  spark_float_to_string_format spark_float_to_string{spark_float_to_string_format::NONE};
  /**
   * @brief Primitive type IDs (`variant_primitive_type` values, or any other 6-bit ID) that a
   * path may not step through. Bit `i` set means a path step, that is any step but the last,
   * taken from a primitive value with type ID `i` gives `variant_operation_status::UNKNOWN_TYPE`
   * instead of `MISSING_PATH`. The final value of a path is not checked.
   */
  uint64_t unknown_type_mask{0};
  /// Whether to return each path's per-row final status
  bool return_statuses{false};
  /**
   * @brief Whether to return, for each path, the stored type of the rows that did not decode
   * because their value has another type: a per-row column and per-type counts (see
   * `extracted_variant_fields::source_types`)
   */
  bool return_source_types{false};
};

/**
 * @brief The `extracted_variant_fields::source_types` value of a row whose status is not
 * `variant_operation_status::TYPE_MISMATCH`.
 */
constexpr uint8_t variant_no_source_type = 255;

/**
 * @brief Result of `extract_typed_variant_fields`.
 */
struct extracted_variant_fields {
  /// One typed column per path, in the order the paths were given
  std::unique_ptr<table> columns;
  /**
   * @brief One non-nullable `UINT8` column of final `variant_operation_status` values per path
   * when `extract_variant_fields_options::return_statuses` is set, else empty
   */
  std::vector<std::unique_ptr<column>> statuses;
  /**
   * @brief For each path, the number of rows with each final status, indexed by the status
   * value. A row is valid exactly when its status is `SUCCESS`, so a path's null count is its row
   * count minus its `SUCCESS` count
   */
  std::vector<std::array<size_type, num_variant_operation_statuses>> status_counts;
  /**
   * @brief One non-nullable `UINT8` column per path when
   * `extract_variant_fields_options::return_source_types` is set, else empty.
   *
   * A row whose final status is `variant_operation_status::TYPE_MISMATCH` holds the
   * `variant_logical_type` of the value stored at the path, as `get_variant_type_id` gives it for
   * that value (every integer width is `LONG_VALUE`, every decimal width `DECIMAL`, both string
   * encodings `STRING`). Every other row holds `variant_no_source_type`.
   */
  std::vector<std::unique_ptr<column>> source_types;
  /**
   * @brief For each path, when `extract_variant_fields_options::return_source_types` is set, the
   * number of `TYPE_MISMATCH` rows of each stored type, indexed by the `variant_logical_type`
   * value; else empty. They sum to the path's `TYPE_MISMATCH` count, and come back with the
   * status counts, with no further synchronization
   */
  std::vector<std::array<size_type, num_variant_logical_types>> source_type_counts;
};

/**
 * @brief Extract several nested fields by path and decode each into a typed column in one pass,
 * returning each path's status counts.
 *
 * Each output column and status equals what `get_variant_fields` followed by `cast_variant` on
 * that path's raw bytes gives (or `cast_variant_integer`, for a path whose
 * `any_width_integer` flag is set), with the status of `get_variant_fields` passed to the cast.
 * The raw bytes are never materialized: the located values are decoded in place, all paths at
 * once, and strings are copied straight from the VARIANT values into the output. The per-path
 * status counts and null counts come back with a single synchronization.
 *
 * With `options.spark_try_cast` set for a path, a value stored as another type is converted in
 * the same pass as Spark's `try_variant_get` converts it (see
 * `extract_variant_fields_options::spark_try_cast` for the pairs). The status of such a row is:
 * - `SUCCESS` when it was converted;
 * - `OVERFLOW` when Spark's cast gives null for the value (an integer, `DOUBLE`, `FLOAT` or
 *   decimal out of the target's range, NaN or an infinity to an integer); the value is null, as
 *   in Spark, and is distinct from a row that was not converted;
 * - `MALFORMED_VARIANT` when the stored value of a type that would be converted is malformed:
 *   a truncated payload, or a decimal that Spark rejects when it reads it (more digits than its
 *   width holds, 9, 18 or 38, or a scale above that);
 * - `TYPE_MISMATCH` when the pair is not converted natively; the caller converts it, and with
 *   `options.return_source_types` its stored type is reported as for any `TYPE_MISMATCH` row.
 * Every other status is as without the flag. `INVALID_CONVERSION` is not produced.
 *
 * A decimal path with a `options.spark_decimal_precisions` entry is decoded as Spark's
 * `try_variant_get` with that decimal type: a stored decimal is `SUCCESS` (rescaled half up),
 * `OVERFLOW` (more digits than the precision; Spark's TRY cast gives null) or `MALFORMED_VARIANT`
 * (a truncated payload, or a decimal Spark rejects when it reads it); with `spark_try_cast`, an
 * integer or a boolean is `SUCCESS` or `OVERFLOW` the same way; any other stored type is
 * `TYPE_MISMATCH`. A missing path, a Variant null and a null row have the same statuses as for
 * every other target.
 *
 * With `options.return_source_types`, the same pass also records the stored type of every
 * `TYPE_MISMATCH` row and counts those rows by stored type, so that a caller can decode them as
 * their own type and convert them, without another pass over the VARIANT values to learn which
 * types are there. The counts come back with the status counts.
 *
 * Temporary memory grows as 9 bytes per (path, row) pair (8 when statuses are returned), alongside
 * the outputs.
 *
 * @param variant_column Struct column (VARIANT materialization)
 * @param paths JSONPath-like path strings (see `get_variant_field` for syntax); duplicate and
 *              overlapping paths are allowed
 * @param desired_types Target type of each path's output column; parallels `paths` (see
 *                      `cast_variant` for the supported types)
 * @param options Per-path integer decoding, Spark's TRY cast and decimal types, how `DOUBLE` and
 *                `FLOAT` values are printed, the unknown type IDs, and whether to return statuses
 *                and source types
 * @param stream CUDA stream
 * @param mr Memory resources used for the returned columns and temporary allocations
 * @return The typed columns, optional statuses, the status counts of every path, and optional
 *         source types and their counts
 *
 * @throws std::invalid_argument if any path is empty or malformed, if `paths` and `desired_types`
 *         differ in size, if a desired type is unsupported, if `options.any_width_integer` is
 *         neither empty nor one flag per path or sets a flag for a type that is not a signed
 *         integer, if `options.spark_try_cast` is neither empty nor one flag per path or sets
 *         a flag for a type it does not convert to, if `options.spark_decimal_precisions` is
 *         neither empty nor one entry per path or holds an invalid precision for its type, or if
 *         `options.spark_float_to_string` is not one of its enumerators
 * @throws std::overflow_error if a string path's total bytes exceed the `size_type` limit
 */
[[nodiscard]] extracted_variant_fields extract_typed_variant_fields(
  column_view const& variant_column,
  std::span<std::string_view const> paths,
  std::span<data_type const> desired_types,
  extract_variant_fields_options const& options = {},
  cuda::stream_ref stream                       = cudf::get_default_stream(),
  cudf::memory_resources mr                     = cudf::get_current_device_resource_ref());

/**
 * @brief Return the logical type of each VARIANT value blob in a `list<uint8>` column.
 *
 * Classifies only the value_metadata header byte; does not validate the remaining payload.
 * A recognized header returns its logical type even when the payload is truncated. A null output
 * row is produced when the input row is null, the blob is empty, or the header carries an
 * unrecognized type. An encoded Variant null (NULLVAL) produces a valid `NULL_VALUE` row.
 *
 * @param values `list<uint8>` column of VARIANT-encoded value bytes
 * @param stream CUDA stream
 * @param mr Device memory resource
 * @return `UINT8` column of `variant_logical_type` values cast to `uint8_t`
 *
 * @throws std::invalid_argument if `values` is not a `list<uint8>` column
 */
[[nodiscard]] std::unique_ptr<column> get_variant_type_id(
  column_view const& values,
  cuda::stream_ref stream   = cudf::get_default_stream(),
  cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/** @} */
}  // namespace io::parquet::experimental
}  // namespace CUDF_EXPORT cudf
