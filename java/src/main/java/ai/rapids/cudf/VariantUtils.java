/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package ai.rapids.cudf;

import java.util.Arrays;
import java.util.EnumSet;
import java.util.Objects;

/**
 * Utility methods for cuDF's experimental Parquet Variant extraction APIs.
 */
public class VariantUtils {
  static {
    NativeDepsLoader.loadNativeDeps();
  }

  // Keep in sync with the target types accepted by cuDF Variant extraction/cast:
  // cpp/include/cudf/io/experimental/variant.hpp and
  // cpp/src/io/parquet/experimental/variant_extract.cu:is_variant_castable.
  private static final EnumSet<DType.DTypeEnum> SUPPORTED_TYPE_IDS = EnumSet.of(
      DType.DTypeEnum.STRING, DType.DTypeEnum.INT8, DType.DTypeEnum.INT16,
      DType.DTypeEnum.INT32, DType.DTypeEnum.INT64, DType.DTypeEnum.FLOAT32,
      DType.DTypeEnum.FLOAT64, DType.DTypeEnum.BOOL8, DType.DTypeEnum.DECIMAL32,
      DType.DTypeEnum.DECIMAL64, DType.DTypeEnum.DECIMAL128,
      DType.DTypeEnum.TIMESTAMP_MICROSECONDS, DType.DTypeEnum.TIMESTAMP_NANOSECONDS);

  private VariantUtils() {}

  private static void validateTargetType(DType targetType) {
    Objects.requireNonNull(targetType, "targetType");
    if (!SUPPORTED_TYPE_IDS.contains(targetType.getTypeId())) {
      throw new IllegalArgumentException("unsupported Variant target type: " + targetType +
          "; supported type IDs are " + SUPPORTED_TYPE_IDS);
    }
  }

  private static final EnumSet<DType.DTypeEnum> INTEGER_TYPE_IDS = EnumSet.of(
      DType.DTypeEnum.INT8, DType.DTypeEnum.INT16, DType.DTypeEnum.INT32, DType.DTypeEnum.INT64);

  // The target types a path can convert values of other types to with Spark's TRY cast; keep in
  // sync with cpp/src/io/parquet/experimental/variant_extract.cu:extract_typed_variant_fields.
  private static final EnumSet<DType.DTypeEnum> TRY_CAST_TYPE_IDS = EnumSet.of(
      DType.DTypeEnum.BOOL8, DType.DTypeEnum.INT8, DType.DTypeEnum.INT16, DType.DTypeEnum.INT32,
      DType.DTypeEnum.INT64, DType.DTypeEnum.FLOAT32, DType.DTypeEnum.FLOAT64,
      DType.DTypeEnum.STRING);

  private static void validateIntegerTargetType(DType targetType) {
    Objects.requireNonNull(targetType, "targetType");
    if (!INTEGER_TYPE_IDS.contains(targetType.getTypeId())) {
      throw new IllegalArgumentException(
          "unsupported Variant integer target type: " + targetType);
    }
  }

  private static void validateStatus(ColumnView status, String name) {
    Objects.requireNonNull(status, name);
    if (!DType.UINT8.equals(status.getType())) {
      throw new IllegalArgumentException(
          name + " must have type UINT8, found " + status.getType());
    }
    if (status.getValid() != null) {
      throw new IllegalArgumentException(
          name + " must not have a validity buffer, even when all rows are valid");
    }
  }

  private static void validatePriorStatus(ColumnView values, ColumnView priorStatus) {
    Objects.requireNonNull(priorStatus, "priorStatus");
    if (!DType.UINT8.equals(priorStatus.getType())) {
      throw new IllegalArgumentException(
          "prior Variant status must have type UINT8, found " + priorStatus.getType());
    }
    if (values.getRowCount() != priorStatus.getRowCount()) {
      throw new IllegalArgumentException(
          "prior Variant status row count must match the value row count");
    }
    if (priorStatus.getValid() != null) {
      throw new IllegalArgumentException(
          "prior Variant status must not have a validity buffer, even when all rows are valid");
    }
  }

  private static void validatePaths(String[] paths) {
    Objects.requireNonNull(paths, "paths");
    for (int i = 0; i < paths.length; i++) {
      Objects.requireNonNull(paths[i], "paths[" + i + "]");
    }
  }

  private static void validateTargetTypes(
      String[] paths, DType[] targetTypes, int[] typeIds, int[] scales) {
    Objects.requireNonNull(targetTypes, "targetTypes");
    if (targetTypes.length != paths.length) {
      throw new IllegalArgumentException("targetTypes length " + targetTypes.length +
          " does not match paths length " + paths.length);
    }
    for (int i = 0; i < targetTypes.length; i++) {
      DType targetType = targetTypes[i];
      Objects.requireNonNull(targetType, "targetTypes[" + i + "]");
      validateTargetType(targetType);
      typeIds[i] = targetType.getTypeId().getNativeId();
      scales[i] = targetType.getScale();
    }
  }

  private static void closeAll(ColumnVector[] columns, Throwable error) {
    for (ColumnVector column : columns) {
      if (column != null) {
        try {
          column.close();
        } catch (Throwable failure) {
          error.addSuppressed(failure);
        }
      }
    }
  }

  private static ColumnVector[] toColumns(long[] columnHandles, int expectedCount) {
    ColumnVector[] columns = ColumnVector.getColumnVectorsFromPointers(columnHandles);
    if (columns.length != expectedCount) {
      IllegalStateException error = new IllegalStateException("expected " + expectedCount +
          " Variant result columns, found " + columns.length);
      closeAll(columns, error);
      throw error;
    }
    return columns;
  }

  /**
   * Wrap value handles followed by status handles into {@code results}, which has one element
   * per path. On failure every column is closed exactly once before the exception propagates.
   */
  private static VariantOperationResult[] toResults(
      long[] columnHandles, VariantOperationResult[] results) {
    int numPaths = results.length;
    ColumnVector[] columns = toColumns(columnHandles, 2 * numPaths);
    try {
      for (int i = 0; i < numPaths; i++) {
        results[i] = new VariantOperationResult(columns[i], columns[numPaths + i]);
      }
      return results;
    } catch (Throwable t) {
      // The results share these columns, so close the columns rather than the results.
      closeAll(columns, t);
      throw t;
    }
  }

  /**
   * Extract raw Variant-encoded value bytes at {@code path} from a Variant struct column.
   *
   * @param variantStruct Variant materialization: STRUCT(metadata LIST&lt;UINT8&gt;,
   *                      value LIST&lt;UINT8&gt;, optional shredded children...)
   * @param path JSONPath-like path accepted by cuDF's Variant extractor. Object-field steps use
   *             dot notation and zero-based array-index steps use bracket notation, for example
   *             {@code x}, {@code $.x.y}, {@code $[0]}, or {@code $.a[0].b}. Missing fields,
   *             out-of-bounds indices, and container mismatches produce null rows. Wildcards,
   *             negative indices, and quoted names inside brackets are not supported.
   * @return LIST&lt;UINT8&gt; column of raw encoded Variant values
   */
  public static ColumnVector getVariantFieldValue(ColumnView variantStruct, String path) {
    Objects.requireNonNull(variantStruct, "variantStruct");
    Objects.requireNonNull(path, "path");
    return new ColumnVector(getVariantFieldValue(variantStruct.getNativeView(), path));
  }

  /**
   * Extract raw Variant-encoded value bytes and return a per-row operation status.
   *
   * <p>The value result has the same behavior as {@link #getVariantFieldValue(ColumnView, String)}.
   * A terminal encoded Variant null remains a valid raw value and has
   * {@link VariantOperationStatus#VARIANT_NULL} status. Other statuses distinguish SQL-null rows,
   * missing paths, and malformed encodings.
   *
   * @param variantStruct Variant materialization
   * @param path JSONPath-like path accepted by cuDF's Variant extractor
   * @return owning value and status columns
   */
  public static VariantOperationResult getVariantFieldValueWithStatus(
      ColumnView variantStruct, String path) {
    Objects.requireNonNull(variantStruct, "variantStruct");
    Objects.requireNonNull(path, "path");
    return new VariantOperationResult(
        getVariantFieldValueWithStatus(variantStruct.getNativeView(), path));
  }

  /**
   * Return the logical type ID of each raw Variant-encoded value.
   *
   * <p>The input must be a LIST&lt;UINT8&gt; column. The result is a UINT8 column containing the
   * IDs defined by {@link VariantLogicalType}. A result row is null when the input row is null,
   * the value blob is empty, or its header is unrecognized. An encoded Variant null is represented
   * by a valid {@link VariantLogicalType#NULL_VALUE} row. Only the header byte is inspected, so a
   * recognized header is classified even if the remaining payload is truncated.
   * Timestamp logical IDs distinguish timezone-adjusted from NTZ encodings, but do not
   * distinguish microsecond from nanosecond units.
   *
   * <p>This API mirrors an experimental libcudf API and is subject to change.
   *
   * @param valueBytes LIST&lt;UINT8&gt; column of raw Variant-encoded values
   * @return owning UINT8 column of logical type IDs
   */
  public static ColumnVector getVariantTypeId(ColumnView valueBytes) {
    Objects.requireNonNull(valueBytes, "valueBytes");
    return new ColumnVector(getVariantTypeId(valueBytes.getNativeView()));
  }

  /**
   * Decode raw Variant-encoded value bytes into {@code targetType}. Supported target types are
   * {@link DType#STRING}, {@link DType#INT8}, {@link DType#INT16}, {@link DType#INT32},
   * {@link DType#INT64}, {@link DType#FLOAT32}, {@link DType#FLOAT64}, {@link DType#BOOL8},
   * {@link DType#TIMESTAMP_MICROSECONDS}, {@link DType#TIMESTAMP_NANOSECONDS},
   * and decimal types created with {@link DType#create(DType.DTypeEnum, int)} using
   * {@link DType.DTypeEnum#DECIMAL32}, {@link DType.DTypeEnum#DECIMAL64}, or
   * {@link DType.DTypeEnum#DECIMAL128}. Except for the timestamp encodings described below,
   * non-decimal decoding requires the encoded physical type to exactly match {@code targetType};
   * no numeric conversions are performed. Any encoded decimal width can be decoded to any
   * supported decimal width. Decimal values are rescaled to the target scale, truncating toward
   * zero when fractional digits are discarded. Input nulls,
   * encoded Variant nulls, physical-type mismatches, malformed values, and decimal overflows
   * produce null output rows.
   *
   * <p>The target decimal scale uses cuDF's base-10 exponent convention: scale {@code -2}
   * represents hundredths, while scale {@code 2} represents hundreds. Overflow is checked against
   * the target's integer storage width; no declared decimal precision is enforced.
   *
   * <p>Timestamp targets accept both timezone-adjusted and NTZ encodings of the same unit
   * and preserve the signed 64-bit payload unchanged. No timezone or unit conversion is
   * performed. Mismatched units and truncated timestamp payloads produce null rows.
   */
  public static ColumnVector castVariantValue(ColumnView valueBytes, DType targetType) {
    Objects.requireNonNull(valueBytes, "valueBytes");
    validateTargetType(targetType);
    return new ColumnVector(castVariantValue(
        valueBytes.getNativeView(), targetType.getTypeId().getNativeId(), targetType.getScale()));
  }

  /**
   * Decode raw Variant values and return a per-row operation status.
   *
   * <p>The status distinguishes successful decoding, SQL-null input, encoded Variant null,
   * physical-type mismatch, malformed input, and decimal overflow
   * ({@link VariantOperationStatus#OVERFLOW}). The status column is initialized to
   * {@link VariantOperationStatus#SUCCESS} before the native cast.
   *
   * <p>Supported target types and decoding semantics match
   * {@link #castVariantValue(ColumnView, DType)}.
   *
   * @param valueBytes LIST&lt;UINT8&gt; column of raw Variant-encoded values
   * @param targetType decoded output type
   * @return owning value and status columns
   */
  public static VariantOperationResult castVariantValueWithStatus(
      ColumnView valueBytes, DType targetType) {
    Objects.requireNonNull(valueBytes, "valueBytes");
    validateTargetType(targetType);
    return new VariantOperationResult(castVariantValueWithStatus(
        valueBytes.getNativeView(), targetType.getTypeId().getNativeId(),
        targetType.getScale(), 0));
  }

  /**
   * Decode raw Variant values while propagating status from an earlier raw extraction.
   *
   * <p>The incoming status is copied before the native call and is never modified. Rows whose
   * incoming status is not {@link VariantOperationStatus#SUCCESS} are not decoded; their status is
   * propagated and their value is null.
   *
   * <p>Supported target types and decoding semantics match
   * {@link #castVariantValue(ColumnView, DType)}.
   *
   * @param valueBytes LIST&lt;UINT8&gt; column of raw Variant-encoded values
   * @param targetType decoded output type
   * @param priorStatus UINT8 status column aligned with {@code valueBytes}, with no validity
   *                    buffer (an all-valid mask is also rejected)
   * @return owning value and final status columns
   */
  public static VariantOperationResult castVariantValueWithStatus(
      ColumnView valueBytes, DType targetType, ColumnView priorStatus) {
    Objects.requireNonNull(valueBytes, "valueBytes");
    validateTargetType(targetType);
    validatePriorStatus(valueBytes, priorStatus);
    return new VariantOperationResult(castVariantValueWithStatus(
        valueBytes.getNativeView(), targetType.getTypeId().getNativeId(),
        targetType.getScale(), priorStatus.getNativeView()));
  }

  /**
   * Extract a Variant field and decode it into {@code targetType} in one native call.
   * Supported target types are {@link DType#STRING}, {@link DType#INT8}, {@link DType#INT16},
   * {@link DType#INT32}, {@link DType#INT64}, {@link DType#FLOAT32}, {@link DType#FLOAT64}, and
   * {@link DType#BOOL8}, {@link DType#TIMESTAMP_MICROSECONDS},
   * {@link DType#TIMESTAMP_NANOSECONDS}, plus decimal types created with
   * {@link DType#create(DType.DTypeEnum, int)} using {@link DType.DTypeEnum#DECIMAL32},
   * {@link DType.DTypeEnum#DECIMAL64}, or {@link DType.DTypeEnum#DECIMAL128}.
   * Except for the timestamp encodings described below, non-decimal decoding requires the encoded
   * physical type to exactly
   * match {@code targetType}; no numeric conversions are performed. Any encoded decimal width can
   * be decoded to any supported decimal width.
   * Decimal values are rescaled to the target scale, truncating toward zero when fractional digits
   * are discarded. Missing fields, input nulls, encoded Variant nulls, physical-type mismatches,
   * malformed values, and decimal overflows produce null output rows.
   *
   * <p>The target decimal scale uses cuDF's base-10 exponent convention: scale {@code -2}
   * represents hundredths, while scale {@code 2} represents hundreds. Overflow is checked against
   * the target's integer storage width; no declared decimal precision is enforced.
   *
   * <p>Timestamp targets accept both timezone-adjusted and NTZ encodings of the same unit
   * and preserve the signed 64-bit payload unchanged. No timezone or unit conversion is
   * performed. Mismatched units and truncated timestamp payloads produce null rows.
   *
   * @param variantStruct Variant materialization: STRUCT(metadata LIST&lt;UINT8&gt;,
   *                      value LIST&lt;UINT8&gt;, optional shredded children...)
   * @param path JSONPath-like path accepted by cuDF's Variant extractor. Object-field steps use
   *             dot notation and zero-based array-index steps use bracket notation, for example
   *             {@code x}, {@code $.x.y}, {@code $[0]}, or {@code $.a[0].b}. Missing fields,
   *             out-of-bounds indices, and container mismatches produce null rows. Wildcards,
   *             negative indices, and quoted names inside brackets are not supported.
   * @param targetType decoded output type
   */
  public static ColumnVector extractVariantField(
      ColumnView variantStruct, String path, DType targetType) {
    Objects.requireNonNull(variantStruct, "variantStruct");
    Objects.requireNonNull(path, "path");
    validateTargetType(targetType);
    return new ColumnVector(extractVariantField(
        variantStruct.getNativeView(), path, targetType.getTypeId().getNativeId(),
        targetType.getScale()));
  }

  /**
   * Extract and decode a Variant field and return a per-row operation status.
   *
   * <p>The value column has the same target type and row order as
   * {@link #extractVariantField(ColumnView, String, DType)}. Status values distinguish successful
   * extraction and decoding from SQL-null input, missing paths, encoded Variant null,
   * physical-type mismatch, malformed input, and decimal overflow
   * ({@link VariantOperationStatus#OVERFLOW}).
   *
   * @param variantStruct Variant materialization
   * @param path JSONPath-like path accepted by cuDF's Variant extractor
   * @param targetType decoded output type
   * @return owning value and status columns
   */
  public static VariantOperationResult extractVariantFieldWithStatus(
      ColumnView variantStruct, String path, DType targetType) {
    Objects.requireNonNull(variantStruct, "variantStruct");
    Objects.requireNonNull(path, "path");
    validateTargetType(targetType);
    return new VariantOperationResult(extractVariantFieldWithStatus(
        variantStruct.getNativeView(), path, targetType.getTypeId().getNativeId(),
        targetType.getScale()));
  }

  /**
   * Extract raw Variant-encoded value bytes at each of {@code paths} in one pass.
   *
   * <p>Equivalent to calling {@link #getVariantFieldValue(ColumnView, String)} once per path, but
   * a prefix shared by several paths is resolved once per row. Element {@code i} of the result
   * corresponds to {@code paths[i]}. Duplicate and overlapping paths are allowed; each duplicate is
   * a separate, fully materialized column, so deduplicate paths when possible.
   *
   * <p>Temporary device memory grows as 8 bytes per (path, row) pair while the paths are located,
   * and as 4 bytes per pair, alongside the outputs, while they are copied. Extracting many paths
   * from a large column can be split into several calls over subsets of the paths to bound peak
   * memory.
   *
   * <p>This API mirrors an experimental libcudf API and is subject to change.
   *
   * @param variantStruct Variant materialization: STRUCT(metadata LIST&lt;UINT8&gt;,
   *                      value LIST&lt;UINT8&gt;, optional shredded children...)
   * @param paths non-null array of non-null paths, each with the syntax accepted by
   *              {@link #getVariantFieldValue(ColumnView, String)}; may be empty
   * @return one owning LIST&lt;UINT8&gt; column per path, in path order; the caller must close
   *         each element
   * @throws NullPointerException if {@code variantStruct}, {@code paths}, or any path is null
   * @throws CudfException if any path is empty or malformed, or the input is not a Variant struct
   */
  public static ColumnVector[] getVariantFieldValues(ColumnView variantStruct, String[] paths) {
    Objects.requireNonNull(variantStruct, "variantStruct");
    validatePaths(paths);
    return toColumns(getVariantFieldValues(variantStruct.getNativeView(), paths, false),
        paths.length);
  }

  /**
   * Extract raw Variant-encoded value bytes at each of {@code paths} in one pass and return a
   * per-row operation status for each path.
   *
   * <p>Values match {@link #getVariantFieldValues(ColumnView, String[])}, and each status has the
   * same meaning as in {@link #getVariantFieldValueWithStatus(ColumnView, String)}. Each status
   * column is a non-nullable UINT8 column with no validity buffer, so it can be passed as the
   * prior status to {@link #castVariantValueWithStatus(ColumnView, DType, ColumnView)}.
   *
   * <p>This API mirrors an experimental libcudf API and is subject to change.
   *
   * @param variantStruct Variant materialization
   * @param paths non-null array of non-null paths; may be empty
   * @return one owning value and status result per path, in path order; the caller must close
   *         each element
   * @throws NullPointerException if {@code variantStruct}, {@code paths}, or any path is null
   * @throws CudfException if any path is empty or malformed, or the input is not a Variant struct
   */
  public static VariantOperationResult[] getVariantFieldValuesWithStatus(
      ColumnView variantStruct, String[] paths) {
    Objects.requireNonNull(variantStruct, "variantStruct");
    validatePaths(paths);
    VariantOperationResult[] results = new VariantOperationResult[paths.length];
    return toResults(getVariantFieldValues(variantStruct.getNativeView(), paths, true), results);
  }

  /**
   * Extract each of {@code paths} and decode it into the matching {@code targetTypes} element.
   *
   * <p>Equivalent to calling {@link #extractVariantField(ColumnView, String, DType)} once per
   * path, but a prefix shared by several paths is resolved once per row. Element {@code i} of the
   * result corresponds to {@code paths[i]} and has type {@code targetTypes[i]}. Every target type
   * is validated before any GPU work. Peak device memory includes the raw bytes of every path
   * until all paths are decoded.
   *
   * <p>This API mirrors an experimental libcudf API and is subject to change.
   *
   * @param variantStruct Variant materialization
   * @param paths non-null array of non-null paths; may be empty
   * @param targetTypes non-null array with the same length as {@code paths}; each element is a
   *                    target type supported by {@link #castVariantValue(ColumnView, DType)}
   * @return one owning typed column per path, in path order; the caller must close each element
   * @throws NullPointerException if any argument or array element is null
   * @throws IllegalArgumentException if the array lengths differ or a target type is unsupported
   * @throws CudfException if any path is empty or malformed, or the input is not a Variant struct
   */
  public static ColumnVector[] extractVariantFields(
      ColumnView variantStruct, String[] paths, DType[] targetTypes) {
    Objects.requireNonNull(variantStruct, "variantStruct");
    validatePaths(paths);
    int[] typeIds = new int[paths.length];
    int[] scales = new int[paths.length];
    validateTargetTypes(paths, targetTypes, typeIds, scales);
    return toColumns(extractVariantFields(
        variantStruct.getNativeView(), paths, typeIds, scales, false), paths.length);
  }

  /**
   * Extract and decode each of {@code paths} and return the final per-row operation status for
   * each path.
   *
   * <p>Values match {@link #extractVariantFields(ColumnView, String[], DType[])}, and each status
   * has the same meaning as in {@link #extractVariantFieldWithStatus(ColumnView, String, DType)}.
   *
   * <p>This API mirrors an experimental libcudf API and is subject to change.
   *
   * @param variantStruct Variant materialization
   * @param paths non-null array of non-null paths; may be empty
   * @param targetTypes non-null array of supported target types, parallel to {@code paths}
   * @return one owning value and status result per path, in path order; the caller must close
   *         each element
   * @throws NullPointerException if any argument or array element is null
   * @throws IllegalArgumentException if the array lengths differ or a target type is unsupported
   * @throws CudfException if any path is empty or malformed, or the input is not a Variant struct
   */
  public static VariantOperationResult[] extractVariantFieldsWithStatus(
      ColumnView variantStruct, String[] paths, DType[] targetTypes) {
    Objects.requireNonNull(variantStruct, "variantStruct");
    validatePaths(paths);
    int[] typeIds = new int[paths.length];
    int[] scales = new int[paths.length];
    validateTargetTypes(paths, targetTypes, typeIds, scales);
    VariantOperationResult[] results = new VariantOperationResult[paths.length];
    return toResults(extractVariantFields(
        variantStruct.getNativeView(), paths, typeIds, scales, true), results);
  }

  /**
   * Decode raw Variant values into a signed integer column, accepting every Variant integer
   * encoding.
   *
   * <p>Unlike {@link #castVariantValue(ColumnView, DType)}, which decodes a row only when its
   * encoded width matches {@code targetType}, this decodes a row encoded as any of INT8, INT16,
   * INT32 or INT64. The value is sign-extended and, when it does not fit {@code targetType}, the
   * row is null. Every other row is decoded as by {@link #castVariantValue(ColumnView, DType)}:
   * input nulls, encoded Variant nulls, other types and malformed values produce null rows.
   *
   * @param valueBytes LIST&lt;UINT8&gt; column of raw Variant-encoded values
   * @param targetType {@link DType#INT8}, {@link DType#INT16}, {@link DType#INT32} or
   *                   {@link DType#INT64}
   * @return the decoded integer column
   */
  public static ColumnVector castVariantInteger(ColumnView valueBytes, DType targetType) {
    Objects.requireNonNull(valueBytes, "valueBytes");
    validateIntegerTargetType(targetType);
    return new ColumnVector(castVariantInteger(
        valueBytes.getNativeView(), targetType.getTypeId().getNativeId()));
  }

  /**
   * Decode raw Variant values as {@link #castVariantInteger(ColumnView, DType)} does and return a
   * per-row operation status. A value that does not fit {@code targetType} reports
   * {@link VariantOperationStatus#OVERFLOW}; every other row reports the status that
   * {@link #castVariantValueWithStatus(ColumnView, DType)} gives it.
   *
   * @param valueBytes LIST&lt;UINT8&gt; column of raw Variant-encoded values
   * @param targetType {@link DType#INT8}, {@link DType#INT16}, {@link DType#INT32} or
   *                   {@link DType#INT64}
   * @return owning value and status columns
   */
  public static VariantOperationResult castVariantIntegerWithStatus(
      ColumnView valueBytes, DType targetType) {
    Objects.requireNonNull(valueBytes, "valueBytes");
    validateIntegerTargetType(targetType);
    return new VariantOperationResult(castVariantIntegerWithStatus(
        valueBytes.getNativeView(), targetType.getTypeId().getNativeId(), 0));
  }

  /**
   * Decode raw Variant values as {@link #castVariantInteger(ColumnView, DType)} does while
   * propagating status from an earlier raw extraction, the same way
   * {@link #castVariantValueWithStatus(ColumnView, DType, ColumnView)} does. The incoming status
   * is copied and never modified.
   *
   * @param valueBytes LIST&lt;UINT8&gt; column of raw Variant-encoded values
   * @param targetType {@link DType#INT8}, {@link DType#INT16}, {@link DType#INT32} or
   *                   {@link DType#INT64}
   * @param priorStatus UINT8 status column aligned with {@code valueBytes}, with no validity
   *                    buffer (an all-valid mask is also rejected)
   * @return owning value and final status columns
   */
  public static VariantOperationResult castVariantIntegerWithStatus(
      ColumnView valueBytes, DType targetType, ColumnView priorStatus) {
    Objects.requireNonNull(valueBytes, "valueBytes");
    validateIntegerTargetType(targetType);
    validatePriorStatus(valueBytes, priorStatus);
    return new VariantOperationResult(castVariantIntegerWithStatus(
        valueBytes.getNativeView(), targetType.getTypeId().getNativeId(),
        priorStatus.getNativeView()));
  }

  /**
   * Count the rows holding each {@link VariantOperationStatus} in a status column, reading the
   * column once and copying the counts to the host with one synchronization.
   *
   * @param status UINT8 status column with no validity buffer, such as the status of a
   *               {@link VariantOperationResult}
   * @return the counts, indexed by {@link VariantOperationStatus#getNativeId()}, with one entry
   *         per status
   * @throws IllegalArgumentException if {@code status} is not UINT8 or has a validity buffer
   * @throws CudfException if {@code status} holds a value that is not a status
   */
  public static long[] countVariantStatuses(ColumnView status) {
    validateStatus(status, "status");
    return countVariantStatuses(status.getNativeView());
  }

  /**
   * Extract each of {@code paths}, decode it into the matching {@code targetTypes} element and
   * count each path's statuses, in one native call with one device synchronization.
   *
   * <p>Each value and status equals what {@link #extractVariantFieldsWithStatus} gives, except
   * that a path whose {@code anyWidthInteger} flag is set is decoded as
   * {@link #castVariantIntegerWithStatus(ColumnView, DType, ColumnView)} does, and that a path
   * step through a primitive whose type ID is in {@code unknownTypeMask} reports
   * {@link VariantOperationStatus#UNKNOWN_TYPE} instead of
   * {@link VariantOperationStatus#MISSING_PATH}. The raw Variant bytes are never materialized.
   *
   * <p>Every result carries the number of rows with each status
   * ({@link VariantOperationResult#getStatusCounts()}); a row is valid exactly when its status
   * is {@link VariantOperationStatus#SUCCESS}, so the value's null count is the row count minus
   * that count. Neither needs a device read.
   *
   * <p>This API mirrors an experimental libcudf API and is subject to change.
   *
   * @param variantStruct Variant materialization
   * @param paths non-null array of non-null paths; may be empty
   * @param targetTypes non-null array of supported target types, parallel to {@code paths}
   * @param anyWidthInteger null, or one flag per path; a set flag needs an INT8, INT16, INT32 or
   *                        INT64 target type
   * @param unknownTypeMask bit {@code i} set marks Variant primitive type ID {@code i} as unknown
   *                        to the caller; 0 marks none. Only steps before a path's last are
   *                        checked
   * @param withStatus whether each result also holds its per-row status column; when false,
   *                   {@link VariantOperationResult#getStatus()} returns null
   * @return one owning result per path, in path order; the caller must close each element
   * @throws NullPointerException if a required argument or array element is null
   * @throws IllegalArgumentException if the array lengths differ, a target type is unsupported or
   *                                  a flagged target type is not a signed integer
   * @throws CudfException if any path is empty or malformed, or the input is not a Variant struct
   */
  public static VariantOperationResult[] extractTypedVariantFields(
      ColumnView variantStruct, String[] paths, DType[] targetTypes, boolean[] anyWidthInteger,
      long unknownTypeMask, boolean withStatus) {
    return extractTypedVariantFields(variantStruct, paths, targetTypes, anyWidthInteger,
        unknownTypeMask, withStatus, false);
  }

  /**
   * Like {@link #extractTypedVariantFields(ColumnView, String[], DType[], boolean[], long,
   * boolean)}, and when {@code withSourceTypes} is set each result also holds the stored type of
   * its {@link VariantOperationStatus#TYPE_MISMATCH} rows: a source type column
   * ({@link VariantOperationResult#getSourceTypes()}) and the number of those rows of each stored
   * type ({@link VariantOperationResult#getSourceTypeCounts()}). Both come from the same native
   * pass, and the counts with the status counts, with no further device synchronization.
   *
   * <p>This API mirrors an experimental libcudf API and is subject to change.
   *
   * @param variantStruct Variant materialization
   * @param paths non-null array of non-null paths; may be empty
   * @param targetTypes non-null array of supported target types, parallel to {@code paths}
   * @param anyWidthInteger null, or one flag per path; a set flag needs an INT8, INT16, INT32 or
   *                        INT64 target type
   * @param unknownTypeMask bit {@code i} set marks Variant primitive type ID {@code i} as unknown
   *                        to the caller; 0 marks none. Only steps before a path's last are
   *                        checked
   * @param withStatus whether each result also holds its per-row status column
   * @param withSourceTypes whether each result also holds its source type column and counts; when
   *                        false, {@link VariantOperationResult#getSourceTypes()} and
   *                        {@link VariantOperationResult#getSourceTypeCounts()} return null
   * @return one owning result per path, in path order; the caller must close each element
   * @throws NullPointerException if a required argument or array element is null
   * @throws IllegalArgumentException if the array lengths differ, a target type is unsupported or
   *                                  a flagged target type is not a signed integer
   * @throws CudfException if any path is empty or malformed, or the input is not a Variant struct
   */
  public static VariantOperationResult[] extractTypedVariantFields(
      ColumnView variantStruct, String[] paths, DType[] targetTypes, boolean[] anyWidthInteger,
      long unknownTypeMask, boolean withStatus, boolean withSourceTypes) {
    return extractTypedVariantFields(variantStruct, paths, targetTypes, anyWidthInteger, null,
        unknownTypeMask, withStatus, withSourceTypes);
  }

  /**
   * Like {@link #extractTypedVariantFields(ColumnView, String[], DType[], boolean[], long,
   * boolean, boolean)}, and a path whose {@code sparkTryCast} flag is set converts a value stored
   * as another type in the same native pass, as Spark's {@code try_variant_get} does: Spark casts
   * the stored value, typed as BIGINT (every integer width), DOUBLE, FLOAT, DECIMAL(p, s) of the
   * value or BOOLEAN, to the target with a TRY cast.
   *
   * <p>Converted natively:
   * <ul>
   *   <li>to BOOL8: integers, DOUBLE, FLOAT and decimals (true when not zero; NaN is true);</li>
   *   <li>to INT8, INT16, INT32, INT64: integers (range checked); DOUBLE and FLOAT (truncated
   *       once Spark's range check passes; NaN and infinities fail); decimals (to INT64
   *       truncated; to the narrower types through the decimal's correctly rounded DOUBLE, as
   *       Spark does); booleans (1 or 0);</li>
   *   <li>to FLOAT64 and FLOAT32: integers, DOUBLE (to FLOAT32), FLOAT (to FLOAT64) and booleans;
   *       decimals when the correctly rounded result is computed exactly (after dropping the
   *       trailing fractional zeros: an integer in the long range, or an unscaled value below
   *       2^53 with a scale of at most 22);</li>
   *   <li>to STRING: booleans ({@code true}, {@code false}), integers ({@code Long.toString}),
   *       decimals (plain digits with the trailing fractional zeros dropped, as Spark prints a
   *       Variant decimal: {@code 0.0000001}, {@code 100}) and UUIDs (canonical lowercase
   *       text); DOUBLE and FLOAT only through the options overload, with
   *       {@link SparkFloatToString#JAVA17}.</li>
   * </ul>
   *
   * <p>The status of a row stored as another type is then {@link VariantOperationStatus#SUCCESS}
   * when it was converted; {@link VariantOperationStatus#OVERFLOW} when Spark's TRY cast gives
   * null (out of range, NaN or infinity to an integer); {@link
   * VariantOperationStatus#MALFORMED_VARIANT} when a value of a converted type cannot be read
   * (a truncated payload, or a decimal with more digits than its width holds or a scale above
   * that, which Spark rejects); and {@link VariantOperationStatus#TYPE_MISMATCH} when the pair is
   * not converted natively (DOUBLE or FLOAT to STRING, other decimals to DOUBLE or FLOAT, dates,
   * timestamps, binary, objects, arrays, and UUIDs to anything but STRING); with
   * {@code withSourceTypes}, such a row carries its stored type. Every other row has the status
   * it has without the flag.
   *
   * <p>This API mirrors an experimental libcudf API and is subject to change.
   *
   * @param variantStruct Variant materialization
   * @param paths non-null array of non-null paths; may be empty
   * @param targetTypes non-null array of supported target types, parallel to {@code paths}
   * @param anyWidthInteger null, or one flag per path; a set flag needs an INT8, INT16, INT32 or
   *                        INT64 target type
   * @param sparkTryCast null, or one flag per path; a set flag needs a BOOL8, INT8, INT16,
   *                     INT32, INT64, FLOAT32, FLOAT64 or STRING target type
   * @param unknownTypeMask bit {@code i} set marks Variant primitive type ID {@code i} as unknown
   *                        to the caller; 0 marks none. Only steps before a path's last are
   *                        checked
   * @param withStatus whether each result also holds its per-row status column
   * @param withSourceTypes whether each result also holds its source type column and counts
   * @return one owning result per path, in path order; the caller must close each element
   * @throws NullPointerException if a required argument or array element is null
   * @throws IllegalArgumentException if the array lengths differ, a target type is unsupported, a
   *                                  flagged any-width target type is not a signed integer, or a
   *                                  flagged TRY cast target type is not one listed above
   * @throws CudfException if any path is empty or malformed, or the input is not a Variant struct
   */
  public static VariantOperationResult[] extractTypedVariantFields(
      ColumnView variantStruct, String[] paths, DType[] targetTypes, boolean[] anyWidthInteger,
      boolean[] sparkTryCast, long unknownTypeMask, boolean withStatus, boolean withSourceTypes) {
    return extractTypedVariantFields(variantStruct, paths, targetTypes, anyWidthInteger,
        sparkTryCast, null, unknownTypeMask, withStatus, withSourceTypes);
  }

  /**
   * Like {@link #extractTypedVariantFields(ColumnView, String[], DType[], boolean[], boolean[],
   * long, boolean, boolean)}, and a DECIMAL32, DECIMAL64 or DECIMAL128 path with a nonzero
   * {@code sparkDecimalPrecisions} entry {@code p} is decoded as Spark's
   * {@code try_variant_get(v, path, 'decimal(p, s)')} does, {@code s} being the negated scale of
   * its target type ({@code DType.create(DECIMAL64, -2)} is {@code decimal(p, 2)}). A path whose
   * entry is 0 keeps the decoding of the other overloads, which truncates.
   *
   * <p>The status of a row of such a path, whose value is null unless the status is
   * {@link VariantOperationStatus#SUCCESS}:
   * <ul>
   *   <li>a stored decimal of any width: {@link VariantOperationStatus#SUCCESS} with the value
   *       rescaled to {@code s} rounding half away from zero ({@code ROUND_HALF_UP});
   *       {@link VariantOperationStatus#OVERFLOW} when that needs more than {@code p} digits
   *       (Spark's TRY cast gives null, so the row is final);
   *       {@link VariantOperationStatus#MALFORMED_VARIANT} when Spark cannot read the decimal
   *       (a truncated payload, or more than 9, 18 or 38 digits or a scale above that for the
   *       4, 8 and 16 byte widths, which fails Spark's query);</li>
   *   <li>an integer of any width (as BIGINT) or a boolean (as 1 or 0), when the path's
   *       {@code sparkTryCast} flag is set: {@link VariantOperationStatus#SUCCESS} with the exact
   *       value, or {@link VariantOperationStatus#OVERFLOW} when it needs more than {@code p}
   *       digits at scale {@code s}; without the flag,
   *       {@link VariantOperationStatus#TYPE_MISMATCH};</li>
   *   <li>any other stored type (DOUBLE, FLOAT, STRING, dates, timestamps, binary, UUID, objects,
   *       arrays): {@link VariantOperationStatus#TYPE_MISMATCH}, with its stored type when
   *       {@code withSourceTypes} is set;</li>
   *   <li>a missing path, a Variant null, a null row, a malformed Variant or an unknown type: the
   *       status every other target gets.</li>
   * </ul>
   *
   * <p>This API mirrors an experimental libcudf API and is subject to change.
   *
   * @param variantStruct Variant materialization
   * @param paths non-null array of non-null paths; may be empty
   * @param targetTypes non-null array of supported target types, parallel to {@code paths}
   * @param anyWidthInteger null, or one flag per path; a set flag needs an INT8, INT16, INT32 or
   *                        INT64 target type
   * @param sparkTryCast null, or one flag per path; a set flag needs a BOOL8, INT8, INT16,
   *                     INT32, INT64, FLOAT32, FLOAT64 or STRING target type, or a decimal
   *                     target type with a nonzero {@code sparkDecimalPrecisions} entry
   * @param sparkDecimalPrecisions null, or one entry per path: 0, or for a decimal target type of
   *                               scale {@code -s} a precision {@code p} with
   *                               {@code 0 <= s <= p <= } the type's maximum precision (9, 18
   *                               or 38)
   * @param unknownTypeMask bit {@code i} set marks Variant primitive type ID {@code i} as unknown
   *                        to the caller; 0 marks none. Only steps before a path's last are
   *                        checked
   * @param withStatus whether each result also holds its per-row status column
   * @param withSourceTypes whether each result also holds its source type column and counts
   * @return one owning result per path, in path order; the caller must close each element
   * @throws NullPointerException if a required argument or array element is null
   * @throws IllegalArgumentException if the array lengths differ, a target type is unsupported, a
   *                                  flagged any-width target type is not a signed integer, a
   *                                  flagged TRY cast target type is not one listed above, or a
   *                                  precision is invalid for its target type
   * @throws CudfException if any path is empty or malformed, or the input is not a Variant struct
   */
  public static VariantOperationResult[] extractTypedVariantFields(
      ColumnView variantStruct, String[] paths, DType[] targetTypes, boolean[] anyWidthInteger,
      boolean[] sparkTryCast, int[] sparkDecimalPrecisions, long unknownTypeMask,
      boolean withStatus, boolean withSourceTypes) {
    return extractTypedVariantFields(variantStruct, paths, targetTypes,
        TypedExtractOptions.builder()
            .withAnyWidthInteger(anyWidthInteger)
            .withSparkTryCast(sparkTryCast)
            .withSparkDecimalPrecisions(sparkDecimalPrecisions)
            .withUnknownTypeMask(unknownTypeMask)
            .withStatus(withStatus)
            .withSourceTypes(withSourceTypes)
            .build());
  }

  /**
   * How Spark's TRY cast to STRING prints a Variant value stored as DOUBLE or FLOAT, for
   * {@link TypedExtractOptions.Builder#withSparkFloatToString(SparkFloatToString)}.
   */
  public enum SparkFloatToString {
    /** Not converted natively: such a row stays {@link VariantOperationStatus#TYPE_MISMATCH}. */
    NONE(0),
    /**
     * Java 17's {@code Double.toString} of a DOUBLE and {@code Float.toString} of a FLOAT, which
     * is what Spark prints when it runs on Java 17 or 18. Java 19 and later print other digits
     * for some values (JDK-4511638), so this must not be used for Spark on them.
     */
    JAVA17(1);

    private final int nativeId;

    SparkFloatToString(int nativeId) {
      this.nativeId = nativeId;
    }

    /** The value of the libcudf {@code spark_float_to_string_format} enumerator. */
    public int getNativeId() {
      return nativeId;
    }
  }

  /**
   * The options of
   * {@link #extractTypedVariantFields(ColumnView, String[], DType[], TypedExtractOptions)}.
   * Every option is off by default; the arrays are copied when the options are built.
   */
  public static final class TypedExtractOptions {
    /** Every option off: no statuses, no source types, no conversions. */
    public static final TypedExtractOptions DEFAULT = builder().build();

    private final boolean[] anyWidthInteger;
    private final boolean[] sparkTryCast;
    private final int[] sparkDecimalPrecisions;
    private final long unknownTypeMask;
    private final boolean withStatus;
    private final boolean withSourceTypes;
    private final SparkFloatToString sparkFloatToString;

    private TypedExtractOptions(Builder b) {
      anyWidthInteger = b.anyWidthInteger == null ? null : b.anyWidthInteger.clone();
      sparkTryCast = b.sparkTryCast == null ? null : b.sparkTryCast.clone();
      sparkDecimalPrecisions =
          b.sparkDecimalPrecisions == null ? null : b.sparkDecimalPrecisions.clone();
      unknownTypeMask = b.unknownTypeMask;
      withStatus = b.withStatus;
      withSourceTypes = b.withSourceTypes;
      sparkFloatToString = b.sparkFloatToString;
    }

    public static Builder builder() {
      return new Builder();
    }

    /** A copy of the any-width integer flags, or null. */
    public boolean[] getAnyWidthInteger() {
      return anyWidthInteger == null ? null : anyWidthInteger.clone();
    }

    /** A copy of the Spark TRY cast flags, or null. */
    public boolean[] getSparkTryCast() {
      return sparkTryCast == null ? null : sparkTryCast.clone();
    }

    /** A copy of the Spark decimal precisions, or null. */
    public int[] getSparkDecimalPrecisions() {
      return sparkDecimalPrecisions == null ? null : sparkDecimalPrecisions.clone();
    }

    public long getUnknownTypeMask() {
      return unknownTypeMask;
    }

    public boolean withStatus() {
      return withStatus;
    }

    public boolean withSourceTypes() {
      return withSourceTypes;
    }

    public SparkFloatToString getSparkFloatToString() {
      return sparkFloatToString;
    }

    /** Builds {@link TypedExtractOptions}; every option starts off. */
    public static final class Builder {
      private boolean[] anyWidthInteger;
      private boolean[] sparkTryCast;
      private int[] sparkDecimalPrecisions;
      private long unknownTypeMask;
      private boolean withStatus;
      private boolean withSourceTypes;
      private SparkFloatToString sparkFloatToString = SparkFloatToString.NONE;

      private Builder() {}

      /**
       * Null, or one flag per path; a set flag decodes the path as
       * {@link #castVariantIntegerWithStatus(ColumnView, DType, ColumnView)} does and needs an
       * INT8, INT16, INT32 or INT64 target type.
       */
      public Builder withAnyWidthInteger(boolean[] flags) {
        anyWidthInteger = flags;
        return this;
      }

      /**
       * Null, or one flag per path; a set flag converts a value stored as another type as
       * Spark's {@code try_variant_get} does (see
       * {@link #extractTypedVariantFields(ColumnView, String[], DType[], boolean[], boolean[],
       * long, boolean, boolean)}) and needs a BOOL8, INT8, INT16, INT32, INT64, FLOAT32, FLOAT64
       * or STRING target type, or a decimal target type with a Spark decimal precision.
       */
      public Builder withSparkTryCast(boolean[] flags) {
        sparkTryCast = flags;
        return this;
      }

      /**
       * Null, or one entry per path: 0, or the precision of a Spark decimal target (see
       * {@link #extractTypedVariantFields(ColumnView, String[], DType[], boolean[], boolean[],
       * int[], long, boolean, boolean)}).
       */
      public Builder withSparkDecimalPrecisions(int[] precisions) {
        sparkDecimalPrecisions = precisions;
        return this;
      }

      /**
       * Bit {@code i} set marks Variant primitive type ID {@code i} as unknown to the caller; 0
       * marks none. Only steps before a path's last are checked.
       */
      public Builder withUnknownTypeMask(long mask) {
        unknownTypeMask = mask;
        return this;
      }

      /** Whether each result also holds its per-row status column. */
      public Builder withStatus(boolean value) {
        withStatus = value;
        return this;
      }

      /** Whether each result also holds its source type column and counts. */
      public Builder withSourceTypes(boolean value) {
        withSourceTypes = value;
        return this;
      }

      /**
       * How a path whose {@code sparkTryCast} flag is set and whose target type is STRING
       * converts a value stored as DOUBLE or FLOAT: {@link SparkFloatToString#NONE} (the
       * default) leaves it {@link VariantOperationStatus#TYPE_MISMATCH};
       * {@link SparkFloatToString#JAVA17} gives {@link VariantOperationStatus#SUCCESS} with the
       * text Spark prints on Java 17 or 18 ({@code Double.toString} or {@code Float.toString}),
       * or {@link VariantOperationStatus#MALFORMED_VARIANT} for a truncated payload.
       */
      public Builder withSparkFloatToString(SparkFloatToString format) {
        sparkFloatToString = Objects.requireNonNull(format, "format");
        return this;
      }

      public TypedExtractOptions build() {
        return new TypedExtractOptions(this);
      }
    }
  }

  /**
   * Extract each of {@code paths} and decode it into the matching {@code targetTypes} element in
   * one native call, with the given options: every option of the other
   * {@code extractTypedVariantFields} overloads (which call this one), and how Spark's TRY cast
   * to STRING prints values stored as DOUBLE or FLOAT
   * ({@link TypedExtractOptions.Builder#withSparkFloatToString(SparkFloatToString)}).
   *
   * <p>With {@link SparkFloatToString#JAVA17}, a row of a path whose {@code sparkTryCast} flag is
   * set and whose target type is STRING, holding a DOUBLE or a FLOAT, is
   * {@link VariantOperationStatus#SUCCESS} with the text of Java 17's {@code Double.toString} or
   * {@code Float.toString} (for example {@code 1.23456789012345664E17}, {@code 1.23456792E8},
   * {@code 4.9E-324}, {@code 1.0E7}, {@code 0.001}, {@code -0.0}, {@code NaN},
   * {@code -Infinity}), exactly as Spark's cast prints it on Java 17 or 18; such a row is
   * {@link VariantOperationStatus#TYPE_MISMATCH} otherwise. Every other row is unaffected.
   *
   * <p>This API mirrors an experimental libcudf API and is subject to change.
   *
   * @param variantStruct Variant materialization
   * @param paths non-null array of non-null paths; may be empty
   * @param targetTypes non-null array of supported target types, parallel to {@code paths}
   * @param options the options; {@link TypedExtractOptions#DEFAULT} for none
   * @return one owning result per path, in path order; the caller must close each element
   * @throws NullPointerException if a required argument or array element is null
   * @throws IllegalArgumentException if the array lengths differ, a target type is unsupported, a
   *                                  flagged any-width target type is not a signed integer, a
   *                                  flagged TRY cast target type is not supported, or a
   *                                  precision is invalid for its target type
   * @throws CudfException if any path is empty or malformed, or the input is not a Variant struct
   */
  public static VariantOperationResult[] extractTypedVariantFields(
      ColumnView variantStruct, String[] paths, DType[] targetTypes,
      TypedExtractOptions options) {
    Objects.requireNonNull(variantStruct, "variantStruct");
    Objects.requireNonNull(options, "options");
    boolean[] anyWidthInteger = options.anyWidthInteger;
    boolean[] sparkTryCast = options.sparkTryCast;
    int[] sparkDecimalPrecisions = options.sparkDecimalPrecisions;
    validatePaths(paths);
    int[] typeIds = new int[paths.length];
    int[] scales = new int[paths.length];
    validateTargetTypes(paths, targetTypes, typeIds, scales);
    if (anyWidthInteger != null) {
      if (anyWidthInteger.length != paths.length) {
        throw new IllegalArgumentException("anyWidthInteger length " + anyWidthInteger.length +
            " does not match paths length " + paths.length);
      }
      for (int i = 0; i < paths.length; i++) {
        if (anyWidthInteger[i]) {
          validateIntegerTargetType(targetTypes[i]);
        }
      }
    }
    if (sparkDecimalPrecisions != null) {
      if (sparkDecimalPrecisions.length != paths.length) {
        throw new IllegalArgumentException("sparkDecimalPrecisions length " +
            sparkDecimalPrecisions.length + " does not match paths length " + paths.length);
      }
      for (int i = 0; i < paths.length; i++) {
        int precision = sparkDecimalPrecisions[i];
        if (precision == 0) {
          continue;
        }
        DType type = targetTypes[i];
        if (!type.isDecimalType()) {
          throw new IllegalArgumentException(
              "a Spark decimal precision needs a decimal target type, found " + type);
        }
        int scale = -type.getScale();
        if (precision < 1 || precision > type.getDecimalMaxPrecision() || scale < 0 ||
            scale > precision) {
          throw new IllegalArgumentException("invalid Spark decimal precision " + precision +
              " for target type " + type);
        }
      }
    }
    if (sparkTryCast != null) {
      if (sparkTryCast.length != paths.length) {
        throw new IllegalArgumentException("sparkTryCast length " + sparkTryCast.length +
            " does not match paths length " + paths.length);
      }
      for (int i = 0; i < paths.length; i++) {
        boolean sparkDecimal = sparkDecimalPrecisions != null && sparkDecimalPrecisions[i] != 0;
        if (sparkTryCast[i] && !sparkDecimal &&
            !TRY_CAST_TYPE_IDS.contains(targetTypes[i].getTypeId())) {
          throw new IllegalArgumentException(
              "unsupported Variant TRY cast target type: " + targetTypes[i] +
              (targetTypes[i].isDecimalType() ? " without a Spark decimal precision" : ""));
        }
      }
    }
    long[] handles = extractTypedVariantFields(variantStruct.getNativeView(), paths, typeIds,
        scales, anyWidthInteger, sparkTryCast, sparkDecimalPrecisions,
        options.sparkFloatToString.getNativeId(), options.unknownTypeMask, options.withStatus,
        options.withSourceTypes);
    return toTypedResults(handles, paths.length, options.withStatus, options.withSourceTypes);
  }

  /**
   * Wrap the value handles, the optional status and source type handles, the status counts and
   * the optional source type counts that {@code extractTypedVariantFields} returns. On failure
   * every column is closed exactly once before the exception propagates.
   */
  private static VariantOperationResult[] toTypedResults(
      long[] handles, int numPaths, boolean withStatus, boolean withSourceTypes) {
    int numStatuses = VariantOperationStatus.values().length;
    int numTypes = VariantLogicalType.values().length;
    int numHandles = numPaths * (1 + (withStatus ? 1 : 0) + (withSourceTypes ? 1 : 0));
    int countsStart = numHandles;
    int typeCountsStart = countsStart + numPaths * numStatuses;
    int expected = typeCountsStart + (withSourceTypes ? numPaths * numTypes : 0);
    if (handles.length != expected) {
      // The handles cannot be told apart from the counts, so nothing can be closed safely
      throw new IllegalStateException("unexpected Variant result length " + handles.length);
    }
    long[] columnHandles = Arrays.copyOf(handles, numHandles);
    ColumnVector[] columns = toColumns(columnHandles, numHandles);
    int sourceTypesStart = withStatus ? 2 * numPaths : numPaths;
    VariantOperationResult[] results = new VariantOperationResult[numPaths];
    try {
      for (int i = 0; i < numPaths; i++) {
        int start = countsStart + i * numStatuses;
        long[] counts = Arrays.copyOfRange(handles, start, start + numStatuses);
        long[] typeCounts = null;
        if (withSourceTypes) {
          int typeStart = typeCountsStart + i * numTypes;
          typeCounts = Arrays.copyOfRange(handles, typeStart, typeStart + numTypes);
        }
        results[i] = new VariantOperationResult(
            columns[i], withStatus ? columns[numPaths + i] : null, counts,
            withSourceTypes ? columns[sourceTypesStart + i] : null, typeCounts);
      }
      return results;
    } catch (Throwable t) {
      // The results share these columns, so close the columns rather than the results.
      closeAll(columns, t);
      throw t;
    }
  }

  private static native long getVariantFieldValue(long variantStructHandle, String path);

  private static native long[] getVariantFieldValueWithStatus(
      long variantStructHandle, String path);

  private static native long getVariantTypeId(long valueBytesHandle);

  private static native long castVariantValue(
      long valueBytesHandle, int cudfTypeId, int scale);

  private static native long[] castVariantValueWithStatus(
      long valueBytesHandle, int cudfTypeId, int scale, long priorStatusHandle);

  private static native long extractVariantField(
      long variantStructHandle, String path, int cudfTypeId, int scale);

  private static native long[] extractVariantFieldWithStatus(
      long variantStructHandle, String path, int cudfTypeId, int scale);

  private static native long castVariantInteger(long valueBytesHandle, int cudfTypeId);

  private static native long[] castVariantIntegerWithStatus(
      long valueBytesHandle, int cudfTypeId, long priorStatusHandle);

  private static native long[] countVariantStatuses(long statusHandle);

  // Returns paths.length value handles, followed by paths.length status handles when withStatus.
  private static native long[] getVariantFieldValues(
      long variantStructHandle, String[] paths, boolean withStatus);

  // Returns paths.length value handles, followed by paths.length status handles when withStatus.
  private static native long[] extractVariantFields(
      long variantStructHandle, String[] paths, int[] cudfTypeIds, int[] scales,
      boolean withStatus);

  // Returns paths.length value handles, then paths.length status handles when withStatus, then
  // paths.length source type handles when withSourceTypes, then paths.length * (number of
  // statuses) status counts, then paths.length * (number of logical types) source type counts
  // when withSourceTypes.
  private static native long[] extractTypedVariantFields(
      long variantStructHandle, String[] paths, int[] cudfTypeIds, int[] scales,
      boolean[] anyWidthInteger, boolean[] sparkTryCast, int[] sparkDecimalPrecisions,
      int sparkFloatToString, long unknownTypeMask, boolean withStatus, boolean withSourceTypes);
}
