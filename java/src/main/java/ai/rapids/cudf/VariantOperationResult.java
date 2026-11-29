/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package ai.rapids.cudf;

/**
 * Owning result of a status-aware Variant extraction or cast.
 *
 * <p>The value and status columns have the same row count. The status column is a non-nullable
 * {@link DType#UINT8} column containing IDs defined by {@link VariantOperationStatus}. Both columns
 * are owned by this result and remain valid until it is closed. Callers must not close the returned
 * columns separately unless they first increment their reference counts with
 * {@link ColumnVector#incRefCount()}. A retained reference must then be closed separately.
 * Repeated or concurrent closes do not release either column more than once. A concurrent close
 * can return before another caller finishes cleanup. Reading or retaining columns must not race
 * with closing this result.
 * Both columns are closed even if a close callback throws. The first failure is rethrown and
 * subsequent distinct failures are suppressed.
 *
 * <p>A result of {@link VariantUtils#extractTypedVariantFields} also carries the number of rows
 * with each status, and has no status column when statuses were not requested. When source types
 * were requested, it also owns a source type column and carries the number of rows of each source
 * type; see {@link #getSourceTypes()}.
 */
@Experimental
public final class VariantOperationResult implements AutoCloseable {
  /**
   * The source type of a row whose status is not {@link VariantOperationStatus#TYPE_MISMATCH};
   * see {@link #getSourceTypes()}.
   */
  public static final int NO_SOURCE_TYPE = 255;

  private static final int VALUE_COLUMN_INDEX = 0;
  private static final int STATUS_COLUMN_INDEX = 1;
  private static final int SOURCE_TYPE_COLUMN_INDEX = 2;

  private ColumnVector[] columns;
  private final long[] statusCounts;
  private final long[] sourceTypeCounts;

  VariantOperationResult(long[] columnHandles) {
    if (columnHandles == null || columnHandles.length != 2) {
      throw new IllegalArgumentException("a Variant operation result must contain two columns");
    }
    columns = ColumnVector.getColumnVectorsFromPointers(columnHandles);
    statusCounts = null;
    sourceTypeCounts = null;
  }

  VariantOperationResult(ColumnVector value, ColumnVector status) {
    if (value == null || status == null) {
      throw new IllegalArgumentException("a Variant operation result must contain two columns");
    }
    columns = new ColumnVector[] {value, status};
    statusCounts = null;
    sourceTypeCounts = null;
  }

  /**
   * Wrap a value column, an optional status column and the count of rows with each status,
   * indexed by {@link VariantOperationStatus#getNativeId()}. Takes ownership of both columns.
   */
  VariantOperationResult(ColumnVector value, ColumnVector status, long[] statusCounts) {
    this(value, status, statusCounts, null, null);
  }

  /**
   * Wrap a value column, an optional status column, the count of rows with each status, and an
   * optional source type column with the count of rows of each source type, indexed by
   * {@link VariantLogicalType#getNativeId()}. Takes ownership of every column.
   */
  VariantOperationResult(ColumnVector value, ColumnVector status, long[] statusCounts,
      ColumnVector sourceTypes, long[] sourceTypeCounts) {
    if (value == null || statusCounts == null) {
      throw new IllegalArgumentException("a Variant operation result needs a value and counts");
    }
    if ((sourceTypes == null) != (sourceTypeCounts == null)) {
      throw new IllegalArgumentException(
          "a Variant operation result needs both source types and their counts, or neither");
    }
    columns = sourceTypes == null ? new ColumnVector[] {value, status}
        : new ColumnVector[] {value, status, sourceTypes};
    this.statusCounts = statusCounts;
    this.sourceTypeCounts = sourceTypeCounts;
  }

  /**
   * Return the operation value column.
   *
   * @return the value column, owned by this result
   */
  public ColumnVector getValue() {
    return columns[VALUE_COLUMN_INDEX];
  }

  /**
   * Return the non-nullable UINT8 operation status column.
   *
   * @return the status column, owned by this result, or null for a result of
   *         {@link VariantUtils#extractTypedVariantFields} made without statuses
   */
  public ColumnVector getStatus() {
    return columns[STATUS_COLUMN_INDEX];
  }

  /**
   * Return the number of rows with each final status, computed with the value on the device and
   * returned with it, so reading them costs no device access.
   *
   * @return a copy of the counts, indexed by {@link VariantOperationStatus#getNativeId()} with one
   *         entry per status, or null if this result was not made by
   *         {@link VariantUtils#extractTypedVariantFields}
   */
  public long[] getStatusCounts() {
    return statusCounts == null ? null : statusCounts.clone();
  }

  /**
   * Return the source type column of a result of {@link VariantUtils#extractTypedVariantFields}
   * made with source types: a non-nullable UINT8 column with one row per value row. A row whose
   * status is {@link VariantOperationStatus#TYPE_MISMATCH} holds the
   * {@link VariantLogicalType#getNativeId()} of the value stored at the path (every integer width
   * is {@link VariantLogicalType#LONG_VALUE}, every decimal width
   * {@link VariantLogicalType#DECIMAL}); every other row holds {@link #NO_SOURCE_TYPE}.
   *
   * @return the source type column, owned by this result, or null when source types were not
   *         requested
   */
  public ColumnVector getSourceTypes() {
    return columns.length > SOURCE_TYPE_COLUMN_INDEX ? columns[SOURCE_TYPE_COLUMN_INDEX] : null;
  }

  /**
   * Return the number of {@link VariantOperationStatus#TYPE_MISMATCH} rows of each source type,
   * returned with the value, so reading them costs no device access. They sum to the
   * {@code TYPE_MISMATCH} count.
   *
   * @return a copy of the counts, indexed by {@link VariantLogicalType#getNativeId()} with one
   *         entry per logical type, or null when source types were not requested
   */
  public long[] getSourceTypeCounts() {
    return sourceTypeCounts == null ? null : sourceTypeCounts.clone();
  }

  /**
   * Return the number of {@link VariantOperationStatus#TYPE_MISMATCH} rows whose stored value has
   * type {@code type}.
   *
   * @param type the stored type to count
   * @return the count
   * @throws IllegalStateException if this result has no source type counts
   */
  public long getSourceTypeCount(VariantLogicalType type) {
    if (sourceTypeCounts == null) {
      throw new IllegalStateException("this Variant operation result has no source type counts");
    }
    return sourceTypeCounts[type.getNativeId()];
  }

  /**
   * Return the number of rows with {@code status}.
   *
   * @param status the status to count
   * @return the count
   * @throws IllegalStateException if this result has no status counts
   */
  public long getStatusCount(VariantOperationStatus status) {
    if (statusCounts == null) {
      throw new IllegalStateException("this Variant operation result has no status counts");
    }
    return statusCounts[status.getNativeId()];
  }

  @Override
  public void close() {
    // Detach atomically, but never hold the result monitor while invoking column callbacks.
    ColumnVector[] toClose;
    synchronized (this) {
      toClose = columns;
      columns = null;
    }
    if (toClose == null) {
      return;
    }
    Throwable error = null;
    for (ColumnVector column : toClose) {
      if (column == null) {
        continue;
      }
      try {
        column.close();
      } catch (RuntimeException | Error failure) {
        if (error == null) {
          error = failure;
        } else if (error != failure) {
          error.addSuppressed(failure);
        }
      }
    }
    if (error instanceof RuntimeException) {
      throw (RuntimeException) error;
    } else if (error != null) {
      throw (Error) error;
    }
  }
}
