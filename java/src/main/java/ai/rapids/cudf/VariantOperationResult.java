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
 * with each status, and has no status column when statuses were not requested.
 */
@Experimental
public final class VariantOperationResult implements AutoCloseable {
  private static final int VALUE_COLUMN_INDEX = 0;
  private static final int STATUS_COLUMN_INDEX = 1;

  private ColumnVector[] columns;
  private final long[] statusCounts;

  VariantOperationResult(long[] columnHandles) {
    if (columnHandles == null || columnHandles.length != 2) {
      throw new IllegalArgumentException("a Variant operation result must contain two columns");
    }
    columns = ColumnVector.getColumnVectorsFromPointers(columnHandles);
    statusCounts = null;
  }

  VariantOperationResult(ColumnVector value, ColumnVector status) {
    if (value == null || status == null) {
      throw new IllegalArgumentException("a Variant operation result must contain two columns");
    }
    columns = new ColumnVector[] {value, status};
    statusCounts = null;
  }

  /**
   * Wrap a value column, an optional status column and the count of rows with each status,
   * indexed by {@link VariantOperationStatus#getNativeId()}. Takes ownership of both columns.
   */
  VariantOperationResult(ColumnVector value, ColumnVector status, long[] statusCounts) {
    if (value == null || statusCounts == null) {
      throw new IllegalArgumentException("a Variant operation result needs a value and counts");
    }
    columns = new ColumnVector[] {value, status};
    this.statusCounts = statusCounts;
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
