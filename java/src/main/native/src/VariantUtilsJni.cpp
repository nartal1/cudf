/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "cudf_jni_apis.hpp"
#include "dtype_utils.hpp"
#include "error.hpp"
#include "jni_utils.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/io/experimental/variant.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <jni.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {

std::unique_ptr<cudf::column> make_status_column(cudf::size_type size,
                                                 bool initialize_to_success,
                                                 cuda::stream_ref stream,
                                                 rmm::device_async_resource_ref mr)
{
  auto status_column = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::UINT8}, size, cudf::mask_state::UNALLOCATED, stream, mr);
  if (initialize_to_success && size > 0) {
    auto status_view = status_column->mutable_view();
    CUDF_CUDA_TRY(
      cudaMemsetAsync(status_view.data<uint8_t>(), 0, size * sizeof(uint8_t), stream.get()));
  }
  return status_column;
}

jlongArray release_variant_result(JNIEnv* env,
                                  std::unique_ptr<cudf::column> value,
                                  std::unique_ptr<cudf::column> status)
{
  cudf::jni::native_jlongArray result(env, 2);
  // Complete all fallible JNI allocation/acquisition before transferring either column.
  auto handles = result.data();
  handles[0]   = cudf::jni::release_as_jlong(value);
  handles[1]   = cudf::jni::release_as_jlong(status);
  return result.get_jArray();
}

// The returned views alias buffers owned by `paths`, which must outlive them.
std::vector<std::string_view> path_views(cudf::jni::native_jstringArray const& paths)
{
  std::vector<std::string_view> views;
  views.reserve(paths.size());
  for (int i = 0; i < paths.size(); ++i) {
    auto const& path = paths[i];
    CUDF_EXPECTS(!path.is_null(), "path is null", std::invalid_argument);
    views.push_back(static_cast<std::string_view>(path));
  }
  return views;
}

// One independently owned status column per path, so that each result can be closed on its own.
std::vector<std::unique_ptr<cudf::column>> make_status_columns(std::size_t num_paths,
                                                               cudf::size_type size,
                                                               cuda::stream_ref stream,
                                                               rmm::device_async_resource_ref mr)
{
  std::vector<std::unique_ptr<cudf::column>> statuses;
  statuses.reserve(num_paths);
  for (std::size_t i = 0; i < num_paths; ++i) {
    statuses.push_back(make_status_column(size, false, stream, mr));
  }
  return statuses;
}

std::vector<cudf::mutable_column_view> as_mutable_views(
  std::vector<std::unique_ptr<cudf::column>>& columns)
{
  std::vector<cudf::mutable_column_view> views;
  views.reserve(columns.size());
  for (auto& column : columns) {
    views.push_back(column->mutable_view());
  }
  return views;
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL Java_ai_rapids_cudf_VariantUtils_getVariantFieldValue(
  JNIEnv* env, jclass, jlong variant_struct_handle, jstring j_path)
{
  JNI_NULL_CHECK(env, variant_struct_handle, "variant struct column is null", 0);
  JNI_NULL_CHECK(env, j_path, "path is null", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const& variant_struct = *reinterpret_cast<cudf::column_view const*>(variant_struct_handle);
    cudf::jni::native_jstring path(env, j_path);
    return cudf::jni::release_as_jlong(
      cudf::io::parquet::experimental::get_variant_field(variant_struct,
                                                         path,
                                                         std::nullopt,
                                                         cudf::get_default_stream(),
                                                         cudf::get_current_device_resource_ref()));
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT jlong JNICALL Java_ai_rapids_cudf_VariantUtils_getVariantTypeId(JNIEnv* env,
                                                                          jclass,
                                                                          jlong value_bytes_handle)
{
  JNI_NULL_CHECK(env, value_bytes_handle, "value bytes column is null", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const& value_bytes = *reinterpret_cast<cudf::column_view const*>(value_bytes_handle);
    return cudf::jni::release_as_jlong(cudf::io::parquet::experimental::get_variant_type_id(
      value_bytes, cudf::get_default_stream(), cudf::get_current_device_resource_ref()));
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT jlong JNICALL Java_ai_rapids_cudf_VariantUtils_castVariantValue(
  JNIEnv* env, jclass, jlong value_bytes_handle, jint cudf_type_id, jint scale)
{
  JNI_NULL_CHECK(env, value_bytes_handle, "value bytes column is null", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const& value_bytes = *reinterpret_cast<cudf::column_view const*>(value_bytes_handle);
    return cudf::jni::release_as_jlong(
      cudf::io::parquet::experimental::cast_variant(value_bytes,
                                                    cudf::jni::make_data_type(cudf_type_id, scale),
                                                    std::nullopt,
                                                    cudf::get_default_stream(),
                                                    cudf::get_current_device_resource_ref()));
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT jlong JNICALL Java_ai_rapids_cudf_VariantUtils_castVariantInteger(
  JNIEnv* env, jclass, jlong value_bytes_handle, jint cudf_type_id)
{
  JNI_NULL_CHECK(env, value_bytes_handle, "value bytes column is null", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const& value_bytes = *reinterpret_cast<cudf::column_view const*>(value_bytes_handle);
    return cudf::jni::release_as_jlong(cudf::io::parquet::experimental::cast_variant_integer(
      value_bytes,
      cudf::jni::make_data_type(cudf_type_id, 0),
      std::nullopt,
      cudf::get_default_stream(),
      cudf::get_current_device_resource_ref()));
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT jlongArray JNICALL Java_ai_rapids_cudf_VariantUtils_castVariantIntegerWithStatus(
  JNIEnv* env, jclass, jlong value_bytes_handle, jint cudf_type_id, jlong prior_status_handle)
{
  JNI_NULL_CHECK(env, value_bytes_handle, "value bytes column is null", nullptr);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const stream       = cudf::get_default_stream();
    auto const mr           = cudf::get_current_device_resource_ref();
    auto const& value_bytes = *reinterpret_cast<cudf::column_view const*>(value_bytes_handle);

    std::unique_ptr<cudf::column> status;
    if (prior_status_handle == 0) {
      status = make_status_column(value_bytes.size(), true, stream, mr);
    } else {
      auto const& prior_status = *reinterpret_cast<cudf::column_view const*>(prior_status_handle);
      status                   = std::make_unique<cudf::column>(prior_status, stream, mr);
    }

    auto status_view = status->mutable_view();
    auto value       = cudf::io::parquet::experimental::cast_variant_integer(
      value_bytes, cudf::jni::make_data_type(cudf_type_id, 0), status_view, stream, mr);
    return release_variant_result(env, std::move(value), std::move(status));
  }
  JNI_CATCH(env, nullptr);
}

JNIEXPORT jlongArray JNICALL
Java_ai_rapids_cudf_VariantUtils_countVariantStatuses(JNIEnv* env, jclass, jlong status_handle)
{
  JNI_NULL_CHECK(env, status_handle, "status column is null", nullptr);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const& status = *reinterpret_cast<cudf::column_view const*>(status_handle);
    auto const counts =
      cudf::io::parquet::experimental::count_variant_statuses(status, cudf::get_default_stream());
    cudf::jni::native_jlongArray result(env, static_cast<int>(counts.size()));
    for (std::size_t i = 0; i < counts.size(); ++i) {
      result[static_cast<int>(i)] = counts[i];
    }
    return result.get_jArray();
  }
  JNI_CATCH(env, nullptr);
}

JNIEXPORT jlong JNICALL Java_ai_rapids_cudf_VariantUtils_extractVariantField(
  JNIEnv* env, jclass, jlong variant_struct_handle, jstring j_path, jint cudf_type_id, jint scale)
{
  JNI_NULL_CHECK(env, variant_struct_handle, "variant struct column is null", 0);
  JNI_NULL_CHECK(env, j_path, "path is null", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const& variant_struct = *reinterpret_cast<cudf::column_view const*>(variant_struct_handle);
    cudf::jni::native_jstring path(env, j_path);
    return cudf::jni::release_as_jlong(cudf::io::parquet::experimental::extract_variant_field(
      variant_struct,
      path,
      cudf::jni::make_data_type(cudf_type_id, scale),
      std::nullopt,
      cudf::get_default_stream(),
      cudf::get_current_device_resource_ref()));
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT jlongArray JNICALL Java_ai_rapids_cudf_VariantUtils_getVariantFieldValueWithStatus(
  JNIEnv* env, jclass, jlong variant_struct_handle, jstring j_path)
{
  JNI_NULL_CHECK(env, variant_struct_handle, "variant struct column is null", nullptr);
  JNI_NULL_CHECK(env, j_path, "path is null", nullptr);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const stream          = cudf::get_default_stream();
    auto const mr              = cudf::get_current_device_resource_ref();
    auto const& variant_struct = *reinterpret_cast<cudf::column_view const*>(variant_struct_handle);
    cudf::jni::native_jstring path(env, j_path);
    auto status      = make_status_column(variant_struct.size(), false, stream, mr);
    auto status_view = status->mutable_view();
    auto value       = cudf::io::parquet::experimental::get_variant_field(
      variant_struct, path, status_view, stream, mr);
    return release_variant_result(env, std::move(value), std::move(status));
  }
  JNI_CATCH(env, nullptr);
}

JNIEXPORT jlongArray JNICALL
Java_ai_rapids_cudf_VariantUtils_castVariantValueWithStatus(JNIEnv* env,
                                                            jclass,
                                                            jlong value_bytes_handle,
                                                            jint cudf_type_id,
                                                            jint scale,
                                                            jlong prior_status_handle)
{
  JNI_NULL_CHECK(env, value_bytes_handle, "value bytes column is null", nullptr);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const stream       = cudf::get_default_stream();
    auto const mr           = cudf::get_current_device_resource_ref();
    auto const& value_bytes = *reinterpret_cast<cudf::column_view const*>(value_bytes_handle);

    std::unique_ptr<cudf::column> status;
    if (prior_status_handle == 0) {
      status = make_status_column(value_bytes.size(), true, stream, mr);
    } else {
      auto const& prior_status = *reinterpret_cast<cudf::column_view const*>(prior_status_handle);
      status                   = std::make_unique<cudf::column>(prior_status, stream, mr);
    }

    auto status_view = status->mutable_view();
    auto value       = cudf::io::parquet::experimental::cast_variant(
      value_bytes, cudf::jni::make_data_type(cudf_type_id, scale), status_view, stream, mr);
    return release_variant_result(env, std::move(value), std::move(status));
  }
  JNI_CATCH(env, nullptr);
}

JNIEXPORT jlongArray JNICALL Java_ai_rapids_cudf_VariantUtils_extractVariantFieldWithStatus(
  JNIEnv* env, jclass, jlong variant_struct_handle, jstring j_path, jint cudf_type_id, jint scale)
{
  JNI_NULL_CHECK(env, variant_struct_handle, "variant struct column is null", nullptr);
  JNI_NULL_CHECK(env, j_path, "path is null", nullptr);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const stream          = cudf::get_default_stream();
    auto const mr              = cudf::get_current_device_resource_ref();
    auto const& variant_struct = *reinterpret_cast<cudf::column_view const*>(variant_struct_handle);
    cudf::jni::native_jstring path(env, j_path);
    auto status      = make_status_column(variant_struct.size(), false, stream, mr);
    auto status_view = status->mutable_view();
    auto value       = cudf::io::parquet::experimental::extract_variant_field(
      variant_struct,
      path,
      cudf::jni::make_data_type(cudf_type_id, scale),
      status_view,
      stream,
      mr);
    return release_variant_result(env, std::move(value), std::move(status));
  }
  JNI_CATCH(env, nullptr);
}

JNIEXPORT jlongArray JNICALL Java_ai_rapids_cudf_VariantUtils_getVariantFieldValues(
  JNIEnv* env, jclass, jlong variant_struct_handle, jobjectArray j_paths, jboolean with_status)
{
  JNI_NULL_CHECK(env, variant_struct_handle, "variant struct column is null", nullptr);
  JNI_NULL_CHECK(env, j_paths, "paths is null", nullptr);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const stream          = cudf::get_default_stream();
    auto const mr              = cudf::get_current_device_resource_ref();
    auto const& variant_struct = *reinterpret_cast<cudf::column_view const*>(variant_struct_handle);
    cudf::jni::native_jstringArray n_paths(env, j_paths);
    auto const paths = path_views(n_paths);
    std::vector<std::unique_ptr<cudf::column>> statuses;
    if (with_status) {
      statuses = make_status_columns(paths.size(), variant_struct.size(), stream, mr);
    }
    auto const status_views = as_mutable_views(statuses);
    auto values             = cudf::io::parquet::experimental::get_variant_fields(
      variant_struct, paths, status_views, stream, mr);
    // Returns the value handles in path order, followed by the status handles in path order.
    return cudf::jni::convert_table_for_return(env, values, std::move(statuses));
  }
  JNI_CATCH(env, nullptr);
}

JNIEXPORT jlongArray JNICALL
Java_ai_rapids_cudf_VariantUtils_extractVariantFields(JNIEnv* env,
                                                      jclass,
                                                      jlong variant_struct_handle,
                                                      jobjectArray j_paths,
                                                      jintArray j_type_ids,
                                                      jintArray j_scales,
                                                      jboolean with_status)
{
  JNI_NULL_CHECK(env, variant_struct_handle, "variant struct column is null", nullptr);
  JNI_NULL_CHECK(env, j_paths, "paths is null", nullptr);
  JNI_NULL_CHECK(env, j_type_ids, "type ids is null", nullptr);
  JNI_NULL_CHECK(env, j_scales, "scales is null", nullptr);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const stream          = cudf::get_default_stream();
    auto const mr              = cudf::get_current_device_resource_ref();
    auto const& variant_struct = *reinterpret_cast<cudf::column_view const*>(variant_struct_handle);
    cudf::jni::native_jstringArray n_paths(env, j_paths);
    auto const paths = path_views(n_paths);
    cudf::jni::native_jintArray type_ids(env, j_type_ids);
    cudf::jni::native_jintArray scales(env, j_scales);
    CUDF_EXPECTS(type_ids.size() == scales.size(),
                 "type ids and scales must have the same length",
                 std::invalid_argument);
    std::vector<cudf::data_type> types;
    types.reserve(type_ids.size());
    for (int i = 0; i < type_ids.size(); ++i) {
      types.push_back(cudf::jni::make_data_type(type_ids[i], scales[i]));
    }
    std::vector<std::unique_ptr<cudf::column>> statuses;
    if (with_status) {
      statuses = make_status_columns(paths.size(), variant_struct.size(), stream, mr);
    }
    auto const status_views = as_mutable_views(statuses);
    auto values             = cudf::io::parquet::experimental::extract_variant_fields(
      variant_struct, paths, types, status_views, stream, mr);
    // Returns the value handles in path order, followed by the status handles in path order.
    return cudf::jni::convert_table_for_return(env, values, std::move(statuses));
  }
  JNI_CATCH(env, nullptr);
}

JNIEXPORT jlongArray JNICALL
Java_ai_rapids_cudf_VariantUtils_extractTypedVariantFields(JNIEnv* env,
                                                           jclass,
                                                           jlong variant_struct_handle,
                                                           jobjectArray j_paths,
                                                           jintArray j_type_ids,
                                                           jintArray j_scales,
                                                           jbooleanArray j_any_width_integer,
                                                           jbooleanArray j_spark_try_cast,
                                                           jintArray j_spark_decimal_precisions,
                                                           jint spark_float_to_string,
                                                           jlong unknown_type_mask,
                                                           jboolean with_status,
                                                           jboolean with_source_types)
{
  JNI_NULL_CHECK(env, variant_struct_handle, "variant struct column is null", nullptr);
  JNI_NULL_CHECK(env, j_paths, "paths is null", nullptr);
  JNI_NULL_CHECK(env, j_type_ids, "type ids is null", nullptr);
  JNI_NULL_CHECK(env, j_scales, "scales is null", nullptr);
  JNI_TRY
  {
    namespace expns = cudf::io::parquet::experimental;
    cudf::jni::auto_set_device(env);
    auto const stream          = cudf::get_default_stream();
    auto const mr              = cudf::get_current_device_resource_ref();
    auto const& variant_struct = *reinterpret_cast<cudf::column_view const*>(variant_struct_handle);
    cudf::jni::native_jstringArray n_paths(env, j_paths);
    auto const paths = path_views(n_paths);
    cudf::jni::native_jintArray type_ids(env, j_type_ids);
    cudf::jni::native_jintArray scales(env, j_scales);
    CUDF_EXPECTS(type_ids.size() == scales.size(),
                 "type ids and scales must have the same length",
                 std::invalid_argument);
    std::vector<cudf::data_type> types;
    types.reserve(type_ids.size());
    for (int i = 0; i < type_ids.size(); ++i) {
      types.push_back(cudf::jni::make_data_type(type_ids[i], scales[i]));
    }
    expns::extract_variant_fields_options options;
    if (j_any_width_integer != nullptr) {
      cudf::jni::native_jbooleanArray any_width(env, j_any_width_integer);
      options.any_width_integer.reserve(any_width.size());
      for (int i = 0; i < any_width.size(); ++i) {
        options.any_width_integer.push_back(any_width[i] != JNI_FALSE);
      }
    }
    if (j_spark_try_cast != nullptr) {
      cudf::jni::native_jbooleanArray try_cast(env, j_spark_try_cast);
      options.spark_try_cast.reserve(try_cast.size());
      for (int i = 0; i < try_cast.size(); ++i) {
        options.spark_try_cast.push_back(try_cast[i] != JNI_FALSE);
      }
    }
    if (j_spark_decimal_precisions != nullptr) {
      cudf::jni::native_jintArray precisions(env, j_spark_decimal_precisions);
      options.spark_decimal_precisions.assign(precisions.begin(), precisions.end());
    }
    // `SparkFloatToString.getNativeId()`, an enumerator of `spark_float_to_string_format`
    options.spark_float_to_string =
      static_cast<expns::spark_float_to_string_format>(spark_float_to_string);
    options.unknown_type_mask   = static_cast<uint64_t>(unknown_type_mask);
    options.return_statuses     = with_status;
    options.return_source_types = with_source_types;

    auto extracted =
      expns::extract_typed_variant_fields(variant_struct, paths, types, options, stream, mr);

    // The value handles in path order, then the status handles in path order when requested, then
    // the source type handles in path order when requested, then each path's status counts, then
    // each path's source type counts when requested. Every fallible JNI step happens before any
    // column is released.
    auto const num_paths   = static_cast<int>(paths.size());
    auto const num_handles = num_paths * (1 + (with_status ? 1 : 0) + (with_source_types ? 1 : 0));
    auto const source_types_start = num_paths * (with_status ? 2 : 1);
    auto const counts_start       = num_handles;
    auto const type_counts_start = counts_start + num_paths * expns::num_variant_operation_statuses;
    auto const result_size =
      type_counts_start + (with_source_types ? num_paths * expns::num_variant_logical_types : 0);
    cudf::jni::native_jlongArray result(env, result_size);
    auto* const out = result.data();
    for (int i = 0; i < num_paths; ++i) {
      auto const& counts = extracted.status_counts[i];
      for (int s = 0; s < expns::num_variant_operation_statuses; ++s) {
        out[counts_start + i * expns::num_variant_operation_statuses + s] = counts[s];
      }
      if (with_source_types) {
        auto const& type_counts = extracted.source_type_counts[i];
        for (int t = 0; t < expns::num_variant_logical_types; ++t) {
          out[type_counts_start + i * expns::num_variant_logical_types + t] = type_counts[t];
        }
      }
    }
    auto columns = extracted.columns->release();
    for (int i = 0; i < num_paths; ++i) {
      out[i] = cudf::jni::release_as_jlong(columns[i]);
      if (with_status) { out[num_paths + i] = cudf::jni::release_as_jlong(extracted.statuses[i]); }
      if (with_source_types) {
        out[source_types_start + i] = cudf::jni::release_as_jlong(extracted.source_types[i]);
      }
    }
    return result.get_jArray();
  }
  JNI_CATCH(env, nullptr);
}

}  // extern "C"
