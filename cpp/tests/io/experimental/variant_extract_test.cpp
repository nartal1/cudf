/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "apache_variant_fixtures.hpp"

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/testing_main.hpp>
#include <cudf_test/type_lists.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/io/experimental/variant.hpp>
#include <cudf/io/experimental/variant_spec.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/structs/structs_column_view.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/span.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace avf = cudf::test::apache_variant_fixtures;

namespace {

// VARIANT value-header factory helpers.
//
// Every VARIANT value begins with a one-byte "value metadata" header. Its bits
// are (per the Apache Parquet variant spec [1]):
//
//   bit index:  7  6  5  4  3  2 | 1  0
//   field:      <- value_header ->|basic
//
//   - basic_type (low 2 bits): 0=primitive, 1=short_string, 2=object, 3=array
//   - value_header (high 6 bits): meaning depends on basic_type
//       * primitive    -> physical type id (variant_primitive_type below)
//       * short_string -> string length in bytes (0..63)
//       * object/array -> field-id / field-offset size flags
//
// The enums below let tests spell header bytes out by name (and avoid
// endianness ambiguity in the bit layout) instead of using magic numbers.
//
// [1] https://github.com/apache/parquet-format/blob/master/VariantEncoding.md
using cudf::io::parquet::experimental::variant_basic_type;
using cudf::io::parquet::experimental::variant_primitive_type;

// Compose a value-metadata header byte from a basic type and its 6-bit value_header.
constexpr uint8_t make_variant_header(variant_basic_type basic, uint8_t value_header)
{
  CUDF_EXPECTS(value_header <= 0x3F, "VARIANT value_header must fit in 6 bits");
  return static_cast<uint8_t>(static_cast<uint8_t>(basic) | (value_header << 2));
}

// Header byte for a primitive value of the given physical type.
constexpr uint8_t make_variant_primitive(variant_primitive_type type)
{
  return make_variant_header(variant_basic_type::PRIMITIVE, static_cast<uint8_t>(type));
}

// Header byte for a short string of the given length (must fit in 6 bits: 0..63).
constexpr uint8_t make_variant_short_string_header(std::size_t length)
{
  CUDF_EXPECTS(length <= 0x3F, "VARIANT short string length must fit in 6 bits");
  return make_variant_header(variant_basic_type::SHORT_STRING, static_cast<uint8_t>(length));
}

// Header byte for an object value with 1-byte field ids and 1-byte offsets
// (is_large=false), i.e. value_header == 0.
constexpr uint8_t make_variant_object_header()
{
  return make_variant_header(variant_basic_type::OBJECT, 0);
}

// Build a struct `column_view` over (metadata, value) without copying.
inline cudf::column_view wrap_variant_view(cudf::column_view const& metadata,
                                           cudf::column_view const& value)
{
  CUDF_EXPECTS(metadata.size() == value.size(),
               "metadata and value columns must have the same number of rows");
  return cudf::column_view{cudf::data_type{cudf::type_id::STRUCT},
                           value.size(),
                           nullptr,
                           nullptr,
                           0,
                           0,
                           {metadata, value}};
}

// Wrap a single-row (metadata, value) pair as a VARIANT struct column.
inline cudf::test::structs_column_wrapper wrap_single_variant(std::vector<uint8_t> const& meta,
                                                              std::vector<uint8_t> const& val)
{
  cudf::test::lists_column_wrapper<uint8_t> m(meta.begin(), meta.end());
  cudf::test::lists_column_wrapper<uint8_t> v(val.begin(), val.end());
  return cudf::test::structs_column_wrapper{{m, v}};
}

// Wrap an Apache parquet-testing fixture into a single-row VARIANT struct column.
template <std::size_t M, std::size_t V>
cudf::test::structs_column_wrapper make_apache_variant(avf::fixture<M, V> const& f)
{
  cudf::test::lists_column_wrapper<uint8_t> m(f.metadata.begin(), f.metadata.end());
  cudf::test::lists_column_wrapper<uint8_t> v(f.value.begin(), f.value.end());
  return cudf::test::structs_column_wrapper{{m, v}};
}

// Three-row VARIANT fixture reused by multiple multi-row tests below.
//   Row 0: dict {x,y}, value { x: INT32(7),  y: "hi"  }
//   Row 1: dict {x,z}, value { x: INT32(42), z: INT32(99) }
//   Row 2: dict {y},   value { y: "zzz" }
inline cudf::test::structs_column_wrapper make_xyz_three_row_variant()
{
  std::vector<uint8_t> const m1 = {0x01, 0x02, 0x00, 0x01, 0x02, 'x', 'y'};
  std::vector<uint8_t> const v1 = {
    0x02, 0x02, 0x00, 0x01, 0x00, 0x05, 0x08, 0x14, 0x07, 0x00, 0x00, 0x00, 0x09, 'h', 'i'};
  std::vector<uint8_t> const m2 = {0x01, 0x02, 0x00, 0x01, 0x02, 'x', 'z'};
  // clang-format off
  std::vector<uint8_t> const v2 = {
    0x02, 0x02, 0x00, 0x01, 0x00, 0x05, 0x0a,
    0x14, 0x2a, 0x00, 0x00, 0x00,
    0x14, 0x63, 0x00, 0x00, 0x00};
  // clang-format on
  std::vector<uint8_t> const m3 = {0x01, 0x01, 0x00, 0x01, 'y'};
  std::vector<uint8_t> const v3 = {0x02, 0x01, 0x00, 0x00, 0x04, 0x0d, 'z', 'z', 'z'};

  cudf::test::lists_column_wrapper<uint8_t> meta{
    {m1.begin(), m1.end()}, {m2.begin(), m2.end()}, {m3.begin(), m3.end()}};
  cudf::test::lists_column_wrapper<uint8_t> val{
    {v1.begin(), v1.end()}, {v2.begin(), v2.end()}, {v3.begin(), v3.end()}};
  return cudf::test::structs_column_wrapper{{meta, val}};
}

}  // namespace

using op_status = cudf::io::parquet::experimental::variant_operation_status;
namespace expns = cudf::io::parquet::experimental;
auto const& cmr = cudf::get_current_device_resource_ref;

/**
 * @brief Helper using fixed_width_column_wrapper comparison for the common case where the status
 * column has no nulls.
 */
static void expect_status_values(cudf::column_view const& status,
                                 std::vector<uint8_t> const& expected)
{
  cudf::test::fixed_width_column_wrapper<uint8_t> exp(expected.begin(), expected.end());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(status, exp);
}

/**
 * @brief Allocates a non-nullable UINT8 column of `num_rows` rows, pre-filled with
 * `variant_operation_status::SUCCESS`, for callers to pass as the in-out `status` parameter of
 * `get_variant_field`/`cast_variant`/`extract_variant_field`. `cast_variant` reads `status`'s
 * existing values as incoming status, so a fresh buffer (no real incoming status to propagate)
 * must be seeded with `SUCCESS` before use.
 */
static std::unique_ptr<cudf::column> make_status_buffer(cudf::size_type num_rows)
{
  auto col = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::UINT8}, num_rows, cudf::mask_state::UNALLOCATED);
  if (num_rows > 0) {
    CUDF_CUDA_TRY(cudaMemsetAsync(col->mutable_view().data<uint8_t>(),
                                  0,
                                  static_cast<std::size_t>(num_rows),
                                  cudf::test::get_default_stream().get()));
  }
  return col;
}

constexpr uint8_t ST_SUCCESS   = static_cast<uint8_t>(op_status::SUCCESS);
constexpr uint8_t ST_ROW_NULL  = static_cast<uint8_t>(op_status::ROW_NULL);
constexpr uint8_t ST_MISSING   = static_cast<uint8_t>(op_status::MISSING_PATH);
constexpr uint8_t ST_VNULL     = static_cast<uint8_t>(op_status::VARIANT_NULL);
constexpr uint8_t ST_MISMATCH  = static_cast<uint8_t>(op_status::TYPE_MISMATCH);
constexpr uint8_t ST_MALFORMED = static_cast<uint8_t>(op_status::MALFORMED_VARIANT);
constexpr uint8_t ST_OVERFLOW  = static_cast<uint8_t>(op_status::OVERFLOW);

struct ExtractVariantFieldTest : public cudf::test::BaseFixture {};

TEST_F(ExtractVariantFieldTest, NullStructRow)
{
  std::vector<uint8_t> const m = {0x01, 0x01, 0x00, 0x01, 'x'};
  // Row 0 object also exercises a mismatched field_id_size (2 bytes) vs field_offset_size (1 byte)
  std::vector<uint8_t> const v = {0x12, 0x01, 0x00, 0x00, 0x00, 0x05, 0x14, 0x07, 0x00, 0x00, 0x00};
  cudf::test::lists_column_wrapper<uint8_t> meta{{m.begin(), m.end()}, {0x00}};
  cudf::test::lists_column_wrapper<uint8_t> val{{v.begin(), v.end()}, {0x00}};
  // Use the validity vector to mask the second row null.
  cudf::test::structs_column_wrapper col{{meta, val}, std::vector<bool>{true, false}};

  auto got =
    cudf::io::parquet::experimental::extract_variant_field(col,
                                                           "x",
                                                           cudf::data_type{cudf::type_id::INT32},
                                                           std::nullopt,
                                                           cudf::test::get_default_stream());

  cudf::test::fixed_width_column_wrapper<int32_t> expected({7, 0}, {true, false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(ExtractVariantFieldTest, NonObjectValueYieldsNull)
{
  std::vector<uint8_t> const metab = {0x01, 0x01, 0x00, 0x01, static_cast<uint8_t>('x')};
  // Primitive int32 only (not wrapped in object)
  std::vector<uint8_t> const valb = {0x14, 0x07, 0x00, 0x00, 0x00};
  auto col                        = wrap_single_variant(metab, valb);

  auto got =
    cudf::io::parquet::experimental::extract_variant_field(col,
                                                           "x",
                                                           cudf::data_type{cudf::type_id::INT32},
                                                           std::nullopt,
                                                           cudf::test::get_default_stream());

  cudf::test::fixed_width_column_wrapper<int32_t> expected({0}, {false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(ExtractVariantFieldTest, InvalidMetadataYieldsNull)
{
  // Too short to be valid VARIANT metadata V1
  std::vector<uint8_t> const metab = {0x02};
  std::vector<uint8_t> const valb  = {0x02, 0x01, 0x00, 0x00, 0x05, 0x14, 0x07, 0x00, 0x00, 0x00};
  auto col                         = wrap_single_variant(metab, valb);

  auto got =
    cudf::io::parquet::experimental::extract_variant_field(col,
                                                           "x",
                                                           cudf::data_type{cudf::type_id::INT32},
                                                           std::nullopt,
                                                           cudf::test::get_default_stream());

  cudf::test::fixed_width_column_wrapper<int32_t> expected({0}, {false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(ExtractVariantFieldTest, UnsupportedMetadataVersionYieldsNull)
{
  // Variant version != v1 must produce null on field lookup.
  std::vector<uint8_t> const metab = {0x02, 0x01, 0x00, 0x01, static_cast<uint8_t>('x')};
  std::vector<uint8_t> const valb  = {0x02, 0x01, 0x00, 0x00, 0x05, 0x14, 0x07, 0x00, 0x00, 0x00};
  auto col                         = wrap_single_variant(metab, valb);

  auto got =
    cudf::io::parquet::experimental::extract_variant_field(col,
                                                           "x",
                                                           cudf::data_type{cudf::type_id::INT32},
                                                           std::nullopt,
                                                           cudf::test::get_default_stream());

  cudf::test::fixed_width_column_wrapper<int32_t> expected({0}, {false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(ExtractVariantFieldTest, TruncatedObjectValueYieldsNull)
{
  std::vector<uint8_t> const metab = {0x01, 0x01, 0x00, 0x01, static_cast<uint8_t>('x')};
  // Object header only (truncated)
  std::vector<uint8_t> const valb = {0x02};
  auto col                        = wrap_single_variant(metab, valb);

  auto got =
    cudf::io::parquet::experimental::extract_variant_field(col,
                                                           "x",
                                                           cudf::data_type{cudf::type_id::INT32},
                                                           std::nullopt,
                                                           cudf::test::get_default_stream());

  cudf::test::fixed_width_column_wrapper<int32_t> expected({0}, {false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(ExtractVariantFieldTest, MultiRow)
{
  auto col    = make_xyz_three_row_variant();
  auto stream = cudf::test::get_default_stream();
  auto x      = cudf::io::parquet::experimental::extract_variant_field(
    col, "x", cudf::data_type{cudf::type_id::INT32}, std::nullopt, stream);
  cudf::test::fixed_width_column_wrapper<int32_t> x_exp({7, 42, 0}, {true, true, false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*x, x_exp);

  auto y = cudf::io::parquet::experimental::extract_variant_field(
    col, "y", cudf::data_type{cudf::type_id::STRING}, std::nullopt, stream);
  cudf::test::strings_column_wrapper y_exp({"hi", "", "zzz"}, {true, false, true});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*y, y_exp);

  auto z = cudf::io::parquet::experimental::extract_variant_field(
    col, "z", cudf::data_type{cudf::type_id::INT32}, std::nullopt, stream);
  cudf::test::fixed_width_column_wrapper<int32_t> z_exp({0, 99, 0}, {false, true, false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*z, z_exp);
}

TEST_F(ExtractVariantFieldTest, SlicedInput)
{
  // Slice rows [1, 3); extracted column must reflect the slice, not the underlying child rows.
  auto const col    = make_xyz_three_row_variant();
  auto const sliced = cudf::slice(col, {1, 3}).front();

  auto got =
    cudf::io::parquet::experimental::extract_variant_field(sliced,
                                                           "x",
                                                           cudf::data_type{cudf::type_id::INT32},
                                                           std::nullopt,
                                                           cudf::test::get_default_stream());

  cudf::test::fixed_width_column_wrapper<int32_t> expected({42, 0}, {true, false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(ExtractVariantFieldTest, ApacheObjectPrimitiveStringFields)
{
  auto col     = make_apache_variant(avf::object_primitive);
  auto stream  = cudf::test::get_default_stream();
  auto const s = cudf::data_type{cudf::type_id::STRING};

  for (auto const& [field, expected_str] :
       {std::pair{"string_field", "Apache Parquet"},
        std::pair{"timestamp_field", "2025-04-16T12:34:56.78"}}) {
    SCOPED_TRACE(std::string{"field: "} + field);
    auto got =
      cudf::io::parquet::experimental::extract_variant_field(col, field, s, std::nullopt, stream);
    cudf::test::strings_column_wrapper expected({expected_str});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
  }
}

TEST_F(ExtractVariantFieldTest, ApacheObjectPrimitiveNullCases)
{
  auto col     = make_apache_variant(avf::object_primitive);
  auto stream  = cudf::test::get_default_stream();
  auto const s = cudf::data_type{cudf::type_id::STRING};

  for (auto const& field : {"no_such_field", "null_field"}) {
    SCOPED_TRACE(std::string{"field: "} + field);
    auto got =
      cudf::io::parquet::experimental::extract_variant_field(col, field, s, std::nullopt, stream);
    ASSERT_EQ(got->size(), 1);
    EXPECT_EQ(got->null_count(), 1);
  }
}

TEST_F(ExtractVariantFieldTest, ApacheObjectPrimitiveIntField)
{
  auto col = make_apache_variant(avf::object_primitive);
  auto got =
    cudf::io::parquet::experimental::extract_variant_field(col,
                                                           "int_field",
                                                           cudf::data_type{cudf::type_id::INT8},
                                                           std::nullopt,
                                                           cudf::test::get_default_stream());
  cudf::test::fixed_width_column_wrapper<int8_t> expected{int8_t{1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(ExtractVariantFieldTest, ApacheObjectNested)
{
  auto col         = make_apache_variant(avf::object_nested);
  auto stream      = cudf::test::get_default_stream();
  auto const check = [&](char const* path, auto expected_val) {
    using T = decltype(expected_val);
    SCOPED_TRACE(std::string{"path: "} + path);
    if constexpr (std::is_same_v<T, char const*>) {
      auto got = cudf::io::parquet::experimental::extract_variant_field(
        col, path, cudf::data_type{cudf::type_id::STRING}, std::nullopt, stream);
      cudf::test::strings_column_wrapper expected({expected_val});
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
    } else {
      auto got = cudf::io::parquet::experimental::extract_variant_field(
        col, path, cudf::data_type{cudf::type_to_id<T>()}, std::nullopt, stream);
      cudf::test::fixed_width_column_wrapper<T> expected{expected_val};
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
    }
  };

  check("$.observation.location", "In the Volcano");
  check("$.observation.time", "12:34:56");
  check("$.observation.value.temperature", int8_t{123});
  check("$.species.name", "lava monster");
  check("$.species.population", int16_t{6789});
  check("$.id", int8_t{1});
}

TEST_F(ExtractVariantFieldTest, ApacheObjectEmpty)
{
  auto col = make_apache_variant(avf::object_empty);
  auto got =
    cudf::io::parquet::experimental::extract_variant_field(col,
                                                           "foo",
                                                           cudf::data_type{cudf::type_id::STRING},
                                                           std::nullopt,
                                                           cudf::test::get_default_stream());
  ASSERT_EQ(got->size(), 1);
  EXPECT_EQ(got->null_count(), 1);
}

TEST_F(ExtractVariantFieldTest, ApacheObjectNestedChainedCalls)
{
  auto col    = make_apache_variant(avf::object_nested);
  auto stream = cudf::test::get_default_stream();

  auto single = cudf::io::parquet::experimental::get_variant_field(
    col, "$.observation.value.temperature", std::nullopt, stream);

  auto const meta_v = cudf::structs_column_view{col}.get_sliced_child(0, stream);
  auto obs =
    cudf::io::parquet::experimental::get_variant_field(col, "observation", std::nullopt, stream);
  auto vobj = cudf::io::parquet::experimental::get_variant_field(
    wrap_variant_view(meta_v, obs->view()), "value", std::nullopt, stream);
  auto chained = cudf::io::parquet::experimental::get_variant_field(
    wrap_variant_view(meta_v, vobj->view()), "temperature", std::nullopt, stream);

  EXPECT_EQ(single->type().id(), cudf::type_id::LIST);
  EXPECT_EQ(chained->type().id(), cudf::type_id::LIST);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*single, *chained);
}

TEST_F(ExtractVariantFieldTest, ApacheObjectNestedMissingIntermediate)
{
  auto col    = make_apache_variant(avf::object_nested);
  auto stream = cudf::test::get_default_stream();

  auto got = cudf::io::parquet::experimental::extract_variant_field(
    col, "$.species.nope", cudf::data_type{cudf::type_id::STRING}, std::nullopt, stream);

  cudf::test::strings_column_wrapper expected({"donotread"}, {false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(ExtractVariantFieldTest, NestedPathNonObjectIntermediate)
{
  // Dict = {a, b}; value = { a: INT32(5), b: "hi" }
  std::vector<uint8_t> const metab = {0x01, 0x02, 0x00, 0x01, 0x02, 'a', 'b'};
  std::vector<uint8_t> const valb  = {
    0x02, 0x02, 0x00, 0x01, 0x00, 0x05, 0x08, 0x14, 0x05, 0x00, 0x00, 0x00, 0x09, 'h', 'i'};

  auto col = wrap_single_variant(metab, valb);
  // Descending into "a" fails because it is a primitive, not an object.
  auto got =
    cudf::io::parquet::experimental::extract_variant_field(col,
                                                           "$.a.b",
                                                           cudf::data_type{cudf::type_id::INT32},
                                                           std::nullopt,
                                                           cudf::test::get_default_stream());

  cudf::test::fixed_width_column_wrapper<int32_t> expected({0}, {false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(ExtractVariantFieldTest, BareNameEqualsDollarPath)
{
  auto col    = make_xyz_three_row_variant();
  auto stream = cudf::test::get_default_stream();

  auto bare = cudf::io::parquet::experimental::get_variant_field(col, "x", std::nullopt, stream);
  auto dollar =
    cudf::io::parquet::experimental::get_variant_field(col, "$.x", std::nullopt, stream);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*bare, *dollar);
}

namespace {

// INT32 primitive blob: primitive int32 header + little-endian 4-byte payload.
inline std::vector<uint8_t> enc_int32(int32_t v)
{
  auto const u = static_cast<uint32_t>(v);
  return {make_variant_primitive(variant_primitive_type::INT32),
          static_cast<uint8_t>(u & 0xff),
          static_cast<uint8_t>((u >> 8) & 0xff),
          static_cast<uint8_t>((u >> 16) & 0xff),
          static_cast<uint8_t>((u >> 24) & 0xff)};
}

// Short-string primitive blob (single-byte header).
inline std::vector<uint8_t> enc_short_string(std::string_view s)
{
  CUDF_EXPECTS(s.size() < 64, "short-string length must fit in 6 bits of the single-byte header");
  std::vector<uint8_t> out{make_variant_short_string_header(s.size())};
  out.insert(out.end(), s.begin(), s.end());
  return out;
}

// Append `width` little-endian bytes of `bits` to `out`.
inline void append_le(std::vector<uint8_t>& out, uint64_t bits, int width)
{
  for (int i = 0; i < width; ++i) {
    out.push_back(static_cast<uint8_t>((bits >> (8 * i)) & 0xff));
  }
}

// Primitive value blobs (header + fixed payload) for every physical type the cast matrix exercises.
inline std::vector<uint8_t> enc_null()
{
  return {make_variant_primitive(variant_primitive_type::NULLVAL)};
}

inline std::vector<uint8_t> enc_bool(bool b)
{
  return {make_variant_primitive(b ? variant_primitive_type::BOOLEAN_TRUE
                                   : variant_primitive_type::BOOLEAN_FALSE)};
}

inline std::vector<uint8_t> enc_int8(int8_t v)
{
  return {make_variant_primitive(variant_primitive_type::INT8), static_cast<uint8_t>(v)};
}

inline std::vector<uint8_t> enc_int16(int16_t v)
{
  std::vector<uint8_t> out{make_variant_primitive(variant_primitive_type::INT16)};
  append_le(out, static_cast<uint16_t>(v), 2);
  return out;
}

inline std::vector<uint8_t> enc_int64(int64_t v)
{
  std::vector<uint8_t> out{make_variant_primitive(variant_primitive_type::INT64)};
  append_le(out, static_cast<uint64_t>(v), 8);
  return out;
}

inline std::vector<uint8_t> enc_float64(double v)
{
  std::vector<uint8_t> out{make_variant_primitive(variant_primitive_type::FLOAT64)};
  append_le(out, std::bit_cast<uint64_t>(v), 8);
  return out;
}

// Decimal primitive blobs: header + 1-byte scale + little-endian two's-complement unscaled integer.
inline std::vector<uint8_t> enc_decimal4(int32_t unscaled, uint8_t scale)
{
  std::vector<uint8_t> out{make_variant_primitive(variant_primitive_type::DECIMAL4), scale};
  append_le(out, static_cast<uint32_t>(unscaled), 4);
  return out;
}

inline std::vector<uint8_t> enc_decimal8(int64_t unscaled, uint8_t scale)
{
  std::vector<uint8_t> out{make_variant_primitive(variant_primitive_type::DECIMAL8), scale};
  append_le(out, static_cast<uint64_t>(unscaled), 8);
  return out;
}

inline std::vector<uint8_t> enc_decimal16(__int128_t unscaled, uint8_t scale)
{
  std::vector<uint8_t> out{make_variant_primitive(variant_primitive_type::DECIMAL16), scale};
  auto const bits = static_cast<__uint128_t>(unscaled);
  append_le(out, static_cast<uint64_t>(bits), 8);
  append_le(out, static_cast<uint64_t>(bits >> 64), 8);
  return out;
}

// Long-string primitive blob: header + 4-byte LE length + payload.
inline std::vector<uint8_t> enc_long_string(std::string_view s)
{
  std::vector<uint8_t> out{make_variant_primitive(variant_primitive_type::LONG_STRING)};
  append_le(out, s.size(), 4);
  out.insert(out.end(),
             reinterpret_cast<uint8_t const*>(s.begin()),
             reinterpret_cast<uint8_t const*>(s.end()));
  return out;
}

// Build a single-field object value wrapping `inner` under field id `fid`.
// field_off_size=1, field_id_size=1, is_large=false.
inline std::vector<uint8_t> build_single_field_object(uint8_t fid,
                                                      std::vector<uint8_t> const& inner)
{
  CUDF_EXPECTS(inner.size() < 256, "inner blob too large for 1-byte offset header");
  // Header, num_elements, field_id, offset 0, sentinel = inner.size().
  std::vector<uint8_t> out{
    make_variant_object_header(), 0x01, fid, 0x00, static_cast<uint8_t>(inner.size())};
  out.insert(out.end(), inner.begin(), inner.end());
  return out;
}

// Build a VARIANT object blob with `n_fields` fields, each holding a bare INT32 equal to its own
// field id.
inline std::vector<uint8_t> build_sequential_int32_object(int n_fields, bool descending_ids = false)
{
  CUDF_EXPECTS(n_fields <= 51, "n_fields too large for 1-byte offset header");
  auto const id_at = [&](int i) { return descending_ids ? (n_fields - 1 - i) : i; };
  std::vector<uint8_t> out{make_variant_object_header(), static_cast<uint8_t>(n_fields)};
  for (int i = 0; i < n_fields; ++i) {
    out.push_back(static_cast<uint8_t>(id_at(i)));
  }
  for (int i = 0; i <= n_fields; ++i) {
    out.push_back(static_cast<uint8_t>(i * 5));
  }
  for (int i = 0; i < n_fields; ++i) {
    auto const v = enc_int32(id_at(i));
    out.insert(out.end(), v.begin(), v.end());
  }
  return out;
}

// Lexicographically ordered dictionary of N zero-padded two-digit keys "k<NN>".
inline std::vector<std::string> make_numeric_keys(int n)
{
  std::vector<std::string> out;
  out.reserve(n);
  for (int i = 0; i < n; ++i) {
    out.push_back(std::format("k{:02}", i));
  }
  return out;
}

// Wrap per-row (metadata, value) byte vectors into a VARIANT struct column.  Built
// with make_lists_column + structs_column_wrapper directly so the helper stays
// self-contained within this test file for dynamic row counts.
inline cudf::test::structs_column_wrapper wrap_multi_row_variant(
  std::vector<std::vector<uint8_t>> const& meta_rows,
  std::vector<std::vector<uint8_t>> const& val_rows,
  std::vector<bool> const& validity = {})
{
  auto build_list = [](std::vector<std::vector<uint8_t>> const& rows) {
    auto const n = static_cast<cudf::size_type>(rows.size());
    std::vector<int32_t> offsets(n + 1, 0);
    std::vector<uint8_t> flat;
    for (cudf::size_type i = 0; i < n; ++i) {
      flat.insert(flat.end(), rows[i].begin(), rows[i].end());
      offsets[i + 1] = static_cast<int32_t>(flat.size());
    }
    auto offs =
      cudf::test::fixed_width_column_wrapper<int32_t>(offsets.begin(), offsets.end()).release();
    auto data = cudf::test::fixed_width_column_wrapper<uint8_t>(flat.begin(), flat.end()).release();
    return cudf::make_lists_column(n,
                                   std::move(offs),
                                   std::move(data),
                                   0,
                                   cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  };
  std::vector<std::unique_ptr<cudf::column>> children;
  children.emplace_back(build_list(meta_rows));
  children.emplace_back(build_list(val_rows));
  return cudf::test::structs_column_wrapper{std::move(children), validity};
}

// Build a V1 VARIANT metadata blob for the given ordered string dictionary.
// Uses 2-byte offsets when total string length exceeds 255 bytes; 1-byte otherwise.
// Header bits [7:6] = offset_size_minus_one; bit [4] = sorted-strings flag; bits [3:0] = version
// (1). `sorted` must only be set to true when `keys` is actually in ascending byte order, since
// the sorted-dictionary binary search assumes that invariant.
inline std::vector<uint8_t> build_metadata(std::vector<std::string> const& keys,
                                           bool sorted = false)
{
  constexpr uint8_t kVariantMetadataVersion   = 0x01;
  constexpr uint8_t kVariantMetadataSortedBit = 0x10;
  constexpr int kMetadataOffsetSizeShift      = 6;
  constexpr uint32_t kMaxSingleByteOffsetSum  = 255u;
  constexpr uint32_t kMaxSingleByteCount      = 255u;

  uint32_t total_key_bytes = 0;
  for (auto const& key : keys) {
    total_key_bytes += static_cast<uint32_t>(key.size());
  }

  // The dictionary size (keys.size()) is itself written using offset_size bytes, so it must also
  // be accounted for when choosing the offset width -- otherwise a large all-empty-string
  // dictionary (small total_key_bytes, but >255 entries) would have its entry count truncated.
  int const offset_size =
    (total_key_bytes > kMaxSingleByteOffsetSum || keys.size() > kMaxSingleByteCount) ? 2 : 1;
  std::vector<uint8_t> out{static_cast<uint8_t>(kVariantMetadataVersion |
                                                (sorted ? kVariantMetadataSortedBit : 0) |
                                                ((offset_size - 1) << kMetadataOffsetSizeShift))};

  auto write_little_endian_offset = [&](uint32_t value) {
    for (int byte_index = 0; byte_index < offset_size; ++byte_index) {
      out.push_back(static_cast<uint8_t>(value >> (8 * byte_index)));
    }
  };
  write_little_endian_offset(static_cast<uint32_t>(keys.size()));

  uint32_t running_offset = 0;
  write_little_endian_offset(0u);
  for (auto const& key : keys) {
    running_offset += static_cast<uint32_t>(key.size());
    write_little_endian_offset(running_offset);
  }

  for (auto const& key : keys) {
    out.insert(out.end(), key.begin(), key.end());
  }
  return out;
}

}  // namespace

TEST_F(ExtractVariantFieldTest, NestedPathMultiRowMixedNulls)
{
  // Row 0: { 1st: { foo-bar: INT32(1) } } -> path "$.1st.foo-bar" = 1.  Dictionary strings are
  // stored in non-lexicographic order ({"foo-bar", "1st"})
  auto const m0 = build_metadata({"foo-bar", "1st"});
  auto const v0 = build_single_field_object(
    /*fid=1st*/ 1, build_single_field_object(/*fid=foo-bar*/ 0, enc_int32(1)));
  // Row 1: { 1st: INT32(5) } -> non-object intermediate at "1st" -> null
  auto const m1 = build_metadata({"1st"});
  auto const v1 = build_single_field_object(/*fid=1st*/ 0, enc_int32(5));
  // Row 2: { q: INT32(7) } -> key "1st" missing from dict -> null
  auto const m2 = build_metadata({"q"});
  auto const v2 = build_single_field_object(/*fid=q*/ 0, enc_int32(7));

  cudf::test::lists_column_wrapper<uint8_t> meta{
    {m0.begin(), m0.end()}, {m1.begin(), m1.end()}, {m2.begin(), m2.end()}};
  cudf::test::lists_column_wrapper<uint8_t> val{
    {v0.begin(), v0.end()}, {v1.begin(), v1.end()}, {v2.begin(), v2.end()}};
  cudf::test::structs_column_wrapper col{{meta, val}};

  auto got =
    cudf::io::parquet::experimental::extract_variant_field(col,
                                                           "$.1st.foo-bar",
                                                           cudf::data_type{cudf::type_id::INT32},
                                                           std::nullopt,
                                                           cudf::test::get_default_stream());

  cudf::test::fixed_width_column_wrapper<int32_t> expected({1, 0, 0}, {true, false, false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(ExtractVariantFieldTest, NestedDecimalField)
{
  constexpr auto expected_scale = numeric::scale_type{-2};
  // Row 0: { price: DECIMAL8(123456, scale 3) } -> 123.456 -> 123.45 at scale -2 (truncated)
  auto const m0 = build_metadata({"price"});
  auto const v0 = build_single_field_object(/*fid=price*/ 0, enc_decimal8(123456, 3));
  // Row 1: { price: DECIMAL4(-5, scale 1) } -> -0.5
  auto const m1 = build_metadata({"price"});
  auto const v1 = build_single_field_object(/*fid=price*/ 0, enc_decimal4(-5, 1));
  // Row 2: { other: DECIMAL4(1, scale 0) } -> key "price" missing from dict -> null
  auto const m2 = build_metadata({"other"});
  auto const v2 = build_single_field_object(/*fid=other*/ 0, enc_decimal4(1, 0));

  auto col = wrap_multi_row_variant({m0, m1, m2}, {v0, v1, v2});

  auto got = cudf::io::parquet::experimental::extract_variant_field(
    col,
    "price",
    cudf::data_type{cudf::type_id::DECIMAL64, expected_scale},
    std::nullopt,
    cudf::test::get_default_stream());

  cudf::test::fixed_point_column_wrapper<int64_t> expected{
    {12345, -50, 0}, {true, true, false}, expected_scale};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(ExtractVariantFieldTest, EmptyPathRejected)
{
  auto col    = wrap_single_variant(build_metadata({}), enc_int32(1));
  auto stream = cudf::test::get_default_stream();
  EXPECT_THROW(static_cast<void>(
                 cudf::io::parquet::experimental::get_variant_field(col, "", std::nullopt, stream)),
               std::invalid_argument);
  EXPECT_THROW(static_cast<void>(cudf::io::parquet::experimental::get_variant_field(
                 col, "$", std::nullopt, stream)),
               std::invalid_argument);
  EXPECT_THROW(static_cast<void>(cudf::io::parquet::experimental::extract_variant_field(
                 col, "", cudf::data_type{cudf::type_id::INT32}, std::nullopt, stream)),
               std::invalid_argument);
}

TEST_F(ExtractVariantFieldTest, SyntaxErrors)
{
  auto col    = wrap_single_variant(build_metadata({}), enc_int32(1));
  auto stream = cudf::test::get_default_stream();
  // Object-key descent and array-index steps are supported; wildcards, quoted keys, negative
  // indices, out-of-range indices, and other malformed bracket forms must throw.
  for (auto const* bad : {"$..a",
                          "$.a[",
                          "$.a[]",
                          "$.",
                          "$['x']",
                          "$.a[*]",
                          "$.a[-1]",
                          "$.a[+1]",
                          "$.a[ 1]",
                          "$.a[01x]",
                          "$.a[1",
                          "$.a[99999999999999999999]"}) {
    EXPECT_THROW(static_cast<void>(cudf::io::parquet::experimental::get_variant_field(
                   col, bad, std::nullopt, stream)),
                 std::invalid_argument)
      << "path that should have thrown: " << bad;
  }
}

TEST_F(ExtractVariantFieldTest, ApacheArrayPrimitiveIndexing)
{
  // array_primitive encodes the int8 array [2, 1, 5, 9]; index into it via "[N]" steps.
  auto col       = make_apache_variant(avf::array_primitive);
  auto stream    = cudf::test::get_default_stream();
  auto const i8  = cudf::data_type{cudf::type_id::INT8};
  auto const get = [&](char const* path) {
    return cudf::io::parquet::experimental::extract_variant_field(
      col, path, i8, std::nullopt, stream);
  };

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*get("$[0]"),
                                 cudf::test::fixed_width_column_wrapper<int8_t>{int8_t{2}});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*get("$[2]"),
                                 cudf::test::fixed_width_column_wrapper<int8_t>{int8_t{5}});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*get("$[3]"),
                                 cudf::test::fixed_width_column_wrapper<int8_t>{int8_t{9}});

  // Leading zeros are allowed
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*get("$[00]"),
                                 cudf::test::fixed_width_column_wrapper<int8_t>{int8_t{2}});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*get("$[01]"),
                                 cudf::test::fixed_width_column_wrapper<int8_t>{int8_t{1}});

  // Out-of-bounds index resolves to null.
  cudf::test::fixed_width_column_wrapper<int8_t> const null_expected({0}, {false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*get("$[4]"), null_expected);

  // Exercise 2-, 3-, and 4-byte offsets with a four-byte element count.
  for (uint8_t offset_size = 2; offset_size <= 4; ++offset_size) {
    auto const value_header = static_cast<uint8_t>(0x04 | (offset_size - 1));
    std::vector<uint8_t> value{static_cast<uint8_t>(0x03 | (value_header << 2)), 1, 0, 0, 0};
    value.insert(value.end(), offset_size, 0);  // offsets[0]
    value.push_back(2);                         // offsets[1]
    value.insert(value.end(), offset_size - 1, 0);
    value.insert(value.end(), {0x0c, 42});  // INT8(42)

    auto wide_col = wrap_single_variant(build_metadata({}), value);
    auto got      = cudf::io::parquet::experimental::extract_variant_field(
      wide_col, "$[0]", i8, std::nullopt, stream);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got,
                                   cudf::test::fixed_width_column_wrapper<int8_t>{int8_t{42}});
  }
}

TEST_F(ExtractVariantFieldTest, ArrayIndexingTypeMismatchAndBounds)
{
  // array_primitive is the int8 array [2, 1, 5, 9]. An object-key step against an array, an
  // out-of-bounds index, and an index step against a non-array element all resolve to null.
  auto col      = make_apache_variant(avf::array_primitive);
  auto stream   = cudf::test::get_default_stream();
  auto const i8 = cudf::data_type{cudf::type_id::INT8};
  cudf::test::fixed_width_column_wrapper<int8_t> const null_expected({0}, {false});

  // Object-key descent into an array value: no such key -> null.
  auto key_on_array =
    cudf::io::parquet::experimental::extract_variant_field(col, "$.foo", i8, std::nullopt, stream);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*key_on_array, null_expected);

  // Index step against a primitive element (after first descending into it): non-array -> null.
  auto index_on_primitive = cudf::io::parquet::experimental::extract_variant_field(
    col, "$[0][0]", i8, std::nullopt, stream);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*index_on_primitive, null_expected);
}

TEST_F(ExtractVariantFieldTest, EmptyArrayIndexing)
{
  auto col      = make_apache_variant(avf::array_empty);
  auto stream   = cudf::test::get_default_stream();
  auto const i8 = cudf::data_type{cudf::type_id::INT8};
  cudf::test::fixed_width_column_wrapper<int8_t> const null_expected({0}, {false});

  for (auto const* path : {"$[0]", "$[1]"}) {
    SCOPED_TRACE(std::string{"path: "} + path);
    auto got =
      cudf::io::parquet::experimental::extract_variant_field(col, path, i8, std::nullopt, stream);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, null_expected);
  }

  // Truncated counts/tables, decreasing offsets, offsets beyond the values region, and an
  // element end that escapes the terminal offset all yield null.
  for (auto const& value : std::vector<std::vector<uint8_t>>{
         {0x13},
         {0x03, 0x01, 0x00},
         {0x03, 0x01, 0x02, 0x01, 0x0c, 42},
         {0x03, 0x01, 0x00, 0x03, 0x0c, 42},
         // 2-element array: offsets[0]=0, offsets[1]=5, terminal offsets[2]=1.
         // 5 physical value bytes are present (passes the old physical-extent check),
         // but the terminal offset declares only 1 value byte, so element 0's end (5)
         // escapes the declared boundary → malformed.
         {0x03, 0x02, 0x00, 0x05, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00},
         // 1-element array where offsets[0]=1 (must be 0 per spec).
         // offsets: [1, 2], values: [0x0c, 0x2a] (an int8 variant for 42).
         // terminal_off=2 <= values_extent=2 so the terminal check passes; the
         // nonzero first offset is caught by the new offsets[0]==0 guard.
         {0x03, 0x01, 0x01, 0x02, 0x0c, 0x2a}}) {
    auto malformed_col = wrap_single_variant(build_metadata({}), value);
    auto got           = cudf::io::parquet::experimental::extract_variant_field(
      malformed_col, "$[0]", i8, std::nullopt, stream);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, null_expected);
  }
}

TEST_F(ExtractVariantFieldTest, MixedObjectArrayTraversal)
{
  // array_nested encodes:
  //   [ {id:1, thing:{names:["Contrarian","Spider"]}},
  //     null,
  //     {id:2, names:["Apple","Ray",null], type:"if"} ]
  auto col    = make_apache_variant(avf::array_nested);
  auto stream = cudf::test::get_default_stream();

  auto const check_str = [&](char const* path, char const* expected) {
    SCOPED_TRACE(std::string{"path: "} + path);
    auto got = cudf::io::parquet::experimental::extract_variant_field(
      col, path, cudf::data_type{cudf::type_id::STRING}, std::nullopt, stream);
    cudf::test::strings_column_wrapper const expected_col({expected});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected_col);
  };
  auto const check_null = [&](char const* path) {
    SCOPED_TRACE(std::string{"path: "} + path);
    auto got = cudf::io::parquet::experimental::extract_variant_field(
      col, path, cudf::data_type{cudf::type_id::STRING}, std::nullopt, stream);
    cudf::test::strings_column_wrapper const null_col({""}, {false});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, null_col);
  };

  check_str("$[2].type", "if");
  check_str("$[0].thing.names[0]", "Contrarian");
  check_str("$[0].thing.names[1]", "Spider");
  check_str("$[2].names[0]", "Apple");
  check_str("$[2].names[1]", "Ray");

  check_null("$[1].id");        // element 1 is a JSON null
  check_null("$[0].name");      // element 0 has no "name" key (it has "thing")
  check_null("$[2].names[2]");  // third name is null
  check_null("$[2].names[3]");  // out-of-bounds array index
}

TEST_F(ExtractVariantFieldTest, LargeDictionaryAndObjectScan)
{
  // Dictionary keys are inserted in descending name order
  auto const ascending_keys = make_numeric_keys(50);
  std::vector<std::string> const keys(ascending_keys.rbegin(), ascending_keys.rend());
  auto const meta        = build_metadata(keys);
  auto const val         = build_sequential_int32_object(50, /*descending_ids=*/true);
  auto col               = wrap_single_variant(meta, val);
  auto stream            = cudf::test::get_default_stream();
  auto const int32_dtype = cudf::data_type{cudf::type_id::INT32};

  // First, middle, and last keys (by name) now decode to the last, middle, and first
  // dictionary/field ids respectively.
  auto first = cudf::io::parquet::experimental::extract_variant_field(
    col, "k00", int32_dtype, std::nullopt, stream);
  auto mid = cudf::io::parquet::experimental::extract_variant_field(
    col, "k24", int32_dtype, std::nullopt, stream);
  auto last = cudf::io::parquet::experimental::extract_variant_field(
    col, "k49", int32_dtype, std::nullopt, stream);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*first, cudf::test::fixed_width_column_wrapper<int32_t>{49});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*mid, cudf::test::fixed_width_column_wrapper<int32_t>{25});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*last, cudf::test::fixed_width_column_wrapper<int32_t>{0});
}

TEST_F(ExtractVariantFieldTest, LargeDictionary100FieldsExtractLast)
{
  // 100-key dictionary "k00"..."k99" totals 300 string bytes (> 255), so build_metadata must emit
  // 2-byte offsets. The value is a flat 100-field object where field 99 ("k99") holds INT32(99)
  // and all other fields hold BOOLEAN_TRUE (1 byte), keeping value offsets within 1-byte range
  // (99 * 1 + 5 = 104 bytes).
  auto const keys = make_numeric_keys(100);
  auto const meta = build_metadata(keys);

  constexpr int field_count = 100;
  constexpr int target_fid  = 99;
  auto const target_val     = enc_int32(target_fid);

  std::vector<uint8_t> val{make_variant_object_header(), static_cast<uint8_t>(field_count)};
  for (int fid = 0; fid < field_count; ++fid) {
    val.push_back(static_cast<uint8_t>(fid));
  }
  uint8_t field_offset = 0;
  for (int fid = 0; fid < field_count; ++fid) {
    val.push_back(field_offset);
    field_offset =
      static_cast<uint8_t>(field_offset + (fid == target_fid ? target_val.size() : 1u));
  }
  val.push_back(field_offset);
  for (int fid = 0; fid < field_count; ++fid) {
    if (fid == target_fid) {
      val.insert(val.end(), target_val.begin(), target_val.end());
    } else {
      val.push_back(make_variant_primitive(variant_primitive_type::BOOLEAN_TRUE));
    }
  }

  auto col = wrap_single_variant(meta, val);
  auto got =
    cudf::io::parquet::experimental::extract_variant_field(col,
                                                           "k99",
                                                           cudf::data_type{cudf::type_id::INT32},
                                                           std::nullopt,
                                                           cudf::test::get_default_stream());

  cudf::test::fixed_width_column_wrapper<int32_t> expected{int32_t{99}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(ExtractVariantFieldTest, SortedDictionaryBinarySearch)
{
  // 50-entry sorted dictionary ("k00".."k49"); the binary search must find a key beyond the
  // midpoint and correctly report a miss for a key that is present in the dictionary but has no
  // corresponding field id in the object (as opposed to a key absent from the dictionary
  // altogether).
  auto const keys = make_numeric_keys(50);
  auto const meta = build_metadata(keys);
  // Only 49 fields (ids 0..48); dictionary index 49 ("k49") has no matching field id.
  auto const val         = build_sequential_int32_object(49);
  auto col               = wrap_single_variant(meta, val);
  auto stream            = cudf::test::get_default_stream();
  auto const int32_dtype = cudf::data_type{cudf::type_id::INT32};

  auto hit = cudf::io::parquet::experimental::extract_variant_field(
    col, "k37", int32_dtype, std::nullopt, stream);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*hit, cudf::test::fixed_width_column_wrapper<int32_t>{37});

  auto miss = cudf::io::parquet::experimental::extract_variant_field(
    col, "k49", int32_dtype, std::nullopt, stream);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*miss,
                                 cudf::test::fixed_width_column_wrapper<int32_t>({0}, {false}));
}

TEST_F(ExtractVariantFieldTest, MetadataOffsetSizeThresholdBoundary)
{
  // Verifies build_metadata selects 1-byte offsets when total string bytes == 255 (still fits)
  // and 2-byte offsets when total == 256 (first value that overflows a uint8_t accumulator).
  auto stream                 = cudf::test::get_default_stream();
  auto const int32_dtype      = cudf::data_type{cudf::type_id::INT32};
  constexpr int32_t kExpected = 42;

  // Build a flat field_count-field object with 1-byte value offsets where field `target_fid`
  // holds INT32(kExpected) and all others hold BOOLEAN_TRUE.
  auto build_flat = [&](int field_count, int target_fid) {
    auto const payload = enc_int32(kExpected);
    std::vector<uint8_t> val{make_variant_object_header(), static_cast<uint8_t>(field_count)};
    for (int fid = 0; fid < field_count; ++fid) {
      val.push_back(static_cast<uint8_t>(fid));
    }
    uint8_t field_offset = 0;
    for (int fid = 0; fid < field_count; ++fid) {
      val.push_back(field_offset);
      field_offset = static_cast<uint8_t>(field_offset + (fid == target_fid ? payload.size() : 1u));
    }
    val.push_back(field_offset);
    for (int fid = 0; fid < field_count; ++fid) {
      if (fid == target_fid) {
        val.insert(val.end(), payload.begin(), payload.end());
      } else {
        val.push_back(make_variant_primitive(variant_primitive_type::BOOLEAN_TRUE));
      }
    }
    return val;
  };

  // Case 1: total == 255 (85 keys × 3 bytes). Stays at 1-byte offsets.
  // Extract the first key "k00" (field ID 0).
  {
    SCOPED_TRACE("total=255, 1-byte offsets");
    auto const keys = make_numeric_keys(85);
    auto col        = wrap_single_variant(build_metadata(keys), build_flat(85, /*target_fid=*/0));
    auto got        = cudf::io::parquet::experimental::extract_variant_field(
      col, "k00", int32_dtype, std::nullopt, stream);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got,
                                   cudf::test::fixed_width_column_wrapper<int32_t>{kExpected});
  }

  // Case 2: total == 256 (84 keys × 3 bytes + "long" at 4 bytes). Switches to 2-byte offsets.
  // "long" sorts after all "kXX" keys ('l' > 'k'), so it becomes field ID 84.
  {
    SCOPED_TRACE("total=256, 2-byte offsets");
    auto keys = make_numeric_keys(84);
    keys.emplace_back("long");
    auto col = wrap_single_variant(build_metadata(keys), build_flat(85, /*target_fid=*/84));
    auto got = cudf::io::parquet::experimental::extract_variant_field(
      col, "long", int32_dtype, std::nullopt, stream);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got,
                                   cudf::test::fixed_width_column_wrapper<int32_t>{kExpected});
  }
}

TEST_F(ExtractVariantFieldTest, MetadataOffsetSizeEntryCountBoundary)
{
  // Verifies build_metadata selects 2-byte offsets once the *entry count* crosses 255, even when
  // total_key_bytes stays tiny -- the dictionary size (keys.size()) is itself written using
  // offset_size bytes, so a 256-entry dictionary of mostly-empty keys must not have its count
  // truncated by staying at 1-byte offsets.
  auto stream                 = cudf::test::get_default_stream();
  auto const int32_dtype      = cudf::data_type{cudf::type_id::INT32};
  constexpr int32_t kExpected = 42;

  // Dictionary of `entry_count` keys, all empty except the last, which is "target" at field id
  // `entry_count - 1`. The value object references only that single field, so field_count / field
  // ids stay within the 1-byte encoding used by make_variant_object_header() regardless of
  // dictionary size.
  auto const test_entry_count = [&](int entry_count, int expected_offset_size) {
    std::vector<std::string> keys(entry_count - 1, std::string{});
    keys.emplace_back("target");
    auto const meta = build_metadata(keys);
    // Header bits [7:6] encode offset_size_minus_one; verify build_metadata actually picked the
    // offset width this test case is exercising, rather than relying solely on successful
    // extraction to imply it.
    int const actual_offset_size = ((meta[0] >> 6) & 0x03) + 1;
    EXPECT_EQ(actual_offset_size, expected_offset_size);

    auto const val =
      build_single_field_object(static_cast<uint8_t>(entry_count - 1), enc_int32(kExpected));
    auto col = wrap_single_variant(meta, val);
    auto got = cudf::io::parquet::experimental::extract_variant_field(
      col, "target", int32_dtype, std::nullopt, stream);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got,
                                   cudf::test::fixed_width_column_wrapper<int32_t>{kExpected});
  };

  {
    SCOPED_TRACE("count=255, 1-byte offsets");
    test_entry_count(255, /*expected_offset_size=*/1);
  }
  {
    SCOPED_TRACE("count=256, 2-byte offsets");
    test_entry_count(256, /*expected_offset_size=*/2);
  }
}

TEST_F(ExtractVariantFieldTest, MalformedVariantDataYieldsNull)
{
  // The column shape is a valid STRUCT<list<uint8>, list<uint8>>, but the VARIANT bytes are
  // internally inconsistent. Each such row must resolve to a null result rather than throwing or
  // reading out of bounds.
  auto stream            = cudf::test::get_default_stream();
  auto const int32_dtype = cudf::data_type{cudf::type_id::INT32};

  struct data_case {
    std::string label;
    std::vector<uint8_t> meta;
    std::vector<uint8_t> val;
  };
  auto const valid_object = build_single_field_object(/*fid=*/0, enc_int32(1));
  std::vector<data_case> const cases{
    // Metadata claims 5 dictionary entries but carries no offset/string bytes for them.
    {"metadata dictionary size overruns the buffer", {0x01, 0x05}, valid_object},
    // Single-key dict whose trailing offset (0xFF) points far past the string payload.
    {"metadata offset points past the string payload", {0x01, 0x01, 0x00, 0xFF, 'x'}, valid_object},
    // Object header declares 255 fields but carries no field-id/offset bytes.
    {"object declares more fields than the value buffer holds",
     build_metadata({"x"}),
     {make_variant_object_header(), 0xFF}},
    // Two-key dict: offsets[0]=0, offsets[1]=1 ("x" is key 0), terminal offsets[2]=0.
    // 2 physical string bytes are present so the old per-entry check passes (1 <= 2),
    // but the terminal offset declares the string region as 0 bytes.  The key "x"
    // matches at i=0 before the terminal is consulted → must be malformed.
    {"metadata terminal offset below first key's declared end",
     {0x01, 0x02, 0x00, 0x01, 0x00, 'x', 'y'},
     build_single_field_object(0, enc_int32(42))},
    // Single-key dict where offsets[0] != 0. The Parquet VARIANT spec requires offsets[0] == 0;
    // a non-zero first offset makes the string region ill-defined.
    // Layout: num_entries=1, offsets[0]=1 (invalid), offsets[1]=2, string bytes "x".
    {"metadata first offset non-zero", {0x01, 0x01, 0x01, 0x02, 'x'}, valid_object},
  };

  for (auto const& c : cases) {
    SCOPED_TRACE(c.label);
    auto col = wrap_single_variant(c.meta, c.val);
    auto got = cudf::io::parquet::experimental::extract_variant_field(
      col, "x", int32_dtype, std::nullopt, stream);
    ASSERT_EQ(got->size(), 1);
    EXPECT_EQ(got->null_count(), 1);
  }
}

TEST_F(ExtractVariantFieldTest, ObjectFieldIdBeyondDictionarySizeIsRejected)
{
  auto const meta = build_metadata({"x"});

  // Object header: field_id_size = 4 bytes, field_offset_size = 1 byte, is_large = false.
  auto const object_header = make_variant_header(variant_basic_type::OBJECT, 0x0C);
  auto const payload       = enc_int32(1);
  std::vector<uint8_t> val{object_header, 0x01};  // num_elements = 1
  constexpr uint32_t huge_fid = 0x7FFFFFFFu;      // INT32_MAX: in-range for size_type, out of
                                                  // range for the 1-entry dictionary.
  for (int i = 0; i < 4; ++i) {
    val.push_back(static_cast<uint8_t>((huge_fid >> (8 * i)) & 0xFF));
  }
  val.push_back(0x00);                                  // offsets[0]
  val.push_back(static_cast<uint8_t>(payload.size()));  // offsets[1] (sentinel)
  val.insert(val.end(), payload.begin(), payload.end());

  auto col    = wrap_single_variant(meta, val);
  auto stream = cudf::test::get_default_stream();
  auto status = make_status_buffer(cudf::column_view{col}.size());
  auto got    = cudf::io::parquet::experimental::extract_variant_field(
    col, "x", cudf::data_type{cudf::type_id::INT32}, status->mutable_view(), stream);

  // Check the specific rejection reason (malformed, from the out-of-range field id), not just
  // that the row happens to be null -- a null row alone wouldn't distinguish this from any other
  // null-producing failure.
  expect_status_values(*status, {ST_MALFORMED});
  ASSERT_EQ(got->size(), 1);
  EXPECT_EQ(got->null_count(), 1);
}

TEST_F(ExtractVariantFieldTest, NullsAtDifferentDepths)
{
  std::vector<std::string> const dict = {"a", "b", "c", "d"};  // fids: a=0,b=1,c=2,d=3
  auto const meta                     = build_metadata(dict);

  // Shape 0: intact — {a:{b:{c:{d:"leaf"}}}}
  auto const s0_d    = enc_short_string("leaf");
  auto const s0_cd   = build_single_field_object(/*fid=d*/ 3, s0_d);
  auto const s0_bc   = build_single_field_object(/*fid=c*/ 2, s0_cd);
  auto const s0_ab   = build_single_field_object(/*fid=b*/ 1, s0_bc);
  auto const s0_root = build_single_field_object(/*fid=a*/ 0, s0_ab);

  // Shape 1: missing key at depth 1 — root has "b" but no "a".
  auto const s1_b    = enc_int32(0);
  auto const s1_root = build_single_field_object(/*fid=b*/ 1, s1_b);

  // Shape 2: kind mismatch at depth 3 — {a:{b:INT32(7)}} so descending into "c" fails.
  auto const s2_bval = enc_int32(7);
  auto const s2_ab   = build_single_field_object(/*fid=b*/ 1, s2_bval);
  auto const s2_root = build_single_field_object(/*fid=a*/ 0, s2_ab);

  // Shape 3: missing key at depth 4 — {a:{b:{c:INT32(9)}}} so the final ".d" misses.
  auto const s3_cval = enc_int32(9);
  auto const s3_bc   = build_single_field_object(/*fid=c*/ 2, s3_cval);
  auto const s3_ab   = build_single_field_object(/*fid=b*/ 1, s3_bc);
  auto const s3_root = build_single_field_object(/*fid=a*/ 0, s3_ab);

  std::vector<std::vector<uint8_t> const*> const shapes{&s0_root, &s1_root, &s2_root, &s3_root};

  constexpr int num_rows = 128;
  std::vector<std::vector<uint8_t>> meta_rows(num_rows, meta);
  std::vector<std::vector<uint8_t>> val_rows(num_rows);
  std::vector<char const*> exp_strs(num_rows);
  std::vector<bool> exp_valid(num_rows);
  for (int i = 0; i < num_rows; ++i) {
    int const shape = i % 4;
    val_rows[i]     = *shapes[shape];
    exp_strs[i]     = (shape == 0) ? "leaf" : "";
    exp_valid[i]    = (shape == 0);
  }

  auto col = wrap_multi_row_variant(meta_rows, val_rows);

  auto got =
    cudf::io::parquet::experimental::extract_variant_field(col,
                                                           "$.a.b.c.d",
                                                           cudf::data_type{cudf::type_id::STRING},
                                                           std::nullopt,
                                                           cudf::test::get_default_stream());

  cudf::test::strings_column_wrapper expected(exp_strs.begin(), exp_strs.end(), exp_valid.begin());
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*got, expected);
}

TEST_F(ExtractVariantFieldTest, EmptyInput)
{
  auto const stream  = cudf::test::get_default_stream();
  auto const variant = cudf::empty_like(make_xyz_three_row_variant());

  auto got = cudf::io::parquet::experimental::extract_variant_field(
    *variant, "x", cudf::data_type{cudf::type_id::INT32}, std::nullopt, stream);
  EXPECT_EQ(got->type().id(), cudf::type_id::INT32);
  EXPECT_EQ(got->size(), 0);
  EXPECT_EQ(got->null_count(), 0);
}

struct GetVariantFieldTest : public cudf::test::BaseFixture {};

TEST_F(GetVariantFieldTest, ApacheObjectPrimitive)
{
  auto col    = make_apache_variant(avf::object_primitive);
  auto stream = cudf::test::get_default_stream();

  auto got =
    cudf::io::parquet::experimental::get_variant_field(col, "int_field", std::nullopt, stream);

  EXPECT_EQ(got->type().id(), cudf::type_id::LIST);
  EXPECT_EQ(got->size(), 1);
  EXPECT_EQ(cudf::lists_column_view{got->view()}.child().type().id(), cudf::type_id::UINT8);

  auto casted = cudf::io::parquet::experimental::cast_variant(
    got->view(), cudf::data_type{cudf::type_id::INT8}, std::nullopt, stream);
  cudf::test::fixed_width_column_wrapper<int8_t> expected{int8_t{1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*casted, expected);
}

TEST_F(GetVariantFieldTest, ApacheObjectPrimitiveMissingKeyAllNull)
{
  auto col = make_apache_variant(avf::object_primitive);
  auto got = cudf::io::parquet::experimental::get_variant_field(
    col, "no_such_field", std::nullopt, cudf::test::get_default_stream());

  EXPECT_EQ(got->type().id(), cudf::type_id::LIST);
  EXPECT_EQ(got->size(), 1);
  EXPECT_EQ(got->null_count(), 1);
}

TEST_F(GetVariantFieldTest, GetAndCastMatchesExtract)
{
  auto col    = make_xyz_three_row_variant();
  auto stream = cudf::test::get_default_stream();

  auto extract_x = cudf::io::parquet::experimental::extract_variant_field(
    col, "x", cudf::data_type{cudf::type_id::INT32}, std::nullopt, stream);

  auto intermediate =
    cudf::io::parquet::experimental::get_variant_field(col, "x", std::nullopt, stream);
  auto two_step_x = cudf::io::parquet::experimental::cast_variant(
    intermediate->view(), cudf::data_type{cudf::type_id::INT32}, std::nullopt, stream);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*extract_x, *two_step_x);
}

TEST_F(GetVariantFieldTest, EmptyInput)
{
  auto const stream  = cudf::test::get_default_stream();
  auto const variant = cudf::empty_like(make_xyz_three_row_variant());

  auto got =
    cudf::io::parquet::experimental::get_variant_field(*variant, "x", std::nullopt, stream);
  EXPECT_EQ(got->type().id(), cudf::type_id::LIST);
  EXPECT_EQ(got->size(), 0);
  EXPECT_EQ(got->null_count(), 0);
  EXPECT_EQ(cudf::lists_column_view{got->view()}.child().type().id(), cudf::type_id::UINT8);
}

namespace {

// One status buffer per path, kept alongside the views handed to the batched APIs
struct status_buffers {
  std::vector<std::unique_ptr<cudf::column>> columns;
  std::vector<cudf::mutable_column_view> views;

  status_buffers(std::size_t num_paths, cudf::size_type num_rows)
  {
    columns.reserve(num_paths);
    views.reserve(num_paths);
    for (std::size_t path_idx = 0; path_idx < num_paths; ++path_idx) {
      columns.push_back(make_status_buffer(num_rows));
      views.push_back(columns.back()->mutable_view());
    }
  }
};

// Checks each path's status column against its expected values, naming the path on a mismatch
void expect_path_statuses(std::span<std::string_view const> paths,
                          status_buffers const& status,
                          std::vector<std::vector<uint8_t>> const& expected)
{
  ASSERT_EQ(status.columns.size(), expected.size());
  for (std::size_t path_idx = 0; path_idx < expected.size(); ++path_idx) {
    SCOPED_TRACE("path: " + std::string{paths[path_idx]});
    expect_status_values(*status.columns[path_idx], expected[path_idx]);
  }
}

// Runs `check` with the walk's group size chosen by libcudf, then forced to each size the walk has
// (LIBCUDF_VARIANT_LOCATE_GROUP_SIZE), since the choice depends on the paths and the row sizes and
// every size must give the same results
template <typename Check>
void for_each_walk_group_size(Check&& check)
{
  constexpr auto env_name = "LIBCUDF_VARIANT_LOCATE_GROUP_SIZE";
  for (auto const size : {0, 1, 2, 4, 8}) {
    SCOPED_TRACE(size == 0 ? std::string{"walk group size: chosen"}
                           : std::format("walk group size: {}", size));
    if (size == 0) {
      unsetenv(env_name);
    } else {
      setenv(env_name, std::to_string(size).c_str(), 1);
    }
    check();
  }
  unsetenv(env_name);
}

// The batched APIs must agree with the single-path API applied to each path in turn, which is what
// most of the tests below check: the single-path behavior is the specification. Both the values and
// the per-row statuses are compared, since the batched walk derives a status for a whole subtree
// from its prefix rather than resolving each path on its own. The batched walk runs with every
// group size
void expect_matches_looped_get(cudf::column_view const& variant,
                               std::vector<std::string> const& paths)
{
  auto const stream = cudf::test::get_default_stream();
  std::vector<std::string_view> const path_views(paths.begin(), paths.end());

  std::vector<std::unique_ptr<cudf::column>> expected_statuses;
  std::vector<std::unique_ptr<cudf::column>> expected;
  for (auto const& path : paths) {
    expected_statuses.push_back(make_status_buffer(variant.size()));
    expected.push_back(cudf::io::parquet::experimental::get_variant_field(
      variant, path, expected_statuses.back()->mutable_view(), stream));
  }

  for_each_walk_group_size([&] {
    status_buffers status{paths.size(), variant.size()};
    auto const got = cudf::io::parquet::experimental::get_variant_fields(
      variant, path_views, status.views, stream);
    ASSERT_EQ(got->num_columns(), static_cast<cudf::size_type>(paths.size()));

    for (std::size_t path_idx = 0; path_idx < paths.size(); ++path_idx) {
      SCOPED_TRACE(std::string{"path: "} + paths[path_idx]);
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(got->get_column(static_cast<cudf::size_type>(path_idx)),
                                     *expected[path_idx]);
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(*status.columns[path_idx], *expected_statuses[path_idx]);
    }
  });
}

}  // namespace

struct GetVariantFieldsTest : public cudf::test::BaseFixture {};

TEST_F(GetVariantFieldsTest, DuplicateAndPrefixPaths)
{
  // "$.observation" is both a requested output and the prefix of another path, and appears twice
  auto const col = make_apache_variant(avf::object_nested);
  expect_matches_looped_get(
    col, {"$.observation", "$.observation.time", "$.observation", "$.observation.value"});
}

TEST_F(GetVariantFieldsTest, TrieTooLargeForSharedMemory)
{
  // Thousands of key children of one object, many more than a walking group has lanes, so they are
  // resolved in many rounds. The fields that resolve sit at both ends, so the output mapping is
  // checked across the whole of the larger arrays
  auto paths = std::vector<std::string>{"x", "y", "z"};
  for (int i = 0; i < 4000; ++i) {
    paths.push_back(std::format("$.field_{}", i));
  }
  paths.push_back("$.y");
  expect_matches_looped_get(make_xyz_three_row_variant(), paths);
}

TEST_F(GetVariantFieldsTest, WideAndDeepTrieUsesGlobalScratch)
{
  // Global scratch over a tree whose nodes mostly resolve: a 45-level nest of single-field objects,
  // where each level is both a requested output and the parent of a sibling path that misses. That
  // is too many parents for the located values to fit in shared memory, and each level has to find
  // its own parent, which the chain in LargeMixedInputUsesGlobalScratch cannot check because none
  // of it resolves
  constexpr int depth = 45;
  auto const keys     = make_numeric_keys(depth + 1);
  auto value          = enc_int32(7);
  for (int level = depth - 1; level >= 0; --level) {
    value = build_single_field_object(/*fid=*/static_cast<uint8_t>(level), value);
  }
  auto const col = wrap_single_variant(build_metadata(keys, /*sorted=*/true), value);

  // The last key is in the dictionary but in no object, so the sibling paths fail at their own
  // step rather than inheriting a failed prefix
  auto const missing_key = std::format(".k{:02}", depth);
  std::vector<std::string> paths;
  std::string prefix = "$";
  for (int level = 0; level < depth; ++level) {
    prefix += std::format(".k{:02}", level);
    paths.push_back(prefix);
    paths.push_back(prefix + missing_key);
  }
  expect_matches_looped_get(col, paths);
}

namespace {

// Kinds of rows in the large mixed input: a null row, an empty value blob, `{k00: row}`, and
// `{k00: row, k01: {k02: -row}}`
enum class row_kind { NULL_ROW, EMPTY_ROW, ONE_KEY, TWO_KEYS };

[[nodiscard]] row_kind kind_of(cudf::size_type row)
{
  constexpr std::array kinds{row_kind::NULL_ROW,
                             row_kind::EMPTY_ROW,
                             row_kind::ONE_KEY,
                             row_kind::TWO_KEYS,
                             row_kind::TWO_KEYS};
  return kinds[row % kinds.size()];
}

// Checks the batched outputs against values derived on the host, over enough rows that the walk,
// the valid-row count and the fused copy all span many blocks and bitmask words. The row count is
// not a multiple of 32, and it exceeds both one counting block's share of a mask and the thread
// count of the capped global-scratch grid. Every path in `chain` extends `$.k01.k02`, which holds
// an INT32, so none of them resolves. The paths are listed out of tree order, so outputs are not
// in edge order
void expect_large_mixed_input(std::vector<std::string> const& chain)
{
  constexpr cudf::size_type num_rows = 100'003;
  auto const stream                  = cudf::test::get_default_stream();

  auto const meta = build_metadata(make_numeric_keys(4), /*sorted=*/true);
  std::vector<std::vector<uint8_t>> val_rows(num_rows);
  std::vector<bool> row_valid(num_rows, true);
  for (cudf::size_type row = 0; row < num_rows; ++row) {
    auto const k00 = enc_int32(row);
    switch (kind_of(row)) {
      case row_kind::NULL_ROW: row_valid[row] = false; break;
      case row_kind::EMPTY_ROW: break;
      case row_kind::ONE_KEY: val_rows[row] = build_single_field_object(/*fid=*/0, k00); break;
      case row_kind::TWO_KEYS: {
        auto const k01 = build_single_field_object(/*fid=*/2, enc_int32(-row));
        auto& out      = val_rows[row];
        out            = {make_variant_object_header(),
                          0x02,
                          0x00,
                          0x01,
                          0x00,
                          static_cast<uint8_t>(k00.size()),
                          static_cast<uint8_t>(k00.size() + k01.size())};
        out.insert(out.end(), k00.begin(), k00.end());
        out.insert(out.end(), k01.begin(), k01.end());
      }
    }
  }
  auto const col =
    wrap_multi_row_variant(std::vector<std::vector<uint8_t>>(num_rows, meta), val_rows, row_valid);

  constexpr std::size_t k02_path = 1;
  constexpr std::size_t k00_path = 2;
  std::vector<std::string> paths{"$.k01.k03", "$.k01.k02", "k00"};
  paths.insert(paths.end(), chain.begin(), chain.end());

  // The value `path_idx` locates in a row of `kind`, if any
  auto const expected_value =
    [](std::size_t path_idx, row_kind kind, cudf::size_type row) -> std::optional<int32_t> {
    if (path_idx == k00_path && (kind == row_kind::ONE_KEY || kind == row_kind::TWO_KEYS)) {
      return row;
    }
    if (path_idx == k02_path && kind == row_kind::TWO_KEYS) { return -row; }
    return std::nullopt;
  };
  std::vector<std::string_view> const path_views(paths.begin(), paths.end());
  for_each_walk_group_size([&] {
    status_buffers status{paths.size(), num_rows};
    auto const got =
      cudf::io::parquet::experimental::get_variant_fields(col, path_views, status.views, stream);

    for (std::size_t path_idx = 0; path_idx < paths.size(); ++path_idx) {
      SCOPED_TRACE(std::string{"path: "} + paths[path_idx]);
      std::vector<int32_t> values(num_rows);
      std::vector<bool> valid(num_rows);
      std::vector<uint8_t> statuses(num_rows);
      for (cudf::size_type row = 0; row < num_rows; ++row) {
        auto const kind  = kind_of(row);
        auto const value = expected_value(path_idx, kind, row);
        values[row]      = value.value_or(0);
        valid[row]       = value.has_value();
        switch (kind) {
          case row_kind::NULL_ROW: statuses[row] = ST_ROW_NULL; break;
          case row_kind::EMPTY_ROW: statuses[row] = ST_MALFORMED; break;
          default: statuses[row] = value.has_value() ? ST_SUCCESS : ST_MISSING;
        }
      }
      auto const got_column = got->get_column(static_cast<cudf::size_type>(path_idx)).view();
      EXPECT_EQ(got_column.null_count(), std::count(valid.begin(), valid.end(), false));
      auto const casted = cudf::io::parquet::experimental::cast_variant(
        got_column, cudf::data_type{cudf::type_id::INT32}, std::nullopt, stream);
      cudf::test::fixed_width_column_wrapper<int32_t> const expected(
        values.begin(), values.end(), valid.begin());
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(*casted, expected);
      expect_status_values(*status.columns[path_idx], statuses);
    }
  });
}

}  // namespace

TEST_F(GetVariantFieldsTest, LargeMixedInput) { expect_large_mixed_input({}); }

TEST_F(GetVariantFieldsTest, LargeMixedInputUsesGlobalScratch)
{
  // A chain of too many parents for their located values to fit in shared memory, so the walk
  // runs on the capped global-scratch grid
  std::vector<std::string> chain{"$.k01.k02.s0"};
  for (int i = 1; i < 50; ++i) {
    chain.push_back(std::format("{}.s{}", chain.back(), i));
  }
  expect_large_mixed_input(chain);
}

TEST_F(GetVariantFieldsTest, NoPathsYieldsNoColumns)
{
  auto const col = make_xyz_three_row_variant();
  auto const got = cudf::io::parquet::experimental::get_variant_fields(
    col, std::vector<std::string_view>{}, {}, cudf::test::get_default_stream());
  EXPECT_EQ(got->num_columns(), 0);
}

TEST_F(GetVariantFieldsTest, EmptyInput)
{
  auto const stream  = cudf::test::get_default_stream();
  auto const variant = cudf::empty_like(make_xyz_three_row_variant());

  std::vector<std::string_view> const paths{"x", "$.y.z"};
  auto const got = cudf::io::parquet::experimental::get_variant_fields(*variant, paths, {}, stream);

  ASSERT_EQ(got->num_columns(), 2);
  for (auto const& column : got->view()) {
    EXPECT_EQ(column.type().id(), cudf::type_id::LIST);
    EXPECT_EQ(column.size(), 0);
    EXPECT_EQ(cudf::lists_column_view{column}.child().type().id(), cudf::type_id::UINT8);
  }

  status_buffers status{paths.size(), variant->size()};
  auto const with_status =
    cudf::io::parquet::experimental::get_variant_fields(*variant, paths, status.views, stream);
  ASSERT_EQ(with_status->num_columns(), 2);
  for (auto const& column : status.columns) {
    EXPECT_EQ(column->size(), 0);
  }
}

TEST_F(GetVariantFieldsTest, MalformedPathThrows)
{
  auto const col = make_xyz_three_row_variant();
  auto const bad = std::vector<std::string_view>{"x", "$.a[", "y"};
  EXPECT_THROW(static_cast<void>(cudf::io::parquet::experimental::get_variant_fields(
                 col, bad, {}, cudf::test::get_default_stream())),
               std::invalid_argument);
}

struct ExtractVariantFieldsTest : public cudf::test::BaseFixture {};

TEST_F(ExtractVariantFieldsTest, SharedPrefixesTypedValues)
{
  auto const col = make_apache_variant(avf::object_nested);
  std::vector<std::string_view> const paths{"$.observation.location",
                                            "$.observation.value.temperature",
                                            "$.species.population",
                                            "$.species.nope"};
  std::vector<cudf::data_type> const types{cudf::data_type{cudf::type_id::STRING},
                                           cudf::data_type{cudf::type_id::INT8},
                                           cudf::data_type{cudf::type_id::INT16},
                                           cudf::data_type{cudf::type_id::STRING}};

  auto const got = cudf::io::parquet::experimental::extract_variant_fields(
    col, paths, types, {}, cudf::test::get_default_stream());

  ASSERT_EQ(got->num_columns(), 4);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(got->get_column(0),
                                 cudf::test::strings_column_wrapper({"In the Volcano"}));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(got->get_column(1),
                                 cudf::test::fixed_width_column_wrapper<int8_t>{int8_t{123}});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(got->get_column(2),
                                 cudf::test::fixed_width_column_wrapper<int16_t>{int16_t{6789}});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(got->get_column(3),
                                 cudf::test::strings_column_wrapper({"donotread"}, {false}));
}

TEST_F(ExtractVariantFieldsTest, InvalidDesiredTypesThrow)
{
  auto const col = make_xyz_three_row_variant();
  std::vector<std::string_view> const paths{"x", "y"};
  auto const extract = [&](std::vector<cudf::data_type> const& types) {
    return cudf::io::parquet::experimental::extract_variant_fields(
      col, paths, types, {}, cudf::test::get_default_stream());
  };

  EXPECT_THROW(static_cast<void>(extract({cudf::data_type{cudf::type_id::INT32}})),
               std::invalid_argument);
  // Only the last path's type is unsupported
  EXPECT_THROW(static_cast<void>(extract({cudf::data_type{cudf::type_id::INT32},
                                          cudf::data_type{cudf::type_id::TIMESTAMP_DAYS}})),
               std::invalid_argument);
}

template <typename T, std::size_t M, std::size_t V>
std::unique_ptr<cudf::column> cast_apache_primitive(avf::fixture<M, V> const& fixture)
{
  auto const stream = cudf::test::get_default_stream();
  auto col          = make_apache_variant(fixture);
  auto const value  = cudf::structs_column_view{col}.get_sliced_child(1, stream);
  return cudf::io::parquet::experimental::cast_variant(
    value, cudf::data_type{cudf::type_to_id<T>()}, std::nullopt, stream);
}

struct CastVariantTest : public cudf::test::BaseFixture {};

TEST_F(CastVariantTest, ApachePrimitiveInts)
{
  {
    auto got = cast_apache_primitive<int8_t>(avf::primitive_int8);
    cudf::test::fixed_width_column_wrapper<int8_t> expected{int8_t{42}};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
  }
  {
    auto got = cast_apache_primitive<int16_t>(avf::primitive_int16);
    cudf::test::fixed_width_column_wrapper<int16_t> expected{int16_t{1234}};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
  }
  {
    auto got = cast_apache_primitive<int32_t>(avf::primitive_int32);
    cudf::test::fixed_width_column_wrapper<int32_t> expected{int32_t{123456}};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
  }
  {
    auto got = cast_apache_primitive<int64_t>(avf::primitive_int64);
    cudf::test::fixed_width_column_wrapper<int64_t> expected{int64_t{1234567890123456789LL}};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
  }
}

TEST_F(CastVariantTest, ApachePrimitiveFloats)
{
  auto stream     = cudf::test::get_default_stream();
  auto const cast = [&](auto const& fixture, auto expected_val) {
    using T          = decltype(expected_val);
    auto col         = make_apache_variant(fixture);
    auto const value = cudf::structs_column_view{col}.get_sliced_child(1, stream);
    auto got         = cudf::io::parquet::experimental::cast_variant(
      value, cudf::data_type{cudf::type_to_id<T>()}, std::nullopt, stream);
    cudf::test::fixed_width_column_wrapper<T> expected{expected_val};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
  };

  cast(avf::primitive_float, float{1234567936.0f});
  cast(avf::primitive_double, double{1234567890.1234});
}

TEST_F(CastVariantTest, ApachePrimitiveTimestamps)
{
  using us          = cudf::timestamp_us;
  using ns          = cudf::timestamp_ns;
  auto const expect = [](auto got, auto expected) {
    cudf::test::fixed_width_column_wrapper<decltype(expected)> col{expected};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, col);
  };
  // The timezone-adjusted and NTZ encodings both decode into the timestamp of the same unit.
  expect(cast_apache_primitive<us>(avf::primitive_timestamp), us{us::duration{0x000632E7DD9752E0}});
  expect(cast_apache_primitive<us>(avf::primitive_timestampntz),
         us{us::duration{0x000632E48348C2E0}});
  expect(cast_apache_primitive<ns>(avf::primitive_timestamp_nanos),
         ns{ns::duration{0x1805AFB76C3A4115}});
  expect(cast_apache_primitive<ns>(avf::primitive_timestampntz_nanos),
         ns{ns::duration{0x1805AFB76C3A4115}});
  // No unit conversion: a mismatched unit or a plain int64 yields null with TYPE_MISMATCH.
  auto const expect_mismatch = [](cudf::type_id target, auto const& fixture) {
    auto const stream = cudf::test::get_default_stream();
    auto col          = make_apache_variant(fixture);
    auto const value  = cudf::structs_column_view{col}.get_sliced_child(1, stream);
    auto status       = make_status_buffer(value.size());
    auto got          = cudf::io::parquet::experimental::cast_variant(
      value, cudf::data_type{target}, status->mutable_view(), stream);
    EXPECT_EQ(got->null_count(), 1);
    expect_status_values(*status, {ST_MISMATCH});
  };
  expect_mismatch(cudf::type_id::TIMESTAMP_NANOSECONDS, avf::primitive_timestamp);
  expect_mismatch(cudf::type_id::TIMESTAMP_MICROSECONDS, avf::primitive_timestamp_nanos);
  expect_mismatch(cudf::type_id::TIMESTAMP_MICROSECONDS, avf::primitive_int64);
}

TEST_F(CastVariantTest, ApachePrimitiveBooleans)
{
  auto stream     = cudf::test::get_default_stream();
  auto const cast = [&](auto const& fixture, bool expected_val) {
    auto col         = make_apache_variant(fixture);
    auto const value = cudf::structs_column_view{col}.get_sliced_child(1, stream);
    auto got         = cudf::io::parquet::experimental::cast_variant(
      value, cudf::data_type{cudf::type_id::BOOL8}, std::nullopt, stream);
    cudf::test::fixed_width_column_wrapper<bool> expected{expected_val};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
  };

  cast(avf::primitive_boolean_true, true);
  cast(avf::primitive_boolean_false, false);

  // Null variant value must cast to a null BOOL8, not false.
  {
    auto col         = make_apache_variant(avf::primitive_null);
    auto const value = cudf::structs_column_view{col}.get_sliced_child(1, stream);
    auto got         = cudf::io::parquet::experimental::cast_variant(
      value, cudf::data_type{cudf::type_id::BOOL8}, std::nullopt, stream);
    cudf::test::fixed_width_column_wrapper<bool> expected({false}, {false});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
  }

  // A 512-row sliced window at a non-zero offset, covering the row-to-blob mapping the bool path
  // shares with the cast kernels. The bool path itself is a thrust::for_each, so it has no
  // grid-stride loop of its own.
  {
    constexpr int num_rows  = 516;
    constexpr int slice_beg = 3;
    constexpr int slice_end = 515;

    std::vector<uint8_t> const true_bytes{avf::primitive_boolean_true.value.begin(),
                                          avf::primitive_boolean_true.value.end()};
    std::vector<uint8_t> const false_bytes{avf::primitive_boolean_false.value.begin(),
                                           avf::primitive_boolean_false.value.end()};
    std::vector<uint8_t> const null_bytes{avf::primitive_null.value.begin(),
                                          avf::primitive_null.value.end()};
    std::vector<uint8_t> const meta_bytes{avf::primitive_boolean_true.metadata.begin(),
                                          avf::primitive_boolean_true.metadata.end()};

    std::vector<std::vector<uint8_t>> metas(num_rows, meta_bytes);
    std::vector<std::vector<uint8_t>> vals(num_rows);
    std::vector<bool> exp_vals(num_rows);
    std::vector<bool> exp_valid(num_rows);

    for (int i = 0; i < num_rows; ++i) {
      int const pat = i % 3;
      if (pat == 0) {
        vals[i]      = true_bytes;
        exp_vals[i]  = true;
        exp_valid[i] = true;
      } else if (pat == 1) {
        vals[i]      = false_bytes;
        exp_vals[i]  = false;
        exp_valid[i] = true;
      } else {
        vals[i]      = null_bytes;
        exp_vals[i]  = false;
        exp_valid[i] = false;
      }
    }

    auto col          = wrap_multi_row_variant(metas, vals);
    auto const sliced = cudf::slice(col, {slice_beg, slice_end}).front();
    auto const value  = cudf::structs_column_view{sliced}.get_sliced_child(1, stream);
    auto got          = cudf::io::parquet::experimental::cast_variant(
      value, cudf::data_type{cudf::type_id::BOOL8}, std::nullopt, stream);

    cudf::test::fixed_width_column_wrapper<bool> expected(
      exp_vals.begin() + slice_beg, exp_vals.begin() + slice_end, exp_valid.begin() + slice_beg);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
  }
}

TEST_F(CastVariantTest, ApachePrimitiveDecimals)
{
  // The Apache fixtures all encode a scale of 2, so they decode exactly into this column scale.
  constexpr auto expected_scale = numeric::scale_type{-2};
  auto const stream             = cudf::test::get_default_stream();
  auto const cast               = [&](auto const& fixture, cudf::type_id id) {
    auto col         = make_apache_variant(fixture);
    auto const value = cudf::structs_column_view{col}.get_sliced_child(1, stream);
    return cudf::io::parquet::experimental::cast_variant(
      value, cudf::data_type{id, expected_scale}, std::nullopt, stream);
  };

  {
    auto got = cast(avf::primitive_decimal4, cudf::type_id::DECIMAL32);
    cudf::test::fixed_point_column_wrapper<int32_t> expected{{1234}, expected_scale};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
  }
  {
    auto got = cast(avf::primitive_decimal8, cudf::type_id::DECIMAL64);
    cudf::test::fixed_point_column_wrapper<int64_t> expected{{1234567890}, expected_scale};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
  }
  {
    auto got = cast(avf::primitive_decimal16, cudf::type_id::DECIMAL128);
    cudf::test::fixed_point_column_wrapper<__int128_t> expected{{1234567891234567890},
                                                                expected_scale};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
  }
}

template <typename T>
struct CastVariantDecimalTest : public cudf::test::BaseFixture {};
TYPED_TEST_SUITE(CastVariantDecimalTest, cudf::test::FixedPointTypes);

// Writers pick the narrowest width per value, so one column can mix all three, and every encoded
// width decodes into whichever decimal target was asked for.
TYPED_TEST(CastVariantDecimalTest, WidthsAreInterchangeable)
{
  using Rep                     = typename TypeParam::rep;
  constexpr auto expected_scale = numeric::scale_type{-2};
  auto const stream             = cudf::test::get_default_stream();
  std::vector<std::vector<uint8_t>> const val_rows{
    enc_decimal4(1234, 2), enc_decimal8(1234, 2), enc_decimal16(1234, 2)};
  auto col =
    wrap_multi_row_variant(std::vector<std::vector<uint8_t>>(3, build_metadata({})), val_rows);
  auto const values = cudf::structs_column_view{col}.get_sliced_child(1, stream);

  auto got = cudf::io::parquet::experimental::cast_variant(
    values, cudf::data_type{cudf::type_to_id<TypeParam>(), expected_scale}, std::nullopt, stream);

  cudf::test::fixed_point_column_wrapper<Rep> expected{{1234, 1234, 1234}, expected_scale};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(CastVariantTest, Decimal16FullRange)
{
  // Exercises the high half of a 16-byte payload, which every other decimal case here leaves
  // zeroed.
  auto const stream = cudf::test::get_default_stream();
  constexpr auto int128_max =
    static_cast<__int128_t>((~static_cast<__uint128_t>(0)) >> 1);  // 2^127 - 1
  constexpr __int128_t int128_min = -int128_max - 1;

  std::vector<std::vector<uint8_t>> const val_rows{enc_decimal16(int128_max, 0),
                                                   enc_decimal16(int128_min, 0),
                                                   enc_decimal16(int128_max, 38),
                                                   enc_decimal16(int128_min, 38)};
  auto col =
    wrap_multi_row_variant(std::vector<std::vector<uint8_t>>(4, build_metadata({})), val_rows);
  auto const values = cudf::structs_column_view{col}.get_sliced_child(1, stream);

  // The scale-38 rows lose every fractional digit; |int128_max| is just over 1.7e38.
  {
    constexpr auto expected_scale = numeric::scale_type{0};
    auto got                      = cudf::io::parquet::experimental::cast_variant(
      values, cudf::data_type{cudf::type_id::DECIMAL128, expected_scale}, std::nullopt, stream);
    cudf::test::fixed_point_column_wrapper<__int128_t> expected{{int128_max, int128_min, 1, -1},
                                                                expected_scale};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
  }

  // The scale-0 rows would need 10^38 more digits than the representation holds.
  {
    constexpr auto expected_scale = numeric::scale_type{-38};
    auto got                      = cudf::io::parquet::experimental::cast_variant(
      values, cudf::data_type{cudf::type_id::DECIMAL128, expected_scale}, std::nullopt, stream);
    cudf::test::fixed_point_column_wrapper<__int128_t> expected{
      {0, 0, int128_max, int128_min}, {false, false, true, true}, expected_scale};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
  }
}

TEST_F(CastVariantTest, DecimalRescaledToRequestedScale)
{
  // Digits below the requested scale are truncated toward zero, never rounded.
  constexpr auto expected_scale = numeric::scale_type{-1};
  auto const stream             = cudf::test::get_default_stream();
  std::vector<std::vector<uint8_t>> const val_rows{
    enc_decimal4(125, 2),   // 1.25 -> 1.2 at scale -1 (truncated, not rounded to 1.3)
    enc_decimal4(-125, 2),  // -1.25 -> -1.2, truncation is toward zero for negatives too
    enc_decimal4(199, 2),   // 1.99 -> 1.9
    enc_decimal4(-199, 2),  // -1.99 -> -1.9
    enc_decimal4(7, 0),     // 7 -> 7.0
    enc_decimal8(30, 3),    // 0.030 -> 0.0
    enc_decimal16(1, 38)};  // 1e-38 -> 0.0
  auto col =
    wrap_multi_row_variant(std::vector<std::vector<uint8_t>>(7, build_metadata({})), val_rows);
  auto const values = cudf::structs_column_view{col}.get_sliced_child(1, stream);

  auto got = cudf::io::parquet::experimental::cast_variant(
    values, cudf::data_type{cudf::type_id::DECIMAL32, expected_scale}, std::nullopt, stream);

  cudf::test::fixed_point_column_wrapper<int32_t> expected{{12, -12, 19, -19, 70, 0, 0},
                                                           expected_scale};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(CastVariantTest, DecimalOverflowYieldsNull)
{
  // A value that does not fit the target representation after rescaling becomes a null row.
  auto const stream = cudf::test::get_default_stream();
  auto const cast   = [&](std::vector<std::vector<uint8_t>> const& rows, cudf::data_type target) {
    auto col = wrap_multi_row_variant(
      std::vector<std::vector<uint8_t>>(rows.size(), build_metadata({})), rows);
    auto const values = cudf::structs_column_view{col}.get_sliced_child(1, stream);
    return cudf::io::parquet::experimental::cast_variant(values, target, std::nullopt, stream);
  };

  {
    constexpr auto expected_scale = numeric::scale_type{-3};
    constexpr auto int32_max      = std::numeric_limits<int32_t>::max();
    auto got =
      cast({enc_decimal8(int64_t{int32_max} + 1, 2),  // past the int32 representation as encoded
            enc_decimal4(int32_max / 1000 + 1, 0),    // fits as encoded, but not after the 10^3
                                                      // scale-up
            enc_decimal4(1234, 2)},                   // fits, to show the overflow is per row
           cudf::data_type{cudf::type_id::DECIMAL32, expected_scale});
    cudf::test::fixed_point_column_wrapper<int32_t> expected{
      {0, 0, 12340}, {false, false, true}, expected_scale};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
  }

  // The int64 representation has its own bound, reachable only from a 16-byte encoded value.
  {
    constexpr auto expected_scale = numeric::scale_type{0};
    // 2^64 rather than 2^63, so that the negated row is out of range too: -2^63 is int64_min.
    constexpr auto out_of_int64_range = static_cast<__int128_t>(1) << 64;
    auto got                          = cast({enc_decimal16(out_of_int64_range, 0),
                                              enc_decimal16(-out_of_int64_range, 0),
                                              enc_decimal8(1234, 2)},
                    cudf::data_type{cudf::type_id::DECIMAL64, expected_scale});
    cudf::test::fixed_point_column_wrapper<int64_t> expected{
      {0, 0, 12}, {false, false, true}, expected_scale};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
  }
}

TEST_F(CastVariantTest, DecimalSlicedMultiBlock)
{
  // The 512-row sliced window spans several kernel blocks (block_size = 256) at a non-zero offset.
  // Values and encoded widths differ per row, so a row-indexing mistake cannot pass by coincidence.
  constexpr auto expected_scale = numeric::scale_type{-2};
  auto const stream             = cudf::test::get_default_stream();
  constexpr int num_rows        = 516;
  constexpr int slice_beg       = 3;
  constexpr int slice_end       = 515;

  std::vector<std::vector<uint8_t>> val_rows(num_rows);
  std::vector<int32_t> exp_reps(num_rows);
  std::vector<bool> exp_valid(num_rows);
  for (int i = 0; i < num_rows; ++i) {
    switch (i % 3) {
      case 0:
        val_rows[i]  = enc_decimal4(i, 2);
        exp_reps[i]  = i;
        exp_valid[i] = true;
        break;
      case 1:
        val_rows[i]  = enc_decimal8(i, 2);
        exp_reps[i]  = i;
        exp_valid[i] = true;
        break;
      default:
        val_rows[i]  = enc_int32(i);  // not a decimal encoding, so the row casts to null
        exp_reps[i]  = 0;
        exp_valid[i] = false;
        break;
    }
  }

  auto col = wrap_multi_row_variant(std::vector<std::vector<uint8_t>>(num_rows, build_metadata({})),
                                    val_rows);
  auto const sliced = cudf::slice(col, {slice_beg, slice_end}).front();
  auto const values = cudf::structs_column_view{sliced}.get_sliced_child(1, stream);

  auto got = cudf::io::parquet::experimental::cast_variant(
    values, cudf::data_type{cudf::type_id::DECIMAL32, expected_scale}, std::nullopt, stream);

  cudf::test::fixed_point_column_wrapper<int32_t> expected(exp_reps.begin() + slice_beg,
                                                           exp_reps.begin() + slice_end,
                                                           exp_valid.begin() + slice_beg,
                                                           expected_scale);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(CastVariantTest, ApacheShortString)
{
  auto col         = make_apache_variant(avf::short_string);
  auto stream      = cudf::test::get_default_stream();
  auto const value = cudf::structs_column_view{col}.get_sliced_child(1, stream);

  auto got = cudf::io::parquet::experimental::cast_variant(
    value, cudf::data_type{cudf::type_id::STRING}, std::nullopt, stream);

  // Decoded from short_string.value: skip the 1-byte header, take the rest.
  std::string const expected_str(reinterpret_cast<char const*>(avf::short_string.value.data() + 1),
                                 avf::short_string.value.size() - 1);
  cudf::test::strings_column_wrapper expected({expected_str});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(CastVariantTest, ApachePrimitiveString)
{
  auto col         = make_apache_variant(avf::primitive_string);
  auto stream      = cudf::test::get_default_stream();
  auto const value = cudf::structs_column_view{col}.get_sliced_child(1, stream);

  auto got = cudf::io::parquet::experimental::cast_variant(
    value, cudf::data_type{cudf::type_id::STRING}, std::nullopt, stream);

  // Long-string layout: 1 header byte + 4-byte LE length + payload.
  std::string const expected_str(
    reinterpret_cast<char const*>(avf::primitive_string.value.data() + 5),
    avf::primitive_string.value.size() - 5);
  cudf::test::strings_column_wrapper expected({expected_str});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(CastVariantTest, MismatchedTypeYieldsNull)
{
  // Casting an object value to a primitive must produce null, not throw
  auto stream      = cudf::test::get_default_stream();
  auto col         = make_apache_variant(avf::object_primitive);
  auto const value = cudf::structs_column_view{col}.get_sliced_child(1, stream);
  auto got         = cudf::io::parquet::experimental::cast_variant(
    value, cudf::data_type{cudf::type_id::INT32}, std::nullopt, stream);
  ASSERT_EQ(got->size(), 1);
  EXPECT_EQ(got->null_count(), 1);
}

TEST_F(CastVariantTest, EmptyInput)
{
  auto const stream = cudf::test::get_default_stream();
  auto const values =
    cudf::empty_like(cudf::structs_column_view{make_xyz_three_row_variant()}.child(1));

  for (auto const target : {cudf::data_type{cudf::type_id::INT32},
                            cudf::data_type{cudf::type_id::STRING},
                            cudf::data_type{cudf::type_id::FLOAT32},
                            cudf::data_type{cudf::type_id::FLOAT64},
                            cudf::data_type{cudf::type_id::BOOL8},
                            cudf::data_type{cudf::type_id::DECIMAL32, -2},
                            cudf::data_type{cudf::type_id::DECIMAL64, -2},
                            cudf::data_type{cudf::type_id::DECIMAL128, -2}}) {
    SCOPED_TRACE(static_cast<int32_t>(target.id()));
    auto got = cudf::io::parquet::experimental::cast_variant(*values, target, std::nullopt, stream);
    EXPECT_EQ(got->type().id(), target.id());
    EXPECT_EQ(got->type().scale(), target.scale());
    EXPECT_EQ(got->size(), 0);
    EXPECT_EQ(got->null_count(), 0);
  }
}

TEST_F(CastVariantTest, UnsupportedTypeThrows)
{
  // Unsupported target types must throw regardless of whether the input is empty or non-empty.
  auto stream = cudf::test::get_default_stream();

  std::vector<cudf::type_id> const ids{cudf::type_id::UINT8,
                                       cudf::type_id::UINT16,
                                       cudf::type_id::UINT32,
                                       cudf::type_id::UINT64,
                                       cudf::type_id::TIMESTAMP_DAYS,
                                       cudf::type_id::TIMESTAMP_SECONDS,
                                       cudf::type_id::TIMESTAMP_MILLISECONDS,
                                       cudf::type_id::DURATION_SECONDS};

  // Empty input: the early-return path must still validate the type.
  auto const empty_values =
    cudf::empty_like(cudf::structs_column_view{make_xyz_three_row_variant()}.child(1));
  for (auto const id : ids) {
    EXPECT_THROW(static_cast<void>(cudf::io::parquet::experimental::cast_variant(
                   *empty_values, cudf::data_type{id}, std::nullopt, stream)),
                 std::invalid_argument)
      << std::format("expected throw for type_id {} on empty input", static_cast<int>(id));
  }

  // Non-empty input: the dispatch path must also throw for unsupported types.
  auto col         = make_apache_variant(avf::primitive_int32);
  auto const value = cudf::structs_column_view{col}.get_sliced_child(1, stream);
  for (auto const id : ids) {
    EXPECT_THROW(static_cast<void>(cudf::io::parquet::experimental::cast_variant(
                   value, cudf::data_type{id}, std::nullopt, stream)),
                 std::invalid_argument)
      << std::format("expected throw for type_id {} on non-empty input", static_cast<int>(id));
  }
}

TEST_F(CastVariantTest, CastSourceTargetMatrix)
{
  // Exhaustively covers (source physical type) x (supported target) casts. Expected behaviour:
  //   - integer targets: only a source whose physical type has the *exact* same width decodes;
  //   every
  //     other source (including narrower/wider ints and the decimals) yields null.
  //   - STRING target: short_string and long_string sources decode; every other source yields null.
  //   - decimal target: every decimal width decodes; every other source yields null.
  auto const stream = cudf::test::get_default_stream();

  struct source_blob {
    std::string label;
    std::vector<uint8_t> bytes;
  };
  std::vector<source_blob> const sources{
    {"null", enc_null()},
    {"bool_true", enc_bool(true)},
    {"bool_false", enc_bool(false)},
    {"int8", enc_int8(42)},
    {"int16", enc_int16(1234)},
    {"int32", enc_int32(123456)},
    {"int64", enc_int64(1234567890123456789LL)},
    {"float64", enc_float64(2.5)},
    {"short_string", enc_short_string("hi")},
    {"long_string", enc_long_string(std::string(70, 'a'))},
    {"decimal4", enc_decimal4(1234, 2)},
    {"decimal8", enc_decimal8(1234, 2)},
    {"decimal16", enc_decimal16(1234, 2)},
    {"object", build_single_field_object(0, enc_int32(1234))},
  };

  auto values_of = [](std::vector<uint8_t> const& b) {
    return cudf::test::lists_column_wrapper<uint8_t>(b.begin(), b.end());
  };

  // Integer targets: exactly one source label decodes to `match_value`; the rest are null.
  auto check_int_target = [&]<typename T>(char const* match_label, T match_value) {
    auto const target = cudf::data_type{cudf::type_to_id<T>()};
    for (auto const& src : sources) {
      SCOPED_TRACE(std::string{"int target "} + match_label + ", source " + src.label);
      auto values = values_of(src.bytes);
      auto got =
        cudf::io::parquet::experimental::cast_variant(values, target, std::nullopt, stream);
      if (std::string_view{src.label} == match_label) {
        cudf::test::fixed_width_column_wrapper<T> const expected{match_value};
        CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
      } else {
        ASSERT_EQ(got->size(), 1);
        EXPECT_EQ(got->null_count(), 1);
      }
    }
  };
  check_int_target.template operator()<int8_t>("int8", int8_t{42});
  check_int_target.template operator()<int16_t>("int16", int16_t{1234});
  check_int_target.template operator()<int32_t>("int32", int32_t{123456});
  check_int_target.template operator()<int64_t>("int64", int64_t{1234567890123456789LL});

  // STRING target: short_string and long_string decode; every other source is null.
  auto const string_type = cudf::data_type{cudf::type_id::STRING};
  for (auto const& src : sources) {
    SCOPED_TRACE(std::string{"string target, source "} + src.label);
    auto values = values_of(src.bytes);
    auto got =
      cudf::io::parquet::experimental::cast_variant(values, string_type, std::nullopt, stream);
    std::string_view const label{src.label};
    if (label == "short_string" || label == "long_string") {
      std::string const expected_str = (label == "short_string") ? "hi" : std::string(70, 'a');
      cudf::test::strings_column_wrapper const expected({expected_str});
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
    } else {
      ASSERT_EQ(got->size(), 1);
      EXPECT_EQ(got->null_count(), 1);
    }
  }

  auto const decimal_type = cudf::data_type{cudf::type_id::DECIMAL32, -2};
  for (auto const& src : sources) {
    SCOPED_TRACE(std::string{"decimal target, source "} + src.label);
    auto values = values_of(src.bytes);
    auto got =
      cudf::io::parquet::experimental::cast_variant(values, decimal_type, std::nullopt, stream);
    // Decimal target: all three encoded widths decode, since the sources share the encoded scale.
    if (src.label.starts_with("decimal")) {
      cudf::test::fixed_point_column_wrapper<int32_t> const expected{
        {1234}, numeric::scale_type{decimal_type.scale()}};
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
    } else {
      ASSERT_EQ(got->size(), 1);
      EXPECT_EQ(got->null_count(), 1);
    }
  }
}

TEST_F(CastVariantTest, ShortStringLengthZero)
{
  // Short string with length 0 (lower boundary of the 6-bit length field): header only, no payload.
  auto stream = cudf::test::get_default_stream();
  std::vector<uint8_t> const val{make_variant_short_string_header(0)};
  cudf::test::lists_column_wrapper<uint8_t> values(val.begin(), val.end());
  auto got = cudf::io::parquet::experimental::cast_variant(
    values, cudf::data_type{cudf::type_id::STRING}, std::nullopt, stream);
  cudf::test::strings_column_wrapper expected({""});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(CastVariantTest, ShortStringMaxLength)
{
  // Short string with length 63, the max value a 6-bit length field can hold, then 63 bytes.
  auto stream = cudf::test::get_default_stream();
  std::vector<uint8_t> val;
  val.push_back(make_variant_short_string_header(63));
  std::string const payload(63, 'z');
  val.insert(val.end(), payload.begin(), payload.end());
  cudf::test::lists_column_wrapper<uint8_t> values(val.begin(), val.end());
  auto got = cudf::io::parquet::experimental::cast_variant(
    values, cudf::data_type{cudf::type_id::STRING}, std::nullopt, stream);
  cudf::test::strings_column_wrapper expected({payload});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(CastVariantTest, LongStringLengthZero)
{
  // Long string: primitive long_string header, 4-byte LE length = 0, no payload.
  auto stream = cudf::test::get_default_stream();
  std::vector<uint8_t> const val{
    make_variant_primitive(variant_primitive_type::LONG_STRING), 0x00, 0x00, 0x00, 0x00};
  cudf::test::lists_column_wrapper<uint8_t> values(val.begin(), val.end());
  auto got = cudf::io::parquet::experimental::cast_variant(
    values, cudf::data_type{cudf::type_id::STRING}, std::nullopt, stream);
  cudf::test::strings_column_wrapper expected({""});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(CastVariantTest, LongStringDeclaredLengthExceedsPayloadYieldsNull)
{
  // decode_string rejects any long string whose declared LE length exceeds the payload bytes
  // actually present, whether the payload is partially present or entirely absent. Both shapes
  // below declare length=10 (0x0000000A).
  auto stream    = cudf::test::get_default_stream();
  auto const hdr = make_variant_primitive(variant_primitive_type::LONG_STRING);
  std::vector<std::vector<uint8_t>> const cases{
    {hdr, 0x0A, 0x00, 0x00, 0x00, 'a', 'b', 'c'},  // 3 of 10 payload bytes present
    {hdr, 0x0A, 0x00, 0x00, 0x00},                 // 0 of 10 payload bytes present
  };
  for (auto const& val : cases) {
    SCOPED_TRACE(std::string{"payload bytes present: "} + std::to_string(val.size() - 5));
    cudf::test::lists_column_wrapper<uint8_t> values(val.begin(), val.end());
    auto got = cudf::io::parquet::experimental::cast_variant(
      values, cudf::data_type{cudf::type_id::STRING}, std::nullopt, stream);
    ASSERT_EQ(got->size(), 1);
    EXPECT_EQ(got->null_count(), 1);
  }
}

TEST_F(CastVariantTest, LongStringPayloadExceedsDeclaredLength)
{
  // When more bytes are present than the declared length, decode_string should read exactly the
  // declared number of bytes and ignore the trailing ones.
  auto stream    = cudf::test::get_default_stream();
  auto const hdr = make_variant_primitive(variant_primitive_type::LONG_STRING);
  // Declared length = 3 ("abc"), followed by 5 extra bytes that must be ignored.
  std::vector<uint8_t> const val{
    hdr, 0x03, 0x00, 0x00, 0x00, 'a', 'b', 'c', 'x', 'x', 'x', 'x', 'x'};
  cudf::test::lists_column_wrapper<uint8_t> values(val.begin(), val.end());
  auto got = cudf::io::parquet::experimental::cast_variant(
    values, cudf::data_type{cudf::type_id::STRING}, std::nullopt, stream);
  cudf::test::strings_column_wrapper expected({"abc"});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

struct InvalidInputShapeTest : public cudf::test::BaseFixture {};

namespace {

// A well-formed VARIANT child: a single-row list<uint8> holding `bytes`.
inline std::unique_ptr<cudf::column> list_u8(std::vector<uint8_t> const& bytes)
{
  return cudf::test::lists_column_wrapper<uint8_t>(bytes.begin(), bytes.end()).release();
}

// A single-row list<int32> (wrong element type for a VARIANT child).
inline std::unique_ptr<cudf::column> list_i32(std::vector<int32_t> const& values)
{
  return cudf::test::lists_column_wrapper<int32_t>(values.begin(), values.end()).release();
}

// A single-row fixed-width int32 column (a non-list child).
inline std::unique_ptr<cudf::column> scalar_i32()
{
  return cudf::test::fixed_width_column_wrapper<int32_t>{42}.release();
}

// A single-row STRUCT column adopting `children`.
inline std::unique_ptr<cudf::column> struct_of(std::vector<std::unique_ptr<cudf::column>> children)
{
  return cudf::make_structs_column(
    1, std::move(children), 0, cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
}

inline std::vector<std::unique_ptr<cudf::column>> two_children(std::unique_ptr<cudf::column> a,
                                                               std::unique_ptr<cudf::column> b)
{
  std::vector<std::unique_ptr<cudf::column>> v;
  v.push_back(std::move(a));
  v.push_back(std::move(b));
  return v;
}

// A malformed-shape case: a human-readable label plus the offending column.
struct broken_shape {
  std::string label;
  std::unique_ptr<cudf::column> column;
};

}  // namespace

TEST_F(InvalidInputShapeTest, GetVariantFieldRejectsMalformedInput)
{
  // A VARIANT column must be a STRUCT whose first two children are each a list<uint8>. Enumerate
  // the distinct ways that column-shape contract can be broken; get_variant_field must reject every
  // one with std::invalid_argument.
  auto stream = cudf::test::get_default_stream();

  std::vector<broken_shape> cases;
  cases.push_back({"input column is not a struct", scalar_i32()});
  {
    std::vector<std::unique_ptr<cudf::column>> one;
    one.push_back(list_u8({0x01, 0x00, 0x00}));
    cases.push_back({"struct has fewer than two children", struct_of(std::move(one))});
  }
  cases.push_back({"metadata child has wrong column type (not a list)",
                   struct_of(two_children(scalar_i32(), list_u8({0x00})))});
  cases.push_back({"metadata child has wrong list element type (not uint8)",
                   struct_of(two_children(list_i32({1, 2, 3}), list_u8({0x00})))});
  cases.push_back({"value child has wrong column type (not a list)",
                   struct_of(two_children(list_u8({0x01, 0x00, 0x00}), scalar_i32()))});
  cases.push_back({"value child has wrong list element type (not uint8)",
                   struct_of(two_children(list_u8({0x01, 0x00, 0x00}), list_i32({1, 2, 3})))});

  for (auto const& c : cases) {
    SCOPED_TRACE(c.label);
    EXPECT_THROW(static_cast<void>(cudf::io::parquet::experimental::get_variant_field(
                   c.column->view(), "x", std::nullopt, stream)),
                 std::invalid_argument);
  }
}

TEST_F(InvalidInputShapeTest, CastVariantRejectsMalformedInput)
{
  // cast_variant requires a list<uint8> input; every other shape must be rejected with
  // std::invalid_argument.
  auto stream = cudf::test::get_default_stream();

  std::vector<broken_shape> cases;
  cases.push_back({"input is not a list", scalar_i32()});
  cases.push_back({"input list has wrong element type (not uint8)", list_i32({1, 2, 3})});

  for (auto const& c : cases) {
    SCOPED_TRACE(c.label);
    EXPECT_THROW(static_cast<void>(cudf::io::parquet::experimental::cast_variant(
                   c.column->view(), cudf::data_type{cudf::type_id::INT32}, std::nullopt, stream)),
                 std::invalid_argument);
  }
}

TEST_F(InvalidInputShapeTest, CastVariantRejectsNullableStatus)
{
  // cast_variant must reject a nullable status column (SQL-null rows must be represented
  // by the row_null enum value, not by null bits).
  auto stream = cudf::test::get_default_stream();
  // One-row valid values column.
  auto values =
    list_u8({make_variant_primitive(variant_primitive_type::INT32), 0x01, 0x00, 0x00, 0x00});
  // Status with a null entry (row 0 is null) — must be rejected.
  // Use uint8_t{0} (== op_status::SUCCESS) directly; ST_SUCCESS is not in scope here.
  std::vector<uint8_t> const sv{uint8_t{0}};
  std::vector<bool> const sv_valid{false};
  cudf::test::fixed_width_column_wrapper<uint8_t> nullable_status(
    sv.begin(), sv.end(), sv_valid.begin());
  auto status_col = nullable_status.release();
  EXPECT_THROW(
    static_cast<void>(cudf::io::parquet::experimental::cast_variant(
      values->view(), cudf::data_type{cudf::type_id::INT32}, status_col->mutable_view(), stream)),
    std::invalid_argument);
}

TEST_F(InvalidInputShapeTest, CastVariantRejectsInvalidStatusOnEmptyValues)
{
  // Regression: status validation must fire even when values is empty (zero rows). Prior to the
  // fix, the empty-values fast path returned before the validation block, so a nullable,
  // non-UINT8, or row-count-mismatched status column was silently accepted.
  auto stream = cudf::test::get_default_stream();
  // Build a zero-row list<uint8> values column.
  auto const empty_values =
    cudf::empty_like(cudf::structs_column_view{make_xyz_three_row_variant()}.child(1));

  // Case 1: nullable status (one row, but values has zero rows — catch nullable first).
  {
    std::vector<uint8_t> const sv{uint8_t{0}};
    std::vector<bool> const sv_valid{false};
    cudf::test::fixed_width_column_wrapper<uint8_t> nullable_status(
      sv.begin(), sv.end(), sv_valid.begin());
    auto status_col = nullable_status.release();
    EXPECT_THROW(
      static_cast<void>(cudf::io::parquet::experimental::cast_variant(
        *empty_values, cudf::data_type{cudf::type_id::INT32}, status_col->mutable_view(), stream)),
      std::invalid_argument)
      << "nullable status must be rejected even when values is empty";
  }

  // Case 2: non-UINT8 status (zero-row INT32 column, non-nullable).
  {
    cudf::test::fixed_width_column_wrapper<int32_t> wrong_type_status{};
    auto status_col = wrong_type_status.release();
    EXPECT_THROW(
      static_cast<void>(cudf::io::parquet::experimental::cast_variant(
        *empty_values, cudf::data_type{cudf::type_id::INT32}, status_col->mutable_view(), stream)),
      std::invalid_argument)
      << "non-UINT8 status must be rejected even when values is empty";
  }

  // Case 3: row-count mismatch (one-row status vs zero-row values).
  {
    cudf::test::fixed_width_column_wrapper<uint8_t> mismatched_status({uint8_t{0}});
    auto status_col = mismatched_status.release();
    EXPECT_THROW(
      static_cast<void>(cudf::io::parquet::experimental::cast_variant(
        *empty_values, cudf::data_type{cudf::type_id::INT32}, status_col->mutable_view(), stream)),
      std::invalid_argument)
      << "row-count-mismatched status must be rejected even when values is empty";
  }
}

TEST_F(InvalidInputShapeTest, GetVariantTypeIdRejectsMalformedInput)
{
  // get_variant_type_id requires a list<uint8> input; every other shape must be rejected with
  // std::invalid_argument.
  auto stream = cudf::test::get_default_stream();

  std::vector<broken_shape> cases;
  cases.push_back({"input is not a list", scalar_i32()});
  cases.push_back({"input list has wrong element type (not uint8)", list_i32({1, 2, 3})});

  for (auto const& c : cases) {
    SCOPED_TRACE(c.label);
    EXPECT_THROW(static_cast<void>(
                   cudf::io::parquet::experimental::get_variant_type_id(c.column->view(), stream)),
                 std::invalid_argument);
  }
}

namespace {

/**
 * @brief Helper: run get_variant_type_id on the value child of an apache fixture.
 */
template <std::size_t M, std::size_t V>
[[nodiscard]] std::unique_ptr<cudf::column> apache_type_id(avf::fixture<M, V> const& fixture)
{
  auto const stream = cudf::test::get_default_stream();
  auto col          = make_apache_variant(fixture);
  auto const value  = cudf::structs_column_view{col}.get_sliced_child(1, stream);
  return cudf::io::parquet::experimental::get_variant_type_id(value, stream);
}

/**
 * @brief Build a list<uint8> column from blobs with per-row validity. Rows where valid[i] is false
 * are null at the list level (not an encoded Variant null — those are valid rows with a NULLVAL
 * blob).
 */
[[nodiscard]] std::unique_ptr<cudf::column> make_nullable_list_u8(
  cudf::host_span<std::vector<uint8_t> const> blobs, cudf::host_span<uint8_t const> valid)
{
  auto const num_rows = static_cast<cudf::size_type>(blobs.size());
  std::vector<int32_t> offsets(num_rows + 1, 0);
  std::vector<uint8_t> flat;
  for (cudf::size_type i = 0; i < num_rows; ++i) {
    flat.insert(flat.end(), blobs[i].begin(), blobs[i].end());
    offsets[i + 1] = static_cast<int32_t>(flat.size());
  }
  auto off_col =
    cudf::test::fixed_width_column_wrapper<int32_t>(offsets.begin(), offsets.end()).release();
  auto dat_col =
    cudf::test::fixed_width_column_wrapper<uint8_t>(flat.begin(), flat.end()).release();
  auto [d_mask, null_count] = cudf::test::detail::make_null_mask(valid.begin(), valid.end());
  return cudf::make_lists_column(
    num_rows, std::move(off_col), std::move(dat_col), null_count, std::move(d_mask));
}

}  // namespace

struct GetVariantTypeIdTest : public cudf::test::BaseFixture {};

using LT = cudf::io::parquet::experimental::variant_logical_type;

// Apache fixtures: one test per logical-type category.

TEST_F(GetVariantTypeIdTest, NullValue)
{
  auto got = apache_type_id(avf::primitive_null);
  cudf::test::fixed_width_column_wrapper<uint8_t> expected{static_cast<uint8_t>(LT::NULL_VALUE)};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(GetVariantTypeIdTest, Boolean)
{
  cudf::test::fixed_width_column_wrapper<uint8_t> const expected{static_cast<uint8_t>(LT::BOOLEAN)};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*apache_type_id(avf::primitive_boolean_true), expected);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*apache_type_id(avf::primitive_boolean_false), expected);
}

TEST_F(GetVariantTypeIdTest, LongValueAllIntWidths)
{
  // INT8, INT16, INT32, INT64 all map to long_value regardless of physical width.
  cudf::test::fixed_width_column_wrapper<uint8_t> const expected{
    static_cast<uint8_t>(LT::LONG_VALUE)};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*apache_type_id(avf::primitive_int8), expected);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*apache_type_id(avf::primitive_int16), expected);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*apache_type_id(avf::primitive_int32), expected);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*apache_type_id(avf::primitive_int64), expected);
}

TEST_F(GetVariantTypeIdTest, StringBothEncodings)
{
  // SHORT_STRING and primitive LONG_STRING both map to string.
  cudf::test::fixed_width_column_wrapper<uint8_t> const expected{static_cast<uint8_t>(LT::STRING)};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*apache_type_id(avf::short_string), expected);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*apache_type_id(avf::primitive_string), expected);
}

TEST_F(GetVariantTypeIdTest, FloatTypes)
{
  {
    auto got = apache_type_id(avf::primitive_float);
    cudf::test::fixed_width_column_wrapper<uint8_t> expected{static_cast<uint8_t>(LT::FLOAT_VALUE)};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
  }
  {
    auto got = apache_type_id(avf::primitive_double);
    cudf::test::fixed_width_column_wrapper<uint8_t> expected{
      static_cast<uint8_t>(LT::DOUBLE_VALUE)};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
  }
}

TEST_F(GetVariantTypeIdTest, Decimal)
{
  cudf::test::fixed_width_column_wrapper<uint8_t> const expected{static_cast<uint8_t>(LT::DECIMAL)};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*apache_type_id(avf::primitive_decimal4), expected);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*apache_type_id(avf::primitive_decimal8), expected);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*apache_type_id(avf::primitive_decimal16), expected);
}

TEST_F(GetVariantTypeIdTest, Date)
{
  auto got = apache_type_id(avf::primitive_date);
  cudf::test::fixed_width_column_wrapper<uint8_t> expected{static_cast<uint8_t>(LT::DATE)};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(GetVariantTypeIdTest, TimestampBothNanos)
{
  // TIMESTAMP_MICROS and TIMESTAMP_NANOS both map to timestamp.
  cudf::test::fixed_width_column_wrapper<uint8_t> const expected{
    static_cast<uint8_t>(LT::TIMESTAMP)};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*apache_type_id(avf::primitive_timestamp), expected);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*apache_type_id(avf::primitive_timestamp_nanos), expected);
}

TEST_F(GetVariantTypeIdTest, TimestampNtzBothNanos)
{
  // TIMESTAMP_NTZ_MICROS and TIMESTAMP_NTZ_NANOS both map to timestamp_ntz.
  cudf::test::fixed_width_column_wrapper<uint8_t> const expected{
    static_cast<uint8_t>(LT::TIMESTAMP_NTZ)};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*apache_type_id(avf::primitive_timestampntz), expected);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*apache_type_id(avf::primitive_timestampntz_nanos), expected);
}

TEST_F(GetVariantTypeIdTest, Binary)
{
  auto got = apache_type_id(avf::primitive_binary);
  cudf::test::fixed_width_column_wrapper<uint8_t> expected{static_cast<uint8_t>(LT::BINARY)};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(GetVariantTypeIdTest, Uuid)
{
  auto got = apache_type_id(avf::primitive_uuid);
  cudf::test::fixed_width_column_wrapper<uint8_t> expected{static_cast<uint8_t>(LT::UUID)};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(GetVariantTypeIdTest, TimeNtz)
{
  auto got = apache_type_id(avf::primitive_time);
  cudf::test::fixed_width_column_wrapper<uint8_t> expected{static_cast<uint8_t>(LT::TIME_NTZ)};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(GetVariantTypeIdTest, ObjectAndArray)
{
  {
    cudf::test::fixed_width_column_wrapper<uint8_t> const expected{
      static_cast<uint8_t>(LT::OBJECT)};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*apache_type_id(avf::object_primitive), expected);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*apache_type_id(avf::object_nested), expected);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*apache_type_id(avf::object_empty), expected);
  }
  {
    cudf::test::fixed_width_column_wrapper<uint8_t> const expected{static_cast<uint8_t>(LT::ARRAY)};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*apache_type_id(avf::array_primitive), expected);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*apache_type_id(avf::array_nested), expected);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*apache_type_id(avf::array_empty), expected);
  }
}

// Null and unknown-type behavior.

TEST_F(GetVariantTypeIdTest, UnknownPhysicalTypeProducesNull)
{
  // Primitive header byte 0xFC = (63 << 2) | 0: type_id 63 is not in the spec.
  auto const stream = cudf::test::get_default_stream();
  auto values =
    make_nullable_list_u8(std::vector<std::vector<uint8_t>>{{0xFC}}, std::vector<uint8_t>{1});
  auto got = cudf::io::parquet::experimental::get_variant_type_id(*values, stream);
  ASSERT_EQ(got->size(), 1);
  EXPECT_EQ(got->null_count(), 1);
}

TEST_F(GetVariantTypeIdTest, InputNullRowPropagates)
{
  // A null row in the input list<uint8> column propagates to the output.
  auto const stream = cudf::test::get_default_stream();
  auto values       = make_nullable_list_u8(
    std::vector<std::vector<uint8_t>>{enc_int32(1), enc_int32(2), enc_int32(3)},
    std::vector<uint8_t>{1, 0, 1});

  auto got = cudf::io::parquet::experimental::get_variant_type_id(*values, stream);

  std::initializer_list<uint8_t> expected_vals1{
    static_cast<uint8_t>(LT::LONG_VALUE), 0, static_cast<uint8_t>(LT::LONG_VALUE)};
  std::initializer_list<bool> validity1{true, false, true};
  cudf::test::fixed_width_column_wrapper<uint8_t> expected(expected_vals1, validity1);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(GetVariantTypeIdTest, EncodedNullIsNotInputNull)
{
  // An encoded Variant NULLVAL blob is a valid row whose type is null_value, not a null row.
  auto const stream = cudf::test::get_default_stream();
  auto val          = enc_null();
  cudf::test::lists_column_wrapper<uint8_t> values(val.begin(), val.end());
  auto got = cudf::io::parquet::experimental::get_variant_type_id(values, stream);

  ASSERT_EQ(got->size(), 1);
  EXPECT_EQ(got->null_count(), 0);
  cudf::test::fixed_width_column_wrapper<uint8_t> expected{static_cast<uint8_t>(LT::NULL_VALUE)};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(GetVariantTypeIdTest, EmptyValueBlobProducesNull)
{
  // An empty list row (zero bytes) has no header byte to decode → null.
  auto const stream = cudf::test::get_default_stream();
  auto values =
    make_nullable_list_u8(std::vector<std::vector<uint8_t>>{enc_int32(1), {}, enc_int32(3)},
                          std::vector<uint8_t>{1, 1, 1});

  auto got = cudf::io::parquet::experimental::get_variant_type_id(*values, stream);

  std::initializer_list<uint8_t> expected_vals2{
    static_cast<uint8_t>(LT::LONG_VALUE), 0, static_cast<uint8_t>(LT::LONG_VALUE)};
  std::initializer_list<bool> validity2{true, false, true};
  cudf::test::fixed_width_column_wrapper<uint8_t> expected(expected_vals2, validity2);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

// Multi-row and structural tests.

TEST_F(GetVariantTypeIdTest, MixedTypesColumn)
{
  auto const stream = cudf::test::get_default_stream();

  auto null_val = enc_null();
  auto bool_val = enc_bool(true);
  auto int_val  = enc_int64(999);
  auto str_val  = enc_short_string("hi");
  auto dbl_val  = enc_float64(3.14);

  cudf::test::lists_column_wrapper<uint8_t> values{
    {null_val.begin(), null_val.end()},
    {bool_val.begin(), bool_val.end()},
    {int_val.begin(), int_val.end()},
    {str_val.begin(), str_val.end()},
    {dbl_val.begin(), dbl_val.end()},
  };
  auto got = cudf::io::parquet::experimental::get_variant_type_id(values, stream);

  cudf::test::fixed_width_column_wrapper<uint8_t> expected{
    static_cast<uint8_t>(LT::NULL_VALUE),
    static_cast<uint8_t>(LT::BOOLEAN),
    static_cast<uint8_t>(LT::LONG_VALUE),
    static_cast<uint8_t>(LT::STRING),
    static_cast<uint8_t>(LT::DOUBLE_VALUE),
  };
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(GetVariantTypeIdTest, AllNullInputColumn)
{
  // All rows are null at the list level → all output rows are null.
  auto const stream = cudf::test::get_default_stream();
  auto values       = make_nullable_list_u8(
    std::vector<std::vector<uint8_t>>{enc_int32(1), enc_int32(2), enc_int32(3)},
    std::vector<uint8_t>{0, 0, 0});

  auto got = cudf::io::parquet::experimental::get_variant_type_id(*values, stream);

  ASSERT_EQ(got->size(), 3);
  EXPECT_EQ(got->null_count(), 3);
}

TEST_F(GetVariantTypeIdTest, EmptyInput)
{
  auto const stream = cudf::test::get_default_stream();
  auto const values =
    cudf::empty_like(cudf::structs_column_view{make_xyz_three_row_variant()}.child(1));

  auto got = cudf::io::parquet::experimental::get_variant_type_id(*values, stream);
  EXPECT_EQ(got->type().id(), cudf::type_id::UINT8);
  EXPECT_EQ(got->size(), 0);
  EXPECT_EQ(got->null_count(), 0);
}

TEST_F(GetVariantTypeIdTest, SlicedValuesColumn)
{
  // Verify that a sliced input produces correct results for the slice only.
  auto const stream      = cudf::test::get_default_stream();
  auto col               = make_xyz_three_row_variant();
  auto const value_child = cudf::structs_column_view{col}.get_sliced_child(1, stream);

  // The xyz variant has object rows; slicing [1,3) gives 2 object rows.
  auto const sliced_values = cudf::slice(value_child, {1, 3}).front();
  auto got = cudf::io::parquet::experimental::get_variant_type_id(sliced_values, stream);

  cudf::test::fixed_width_column_wrapper<uint8_t> expected{static_cast<uint8_t>(LT::OBJECT),
                                                           static_cast<uint8_t>(LT::OBJECT)};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(GetVariantTypeIdTest, MultiWordNullMask)
{
  // 600 rows cycling through recognized types, with invalid rows scattered across null-mask word
  // boundaries (32-bit words: the 31/32 and 63/64 boundaries) and within the trailing partial
  // word (rows 576..599), mixing list-level nulls with valid rows that carry an unrecognized
  // primitive header (0xFC).
  auto const stream = cudf::test::get_default_stream();

  struct row_spec {
    std::vector<uint8_t> blob;
    uint8_t expected_id;
  };

  std::vector<row_spec> const types{
    {enc_null(), static_cast<uint8_t>(LT::NULL_VALUE)},
    {enc_bool(false), static_cast<uint8_t>(LT::BOOLEAN)},
    {enc_int8(1), static_cast<uint8_t>(LT::LONG_VALUE)},
    {enc_int16(2), static_cast<uint8_t>(LT::LONG_VALUE)},
    {enc_int32(3), static_cast<uint8_t>(LT::LONG_VALUE)},
    {enc_int64(4), static_cast<uint8_t>(LT::LONG_VALUE)},
    {enc_float64(5.0), static_cast<uint8_t>(LT::DOUBLE_VALUE)},
    {enc_short_string("x"), static_cast<uint8_t>(LT::STRING)},
    {enc_long_string(std::string(70, 'z')), static_cast<uint8_t>(LT::STRING)},
  };
  constexpr int num_rows = 600;

  // Rows null at the list level (not an encoded Variant null).
  std::array<int, 4> const list_null_rows{31, 63, 585, 599};
  // Rows with a valid list but an unrecognized primitive header, which also produce a null
  // output row.
  std::array<int, 3> const unknown_header_rows{32, 64, 590};

  std::vector<std::vector<uint8_t>> blobs(num_rows);
  std::vector<uint8_t> list_valid(num_rows, 1);
  std::vector<uint8_t> expected_ids(num_rows, 0);
  std::vector<bool> expected_valid(num_rows, true);

  for (int i = 0; i < num_rows; ++i) {
    auto const& spec = types[i % types.size()];
    blobs[i]         = spec.blob;
    expected_ids[i]  = spec.expected_id;

    if (std::find(unknown_header_rows.begin(), unknown_header_rows.end(), i) !=
        unknown_header_rows.end()) {
      blobs[i]          = {0xFC};
      expected_ids[i]   = 0;
      expected_valid[i] = false;
    } else if (std::find(list_null_rows.begin(), list_null_rows.end(), i) != list_null_rows.end()) {
      list_valid[i]     = 0;
      expected_ids[i]   = 0;
      expected_valid[i] = false;
    }
  }

  auto values = make_nullable_list_u8(blobs, list_valid);
  auto got    = cudf::io::parquet::experimental::get_variant_type_id(*values, stream);

  cudf::test::fixed_width_column_wrapper<uint8_t> expected(
    expected_ids.begin(), expected_ids.end(), expected_valid.begin());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
  EXPECT_EQ(got->null_count(),
            static_cast<cudf::size_type>(list_null_rows.size() + unknown_header_rows.size()));
}

struct GetVariantFieldStatusTest : public cudf::test::BaseFixture {};

TEST_F(GetVariantFieldStatusTest, SqlNullInputProducesRowNullStatus)
{
  // SQL-null input row → null output + row_null status (status column is always non-nullable)
  cudf::test::lists_column_wrapper<uint8_t> meta{{0x01, 0x01, 0x00, 0x01, 'x'}};
  cudf::test::lists_column_wrapper<uint8_t> val{{0x14, 0x07, 0x00, 0x00, 0x00}};
  cudf::test::structs_column_wrapper col{{meta, val}, std::vector<bool>{false}};

  auto stream = cudf::test::get_default_stream();
  auto status = make_status_buffer(cudf::column_view{col}.size());
  auto got    = cudf::io::parquet::experimental::get_variant_field(
    col, "x", status->mutable_view(), stream, cmr());

  ASSERT_EQ(status->null_count(), 0);
  expect_status_values(*status, {ST_ROW_NULL});
  ASSERT_EQ(got->null_count(), 1);
}

TEST_F(GetVariantFieldStatusTest, SuccessStatus)
{
  // Successful extraction → success status
  auto col    = make_xyz_three_row_variant();
  auto stream = cudf::test::get_default_stream();

  auto status = make_status_buffer(cudf::column_view{col}.size());
  auto got    = cudf::io::parquet::experimental::get_variant_field(
    col, "x", status->mutable_view(), stream, cmr());

  // Row 0: x=INT32(7) → success; Row 1: x=INT32(42) → success; Row 2: no x → missing_path
  expect_status_values(*status, {ST_SUCCESS, ST_SUCCESS, ST_MISSING});
  // Output rows 0,1 valid; row 2 null
  EXPECT_EQ(got->null_count(), 1);
}

TEST_F(GetVariantFieldStatusTest, MissingKeyProducesMissingPathStatus)
{
  // Missing key → missing_path status
  auto col    = make_apache_variant(avf::object_primitive);
  auto stream = cudf::test::get_default_stream();

  auto status = make_status_buffer(cudf::column_view{col}.size());
  auto got    = cudf::io::parquet::experimental::get_variant_field(
    col, "no_such_field", status->mutable_view(), stream, cmr());

  expect_status_values(*status, {ST_MISSING});
  EXPECT_EQ(got->null_count(), 1);
}

TEST_F(GetVariantFieldStatusTest, VariantNullPreservedWithStatus)
{
  // VARIANT null terminal value → variant_null status, preserved bytes (non-null output)
  // Build a single-row VARIANT: object {null_field: VARIANT_NULL}
  // metadata: {null_field}, value: object wrapping NULLVAL primitive
  auto const m = build_metadata({"null_field"});
  auto const v = build_single_field_object(/*fid=*/0, enc_null());
  auto col     = wrap_single_variant(m, v);
  auto stream  = cudf::test::get_default_stream();

  auto status = make_status_buffer(cudf::column_view{col}.size());
  auto got    = cudf::io::parquet::experimental::get_variant_field(
    col, "null_field", status->mutable_view(), stream, cmr());

  expect_status_values(*status, {ST_VNULL});
  // With status requested, the VARIANT null bytes are preserved (output is NOT SQL null)
  EXPECT_EQ(got->null_count(), 0);
  auto const null_bytes = enc_null();
  cudf::test::lists_column_wrapper<uint8_t> expected_bytes{{null_bytes.begin(), null_bytes.end()}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected_bytes);
}

TEST_F(GetVariantFieldStatusTest, VariantNullReturnedAsBytesWithoutStatus)
{
  // Without status_out, VARIANT null is returned as bytes (non-null list row), same as with status.
  // Only cast_variant turns a VARIANT null blob into a SQL null.
  auto const m = build_metadata({"null_field"});
  auto const v = build_single_field_object(/*fid=*/0, enc_null());
  auto col     = wrap_single_variant(m, v);
  auto stream  = cudf::test::get_default_stream();

  // No status_out: get_variant_field returns the VARIANT null bytes as a non-null list row.
  auto got =
    cudf::io::parquet::experimental::get_variant_field(col, "null_field", std::nullopt, stream);
  EXPECT_EQ(got->null_count(), 0);
  EXPECT_EQ(got->size(), 1);
  auto const null_bytes = enc_null();
  cudf::test::lists_column_wrapper<uint8_t> expected_bytes{{null_bytes.begin(), null_bytes.end()}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected_bytes);
}

TEST_F(GetVariantFieldStatusTest, MalformedMetadataProducesMalformedStatus)
{
  // Malformed metadata → malformed_variant status
  std::vector<uint8_t> const bad_meta = {0x02};  // too short / version ≠ 1
  std::vector<uint8_t> const val      = {0x14, 0x07, 0x00, 0x00, 0x00};
  auto col                            = wrap_single_variant(bad_meta, val);
  auto stream                         = cudf::test::get_default_stream();

  auto status = make_status_buffer(cudf::column_view{col}.size());
  auto got    = cudf::io::parquet::experimental::get_variant_field(
    col, "x", status->mutable_view(), stream, cmr());

  expect_status_values(*status, {ST_MALFORMED});
  EXPECT_EQ(got->null_count(), 1);
}

TEST_F(GetVariantFieldStatusTest, VariantNullBeforeEndIsMissingPath)
{
  // VARIANT null before end of a nested path → missing_path
  // Object {a: VARIANT_NULL}; path "$.a.b" should be missing_path (null intermediate)
  auto const m = build_metadata({"a"});
  auto const v = build_single_field_object(/*fid=*/0, enc_null());
  auto col     = wrap_single_variant(m, v);
  auto stream  = cudf::test::get_default_stream();

  auto status = make_status_buffer(cudf::column_view{col}.size());
  auto got    = cudf::io::parquet::experimental::get_variant_field(
    col, "$.a.b", status->mutable_view(), stream, cmr());

  expect_status_values(*status, {ST_MISSING});
  EXPECT_EQ(got->null_count(), 1);
}

TEST_F(GetVariantFieldStatusTest, MixedRows)
{
  // Mixed rows: success / variant_null / malformed / SQL null
  auto stream = cudf::test::get_default_stream();

  auto const dict = build_metadata({"x"});

  // Row 0: {x: INT32(5)}  → success
  auto const v0 = build_single_field_object(/*fid=*/0, enc_int32(5));
  // Row 1: {x: NULLVAL}   → variant_null
  auto const v1 = build_single_field_object(/*fid=*/0, enc_null());
  // Row 2: object references field id 0, but the dictionary is empty → malformed_variant.
  // locate_object_field resolves field ids to names directly (no separate dictionary lookup for
  // "x" up front), so an out-of-range id is caught while parsing the object itself, rather than
  // short-circuiting to missing_path before the object is ever examined.
  auto const m2 = build_metadata({});
  auto const v2 = build_single_field_object(/*fid=*/0, enc_int32(0));  // fid 0 but dict empty
  // Row 3: SQL null        → row_null status (status column is always non-nullable)
  auto const v3 = enc_int32(0);

  cudf::test::lists_column_wrapper<uint8_t> meta{{dict.begin(), dict.end()},
                                                 {dict.begin(), dict.end()},
                                                 {m2.begin(), m2.end()},
                                                 {dict.begin(), dict.end()}};
  cudf::test::lists_column_wrapper<uint8_t> val{
    {v0.begin(), v0.end()}, {v1.begin(), v1.end()}, {v2.begin(), v2.end()}, {v3.begin(), v3.end()}};
  // Row 3 is SQL null
  cudf::test::structs_column_wrapper col{{meta, val}, std::vector<bool>{true, true, true, false}};

  auto status = make_status_buffer(cudf::column_view{col}.size());
  auto got    = cudf::io::parquet::experimental::get_variant_field(
    col, "x", status->mutable_view(), stream, cmr());

  ASSERT_EQ(status->null_count(), 0);
  expect_status_values(*status, {ST_SUCCESS, ST_VNULL, ST_MALFORMED, ST_ROW_NULL});

  // Row 0: valid (INT32 bytes), Row 1: valid (VARIANT null bytes preserved), Row 2+3: null
  EXPECT_EQ(got->null_count(), 2);
}

TEST_F(GetVariantFieldStatusTest, EmptyInput)
{
  // Empty input → empty status column
  auto const stream  = cudf::test::get_default_stream();
  auto const variant = cudf::empty_like(make_xyz_three_row_variant());

  auto status = make_status_buffer(variant->size());
  auto got    = cudf::io::parquet::experimental::get_variant_field(
    *variant, "x", status->mutable_view(), stream, cmr());

  EXPECT_EQ(status->size(), 0);
  EXPECT_EQ(got->size(), 0);
}

struct CastVariantStatusTest : public cudf::test::BaseFixture {};

namespace {

inline cudf::test::lists_column_wrapper<uint8_t> make_value_col(std::vector<uint8_t> const& bytes)
{
  return cudf::test::lists_column_wrapper<uint8_t>(bytes.begin(), bytes.end());
}

}  // namespace

TEST_F(CastVariantStatusTest, SuccessProducesSuccessStatus)
{
  // Success → success status
  auto stream = cudf::test::get_default_stream();
  auto values = make_value_col(enc_int32(42));
  auto status = make_status_buffer(cudf::column_view{values}.size());
  auto got    = cudf::io::parquet::experimental::cast_variant(
    values, cudf::data_type{cudf::type_id::INT32}, status->mutable_view(), stream, cmr());

  expect_status_values(*status, {ST_SUCCESS});
  cudf::test::fixed_width_column_wrapper<int32_t> expected{42};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(CastVariantStatusTest, VariantNullProducesVariantNullStatus)
{
  // VARIANT null → variant_null status
  auto stream = cudf::test::get_default_stream();
  auto values = make_value_col(enc_null());
  auto status = make_status_buffer(cudf::column_view{values}.size());
  auto got    = cudf::io::parquet::experimental::cast_variant(
    values, cudf::data_type{cudf::type_id::INT32}, status->mutable_view(), stream, cmr());

  expect_status_values(*status, {ST_VNULL});
  EXPECT_EQ(got->null_count(), 1);
}

TEST_F(CastVariantStatusTest, TypeMismatchStatus)
{
  // Type mismatch → type_mismatch status
  auto stream = cudf::test::get_default_stream();
  auto values = make_value_col(enc_int8(5));  // INT8 cast to INT32 target → mismatch
  auto status = make_status_buffer(cudf::column_view{values}.size());
  auto got    = cudf::io::parquet::experimental::cast_variant(
    values, cudf::data_type{cudf::type_id::INT32}, status->mutable_view(), stream, cmr());

  expect_status_values(*status, {ST_MISMATCH});
  EXPECT_EQ(got->null_count(), 1);
}

TEST_F(CastVariantStatusTest, SqlNullInputProducesRowNullStatus)
{
  // SQL-null input (null list row) → row_null status (status column is always non-nullable)
  auto stream = cudf::test::get_default_stream();

  // Build the values list<uint8> column directly (two rows), then mask row 1 null.
  auto b0 = enc_int32(42);
  auto b1 = enc_int32(0);
  // offsets: 0, b0.size(), b0.size()+b1.size()
  std::vector<int32_t> offsets{
    0, static_cast<int32_t>(b0.size()), static_cast<int32_t>(b0.size() + b1.size())};
  std::vector<uint8_t> flat;
  flat.insert(flat.end(), b0.begin(), b0.end());
  flat.insert(flat.end(), b1.begin(), b1.end());
  auto offs_col =
    cudf::test::fixed_width_column_wrapper<int32_t>(offsets.begin(), offsets.end()).release();
  auto data_col =
    cudf::test::fixed_width_column_wrapper<uint8_t>(flat.begin(), flat.end()).release();
  auto values_col =
    cudf::make_lists_column(2,
                            std::move(offs_col),
                            std::move(data_col),
                            0,
                            cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  // Mask row 1 SQL null
  auto null_mask = cudf::create_null_mask(2, cudf::mask_state::ALL_VALID, stream, cmr());
  cudf::set_null_mask(null_mask.data(), 1, 2, false);
  stream.sync();
  values_col->set_null_mask(std::move(null_mask), 1);

  auto status = make_status_buffer(values_col->size());
  auto got    = cudf::io::parquet::experimental::cast_variant(values_col->view(),
                                                           cudf::data_type{cudf::type_id::INT32},
                                                           status->mutable_view(),
                                                           stream,
                                                           cmr());

  // Row 0: success; row 1: row_null (status column is always non-nullable)
  ASSERT_EQ(status->null_count(), 0);
  expect_status_values(*status, {ST_SUCCESS, ST_ROW_NULL});
  EXPECT_EQ(got->null_count(), 1);
}

TEST_F(CastVariantStatusTest, IncomingStatusPropagation)
{
  // Incoming status propagation: non-success upstream → propagated status. `status` is an in-out
  // parameter, so the incoming values (as if from a prior get_variant_field call) are seeded into
  // the same buffer that receives the final per-row status.
  auto stream = cudf::test::get_default_stream();

  // 3 rows: success, missing_path, variant_null (from a prior get_variant_field)
  // The values column: row 0 = INT32(7), rows 1+2 = anything (won't be decoded for non-success)
  std::vector<std::vector<uint8_t>> const val_rows{enc_int32(7), enc_int32(0), enc_null()};
  auto col =
    wrap_multi_row_variant(std::vector<std::vector<uint8_t>>(3, build_metadata({})), val_rows);
  auto const values = cudf::structs_column_view{col}.get_sliced_child(1, stream);

  // Seed the in-out status buffer with the incoming values: {success, missing_path, variant_null}
  cudf::test::fixed_width_column_wrapper<uint8_t> status_w({ST_SUCCESS, ST_MISSING, ST_VNULL});
  auto status = status_w.release();

  auto got = cudf::io::parquet::experimental::cast_variant(
    values, cudf::data_type{cudf::type_id::INT32}, status->mutable_view(), stream, cmr());

  // Row 0: success (decoded), Row 1: missing_path (propagated), Row 2: variant_null (propagated)
  expect_status_values(*status, {ST_SUCCESS, ST_MISSING, ST_VNULL});
  cudf::test::fixed_width_column_wrapper<int32_t> expected({7, 0, 0}, {true, false, false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(CastVariantStatusTest, IncomingRowNullStatusProducesRowNullStatus)
{
  // Incoming row_null status → null output and row_null status for that row.
  // The status column produced by get_variant_field is non-nullable; SQL-null rows carry row_null.
  auto stream = cudf::test::get_default_stream();

  std::vector<std::vector<uint8_t>> const val_rows{enc_int32(7), enc_int32(1)};
  auto col =
    wrap_multi_row_variant(std::vector<std::vector<uint8_t>>(2, build_metadata({})), val_rows);
  auto const values = cudf::structs_column_view{col}.get_sliced_child(1, stream);

  // Seed the in-out status buffer: row 0 = success, row 1 = row_null (as produced by
  // get_variant_field; the status column is always non-nullable).
  cudf::test::fixed_width_column_wrapper<uint8_t> status_w({ST_SUCCESS, ST_ROW_NULL});
  auto status = status_w.release();

  auto got = cudf::io::parquet::experimental::cast_variant(
    values, cudf::data_type{cudf::type_id::INT32}, status->mutable_view(), stream, cmr());

  ASSERT_EQ(status->null_count(), 0);
  expect_status_values(*status, {ST_SUCCESS, ST_ROW_NULL});

  cudf::test::fixed_width_column_wrapper<int32_t> expected({7, 0}, {true, false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(CastVariantStatusTest, BoolStatusTracking)
{
  // Status for bool target
  auto stream = cudf::test::get_default_stream();

  // 3 rows: bool_true (success), null (variant_null), int32 (type_mismatch)
  std::vector<std::vector<uint8_t>> const val_rows{enc_bool(true), enc_null(), enc_int32(1)};
  auto col =
    wrap_multi_row_variant(std::vector<std::vector<uint8_t>>(3, build_metadata({})), val_rows);
  auto values = cudf::structs_column_view{col}.get_sliced_child(1, stream);

  auto status = make_status_buffer(values.size());
  auto got    = cudf::io::parquet::experimental::cast_variant(
    values, cudf::data_type{cudf::type_id::BOOL8}, status->mutable_view(), stream, cmr());

  expect_status_values(*status, {ST_SUCCESS, ST_VNULL, ST_MISMATCH});
  cudf::test::fixed_width_column_wrapper<bool> expected({true, false, false}, {true, false, false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(CastVariantStatusTest, DecimalStatusTracking)
{
  // A decode, a variant null, a non-decimal primitive, an overflow, and the two malformed forms.
  constexpr auto expected_scale = numeric::scale_type{-2};
  auto stream                   = cudf::test::get_default_stream();

  auto truncated_payload = enc_decimal8(1234, 2);
  truncated_payload.pop_back();

  std::vector<std::vector<uint8_t>> const val_rows{
    enc_decimal4(1234, 2),           // success
    enc_null(),                      // variant_null
    enc_int32(1234),                 // type_mismatch (recognized non-decimal primitive)
    enc_decimal8(1234567890123, 2),  // overflow (does not fit an int32 representation)
    enc_decimal4(1234, 39),          // malformed (scale above the spec maximum)
    truncated_payload};              // malformed (unscaled payload shorter than the width implies)
  auto col =
    wrap_multi_row_variant(std::vector<std::vector<uint8_t>>(6, build_metadata({})), val_rows);
  auto values = cudf::structs_column_view{col}.get_sliced_child(1, stream);

  auto status = make_status_buffer(values.size());
  auto got    = cudf::io::parquet::experimental::cast_variant(
    values,
    cudf::data_type{cudf::type_id::DECIMAL32, expected_scale},
    status->mutable_view(),
    stream,
    cmr());

  expect_status_values(
    *status, {ST_SUCCESS, ST_VNULL, ST_MISMATCH, ST_OVERFLOW, ST_MALFORMED, ST_MALFORMED});
  cudf::test::fixed_point_column_wrapper<int32_t> expected{
    {1234, 0, 0, 0, 0, 0}, {true, false, false, false, false, false}, expected_scale};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(CastVariantStatusTest, StringStatusTracking)
{
  // Status for string target: short_string, variant_null, type_mismatch, malformed long_string,
  // truncated short_string, and unrecognized primitive id.
  auto stream = cudf::test::get_default_stream();

  // A SHORT_STRING header that claims 5 bytes of content but provides none.
  std::vector<uint8_t> const truncated_short_string{make_variant_short_string_header(5)};

  // An unrecognized primitive type id (0x3F maps to the value_header field of a PRIMITIVE byte
  // and does not correspond to any defined primitive_type enum value).
  std::vector<uint8_t> const unknown_primitive_id{
    make_variant_header(variant_basic_type::PRIMITIVE, 0x3F)};

  std::vector<std::vector<uint8_t>> const val_rows{
    enc_short_string("hi"),  // success
    enc_null(),              // variant_null
    enc_int32(5),            // type_mismatch (recognized non-string primitive)
    // malformed long_string: header + declares 10 bytes but only 2 present
    {make_variant_primitive(cudf::io::parquet::experimental::variant_primitive_type::LONG_STRING),
     0x0A,
     0x00,
     0x00,
     0x00,
     'a',
     'b'},
    truncated_short_string,  // malformed: SHORT_STRING with truncated payload
    unknown_primitive_id,    // malformed: unrecognized primitive id
  };
  auto col =
    wrap_multi_row_variant(std::vector<std::vector<uint8_t>>(6, build_metadata({})), val_rows);
  auto values = cudf::structs_column_view{col}.get_sliced_child(1, stream);

  auto status = make_status_buffer(values.size());
  auto got    = cudf::io::parquet::experimental::cast_variant(
    values, cudf::data_type{cudf::type_id::STRING}, status->mutable_view(), stream, cmr());

  expect_status_values(
    *status, {ST_SUCCESS, ST_VNULL, ST_MISMATCH, ST_MALFORMED, ST_MALFORMED, ST_MALFORMED});
  EXPECT_EQ(got->null_count(), 5);  // all but row 0 are null
}

TEST_F(CastVariantStatusTest, EmptyInput)
{
  // Empty input → empty status column
  auto const stream = cudf::test::get_default_stream();
  auto const values =
    cudf::empty_like(cudf::structs_column_view{make_xyz_three_row_variant()}.child(1));
  auto status = make_status_buffer(values->size());
  auto got    = cudf::io::parquet::experimental::cast_variant(
    *values, cudf::data_type{cudf::type_id::INT32}, status->mutable_view(), stream, cmr());

  EXPECT_EQ(status->size(), 0);
  EXPECT_EQ(got->size(), 0);
}

struct ExtractVariantFieldStatusTest : public cudf::test::BaseFixture {};

TEST_F(ExtractVariantFieldStatusTest, SuccessStatus)
{
  // Success path: object {x: INT32(7)} extracted as INT32
  auto col    = make_xyz_three_row_variant();
  auto stream = cudf::test::get_default_stream();

  auto status = make_status_buffer(cudf::column_view{col}.size());
  auto got    = cudf::io::parquet::experimental::extract_variant_field(
    col, "x", cudf::data_type{cudf::type_id::INT32}, status->mutable_view(), stream, cmr());

  // Rows 0,1 have x as INT32 → success; row 2 has no x → missing_path
  expect_status_values(*status, {ST_SUCCESS, ST_SUCCESS, ST_MISSING});
  cudf::test::fixed_width_column_wrapper<int32_t> expected({7, 42, 0}, {true, true, false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(ExtractVariantFieldStatusTest, SqlNullInputProducesRowNullStatus)
{
  // SQL null input → row_null status (status column is always non-nullable)
  cudf::test::lists_column_wrapper<uint8_t> meta{{0x01, 0x01, 0x00, 0x01, 'x'}};
  cudf::test::lists_column_wrapper<uint8_t> val{{0x14, 0x07, 0x00, 0x00, 0x00}};
  cudf::test::structs_column_wrapper col{{meta, val}, std::vector<bool>{false}};

  auto stream = cudf::test::get_default_stream();
  auto status = make_status_buffer(cudf::column_view{col}.size());
  auto got    = cudf::io::parquet::experimental::extract_variant_field(
    col, "x", cudf::data_type{cudf::type_id::INT32}, status->mutable_view(), stream, cmr());

  expect_status_values(*status, {ST_ROW_NULL});
  EXPECT_EQ(got->null_count(), 1);
}

TEST_F(ExtractVariantFieldStatusTest, VariantNullStatus)
{
  // VARIANT null → variant_null status (from extraction phase)
  auto const m = build_metadata({"f"});
  auto const v = build_single_field_object(/*fid=*/0, enc_null());
  auto col     = wrap_single_variant(m, v);
  auto stream  = cudf::test::get_default_stream();

  auto status = make_status_buffer(cudf::column_view{col}.size());
  auto got    = cudf::io::parquet::experimental::extract_variant_field(
    col, "f", cudf::data_type{cudf::type_id::INT32}, status->mutable_view(), stream, cmr());

  expect_status_values(*status, {ST_VNULL});
  EXPECT_EQ(got->null_count(), 1);
}

TEST_F(ExtractVariantFieldStatusTest, TypeMismatchStatus)
{
  // Type mismatch: field exists but is a string, requested as INT32
  auto const m = build_metadata({"s"});
  auto const v = build_single_field_object(/*fid=*/0, enc_short_string("hello"));
  auto col     = wrap_single_variant(m, v);
  auto stream  = cudf::test::get_default_stream();

  auto status = make_status_buffer(cudf::column_view{col}.size());
  auto got    = cudf::io::parquet::experimental::extract_variant_field(
    col, "s", cudf::data_type{cudf::type_id::INT32}, status->mutable_view(), stream, cmr());

  expect_status_values(*status, {ST_MISMATCH});
  EXPECT_EQ(got->null_count(), 1);
}

TEST_F(ExtractVariantFieldStatusTest, MissingNestedPathStatus)
{
  // Missing path for a multi-step path
  auto col    = make_apache_variant(avf::object_nested);
  auto stream = cudf::test::get_default_stream();

  auto status = make_status_buffer(cudf::column_view{col}.size());
  auto got =
    cudf::io::parquet::experimental::extract_variant_field(col,
                                                           "$.species.nope",
                                                           cudf::data_type{cudf::type_id::STRING},
                                                           status->mutable_view(),
                                                           stream,
                                                           cmr());

  expect_status_values(*status, {ST_MISSING});
  EXPECT_EQ(got->null_count(), 1);
}

// The batched status columns are checked against the single-path ones for every path of every case
// in expect_matches_looped_get; the cases here pin down the values that agreement rests on

struct GetVariantFieldsStatusTest : public cudf::test::BaseFixture {};

TEST_F(GetVariantFieldsStatusTest, FailedPrefixReasonReachesItsWholeSubtree)
{
  // "$.a" is a VARIANT null, so the paths below it are missing_path rather than the malformed
  // status that probing the empty value they inherit would give
  auto const m      = build_metadata({"a"});
  auto const v      = build_single_field_object(/*fid=*/0, enc_null());
  auto const col    = wrap_single_variant(m, v);
  auto const stream = cudf::test::get_default_stream();

  std::vector<std::string_view> const paths{"$.a", "$.a.b", "$.a.b.c", "$.a[0]"};
  status_buffers status{paths.size(), cudf::column_view{col}.size()};
  auto const got = expns::get_variant_fields(col, paths, status.views, stream, cmr());

  ASSERT_EQ(got->num_columns(), 4);
  expect_path_statuses(paths, status, {{ST_VNULL}, {ST_MISSING}, {ST_MISSING}, {ST_MISSING}});
}

TEST_F(GetVariantFieldsStatusTest, StatusColumnCountMismatchThrows)
{
  auto const col = make_xyz_three_row_variant();
  std::vector<std::string_view> const paths{"x", "y"};
  status_buffers too_few{1, cudf::column_view{col}.size()};
  EXPECT_THROW(static_cast<void>(expns::get_variant_fields(
                 col, paths, too_few.views, cudf::test::get_default_stream(), cmr())),
               std::invalid_argument);
}

struct ExtractVariantFieldsStatusTest : public cudf::test::BaseFixture {};

TEST_F(ExtractVariantFieldsStatusTest, CastStatusReachesBatchedOutput)
{
  auto const col    = make_xyz_three_row_variant();
  auto const stream = cudf::test::get_default_stream();

  // "y" as INT32 is a type mismatch where it resolves, so the cast's own status has to reach the
  // batched output too
  std::vector<std::string_view> const paths{"x", "y", "nope"};
  std::vector<cudf::data_type> const types{cudf::data_type{cudf::type_id::INT32},
                                           cudf::data_type{cudf::type_id::INT32},
                                           cudf::data_type{cudf::type_id::STRING}};

  status_buffers status{paths.size(), cudf::column_view{col}.size()};
  auto const got = expns::extract_variant_fields(col, paths, types, status.views, stream, cmr());

  ASSERT_EQ(got->num_columns(), 3);
  expect_path_statuses(paths,
                       status,
                       {{ST_SUCCESS, ST_SUCCESS, ST_MISSING},
                        {ST_MISMATCH, ST_MISSING, ST_MISMATCH},
                        {ST_MISSING, ST_MISSING, ST_MISSING}});
}

namespace {

// A list<uint8> column of VARIANT value blobs, one per row, with optional row validity.
std::unique_ptr<cudf::column> make_value_rows(std::vector<std::vector<uint8_t>> const& rows,
                                              std::vector<bool> const& validity = {})
{
  auto const n = static_cast<cudf::size_type>(rows.size());
  std::vector<int32_t> offsets(n + 1, 0);
  std::vector<uint8_t> flat;
  for (cudf::size_type i = 0; i < n; ++i) {
    flat.insert(flat.end(), rows[i].begin(), rows[i].end());
    offsets[i + 1] = static_cast<int32_t>(flat.size());
  }
  auto offs =
    cudf::test::fixed_width_column_wrapper<int32_t>(offsets.begin(), offsets.end()).release();
  auto data = cudf::test::fixed_width_column_wrapper<uint8_t>(flat.begin(), flat.end()).release();
  if (validity.empty()) {
    return cudf::make_lists_column(n,
                                   std::move(offs),
                                   std::move(data),
                                   0,
                                   cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  }
  auto [mask, null_count] = cudf::test::detail::make_null_mask(validity.begin(), validity.end());
  return cudf::make_lists_column(n, std::move(offs), std::move(data), null_count, std::move(mask));
}

// A mutable UINT8 status column holding `values`.
std::unique_ptr<cudf::column> make_status_rows(std::vector<uint8_t> const& values)
{
  return cudf::test::fixed_width_column_wrapper<uint8_t>(values.begin(), values.end()).release();
}

std::vector<uint8_t> enc_int32_truncated()
{
  // An INT32 header with two of its four payload bytes
  return {make_variant_primitive(variant_primitive_type::INT32), 0x01, 0x02};
}

std::vector<uint8_t> enc_unknown_primitive()
{
  // Type ID 63 is not a VARIANT primitive type
  return {make_variant_header(variant_basic_type::PRIMITIVE, 63), 0x00};
}

}  // namespace

struct CastVariantIntegerTest : public cudf::test::BaseFixture {};

TEST_F(CastVariantIntegerTest, EveryWidthDecodesToInt64)
{
  auto const stream = cudf::test::get_default_stream();
  auto const values = make_value_rows({enc_int8(-5),
                                       enc_int16(-300),
                                       enc_int32(70000),
                                       enc_int64(int64_t{1} << 40),
                                       enc_int64(std::numeric_limits<int64_t>::min())});
  auto status       = make_status_buffer(values->size());
  auto const got    = expns::cast_variant_integer(
    *values, cudf::data_type{cudf::type_id::INT64}, status->mutable_view(), stream, cmr());

  cudf::test::fixed_width_column_wrapper<int64_t> expected{int64_t{-5},
                                                           int64_t{-300},
                                                           int64_t{70000},
                                                           int64_t{1} << 40,
                                                           std::numeric_limits<int64_t>::min()};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
  expect_status_values(*status, {ST_SUCCESS, ST_SUCCESS, ST_SUCCESS, ST_SUCCESS, ST_SUCCESS});
}

TEST_F(CastVariantIntegerTest, NarrowTargetsReportOverflow)
{
  auto const stream = cudf::test::get_default_stream();
  auto const values = make_value_rows({enc_int8(127),
                                       enc_int16(128),
                                       enc_int16(-128),
                                       enc_int32(-129),
                                       enc_int64(5),
                                       enc_int64(int64_t{1} << 40)});
  auto const cast   = [&](cudf::type_id target) {
    auto status = make_status_buffer(values->size());
    auto got    = expns::cast_variant_integer(
      *values, cudf::data_type{target}, status->mutable_view(), stream, cmr());
    return std::pair{std::move(got), std::move(status)};
  };

  {
    auto const [got, status] = cast(cudf::type_id::INT8);
    cudf::test::fixed_width_column_wrapper<int8_t> expected{
      {127, 0, -128, 0, 5, 0}, {true, false, true, false, true, false}};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
    expect_status_values(
      *status, {ST_SUCCESS, ST_OVERFLOW, ST_SUCCESS, ST_OVERFLOW, ST_SUCCESS, ST_OVERFLOW});
  }
  {
    auto const [got, status] = cast(cudf::type_id::INT16);
    cudf::test::fixed_width_column_wrapper<int16_t> expected{{127, 128, -128, -129, 5, 0},
                                                             {true, true, true, true, true, false}};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
    expect_status_values(*status,
                         {ST_SUCCESS, ST_SUCCESS, ST_SUCCESS, ST_SUCCESS, ST_SUCCESS, ST_OVERFLOW});
  }
  {
    auto const [got, status] = cast(cudf::type_id::INT32);
    cudf::test::fixed_width_column_wrapper<int32_t> expected{{127, 128, -128, -129, 5, 0},
                                                             {true, true, true, true, true, false}};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
  }
  {
    // Without a status column the overflowing rows are still null
    auto const got = expns::cast_variant_integer(
      *values, cudf::data_type{cudf::type_id::INT8}, std::nullopt, stream);
    EXPECT_EQ(got->null_count(), 3);
  }
}

TEST_F(CastVariantIntegerTest, NonIntegerRowsMatchCastVariantStatuses)
{
  auto const stream = cudf::test::get_default_stream();
  std::vector<std::vector<uint8_t>> const rows{enc_null(),
                                               enc_short_string("12"),
                                               enc_float64(1.5),
                                               enc_bool(true),
                                               enc_decimal4(1234, 2),
                                               build_sequential_int32_object(1),
                                               enc_unknown_primitive(),
                                               {},
                                               enc_int32_truncated()};
  auto const values = make_value_rows(rows);

  auto status    = make_status_buffer(values->size());
  auto const got = expns::cast_variant_integer(
    *values, cudf::data_type{cudf::type_id::INT64}, status->mutable_view(), stream, cmr());
  EXPECT_EQ(got->null_count(), values->size());
  expect_status_values(*status,
                       {ST_VNULL,
                        ST_MISMATCH,
                        ST_MISMATCH,
                        ST_MISMATCH,
                        ST_MISMATCH,
                        ST_MISMATCH,
                        ST_MALFORMED,
                        ST_MALFORMED,
                        ST_MALFORMED});

  // The exact-width cast gives the same statuses for every row but the last, which is an integer:
  // a truncated INT32 is malformed here but a type mismatch for an INT64 target there
  auto exact_status = make_status_buffer(values->size());
  static_cast<void>(expns::cast_variant(
    *values, cudf::data_type{cudf::type_id::INT64}, exact_status->mutable_view(), stream, cmr()));
  auto const n = values->size();
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(cudf::slice(*status, {0, n - 1}).front(),
                                 cudf::slice(*exact_status, {0, n - 1}).front());
  expect_status_values(cudf::slice(*exact_status, {n - 1, n}).front(), {ST_MISMATCH});
}

TEST_F(CastVariantIntegerTest, PriorStatusAndNullRowsArePropagated)
{
  auto const stream = cudf::test::get_default_stream();
  auto const values =
    make_value_rows({enc_int8(1), enc_int16(2), enc_int32(3), enc_int64(4), enc_int8(5)},
                    {true, true, false, true, true});
  // Row 1 was missing at extraction and row 3 malformed; the cast must not decode them
  auto status    = make_status_rows({ST_SUCCESS, ST_MISSING, ST_SUCCESS, ST_MALFORMED, ST_SUCCESS});
  auto const got = expns::cast_variant_integer(
    *values, cudf::data_type{cudf::type_id::INT32}, status->mutable_view(), stream, cmr());

  cudf::test::fixed_width_column_wrapper<int32_t> expected{{1, 0, 0, 0, 5},
                                                           {true, false, false, false, true}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
  expect_status_values(*status, {ST_SUCCESS, ST_MISSING, ST_ROW_NULL, ST_MALFORMED, ST_SUCCESS});
}

TEST_F(CastVariantIntegerTest, AfterGetVariantField)
{
  auto const stream = cudf::test::get_default_stream();
  auto const keys   = make_numeric_keys(1);
  auto const meta   = build_metadata(keys);
  auto const col    = wrap_multi_row_variant(
    {meta, meta, meta}, {build_sequential_int32_object(1), enc_int8(7), enc_null()});

  auto status = make_status_buffer(3);
  auto const field =
    expns::get_variant_field(col, "$." + keys[0], status->mutable_view(), stream, cmr());
  auto const got = expns::cast_variant_integer(
    *field, cudf::data_type{cudf::type_id::INT64}, status->mutable_view(), stream, cmr());

  // Row 0 holds the field; rows 1 and 2 are not objects, so the path is missing there
  EXPECT_EQ(got->size(), 3);
  EXPECT_EQ(got->null_count(), 2);
  expect_status_values(*status, {ST_SUCCESS, ST_MISSING, ST_MISSING});
}

TEST_F(CastVariantIntegerTest, SlicedMultiBlockInput)
{
  auto const stream                  = cudf::test::get_default_stream();
  constexpr cudf::size_type num_rows = 3000;
  std::vector<std::vector<uint8_t>> rows;
  std::vector<int64_t> expected_values;
  for (cudf::size_type i = 0; i < num_rows; ++i) {
    switch (i % 4) {
      case 0: rows.push_back(enc_int8(static_cast<int8_t>(i % 100))); break;
      case 1: rows.push_back(enc_int16(static_cast<int16_t>(-i))); break;
      case 2: rows.push_back(enc_int32(i * 1000)); break;
      default: rows.push_back(enc_int64(int64_t{i} << 33)); break;
    }
    expected_values.push_back(i % 4 == 0   ? i % 100
                              : i % 4 == 1 ? -i
                              : i % 4 == 2 ? int64_t{i} * 1000
                                           : int64_t{i} << 33);
  }
  auto const values = make_value_rows(rows);
  auto const sliced = cudf::slice(*values, {1001, 2999}).front();
  auto const got    = expns::cast_variant_integer(
    sliced, cudf::data_type{cudf::type_id::INT64}, std::nullopt, stream);

  cudf::test::fixed_width_column_wrapper<int64_t> expected(expected_values.begin() + 1001,
                                                           expected_values.begin() + 2999);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(CastVariantIntegerTest, EmptyInput)
{
  auto const values = make_value_rows({});
  auto status       = make_status_buffer(0);
  auto const got    = expns::cast_variant_integer(*values,
                                               cudf::data_type{cudf::type_id::INT16},
                                               status->mutable_view(),
                                               cudf::test::get_default_stream(),
                                               cmr());
  EXPECT_EQ(got->size(), 0);
  EXPECT_EQ(got->type().id(), cudf::type_id::INT16);
}

TEST_F(CastVariantIntegerTest, RejectsInvalidArguments)
{
  auto const stream = cudf::test::get_default_stream();
  auto const values = make_value_rows({enc_int8(1), enc_int8(2)});
  for (auto const id : {cudf::type_id::FLOAT64,
                        cudf::type_id::UINT8,
                        cudf::type_id::UINT64,
                        cudf::type_id::STRING,
                        cudf::type_id::BOOL8,
                        cudf::type_id::DECIMAL64}) {
    SCOPED_TRACE(cudf::type_to_name(cudf::data_type{id}));
    EXPECT_THROW(static_cast<void>(
                   expns::cast_variant_integer(*values, cudf::data_type{id}, std::nullopt, stream)),
                 std::invalid_argument);
  }

  cudf::test::fixed_width_column_wrapper<int32_t> not_a_list{1, 2};
  EXPECT_THROW(static_cast<void>(expns::cast_variant_integer(
                 not_a_list, cudf::data_type{cudf::type_id::INT64}, std::nullopt, stream)),
               std::invalid_argument);

  auto short_status = make_status_buffer(1);
  EXPECT_THROW(
    static_cast<void>(expns::cast_variant_integer(
      *values, cudf::data_type{cudf::type_id::INT64}, short_status->mutable_view(), stream, cmr())),
    std::invalid_argument);
}

struct CountVariantStatusesTest : public cudf::test::BaseFixture {};

TEST_F(CountVariantStatusesTest, CountsEveryStatus)
{
  auto const status = make_status_rows({ST_SUCCESS,
                                        ST_SUCCESS,
                                        static_cast<uint8_t>(op_status::UNKNOWN_TYPE),
                                        ST_MISSING,
                                        ST_VNULL,
                                        ST_VNULL,
                                        ST_OVERFLOW,
                                        ST_ROW_NULL,
                                        ST_MALFORMED});
  auto const counts = expns::count_variant_statuses(*status, cudf::test::get_default_stream());
  EXPECT_EQ(counts, (std::vector<cudf::size_type>{2, 1, 1, 2, 0, 1, 1, 0, 1}));
}

TEST_F(CountVariantStatusesTest, MatchesGetVariantFieldStatus)
{
  auto const stream = cudf::test::get_default_stream();
  auto const keys   = make_numeric_keys(1);
  auto const meta   = build_metadata(keys);
  auto const col =
    wrap_multi_row_variant({meta, meta, meta, meta},
                           {build_sequential_int32_object(1), enc_int8(7), enc_null(), enc_int8(1)},
                           {true, true, true, false});
  auto status = make_status_buffer(4);
  static_cast<void>(
    expns::get_variant_field(col, "$." + keys[0], status->mutable_view(), stream, cmr()));
  auto const counts = expns::count_variant_statuses(*status, stream);
  EXPECT_EQ(counts, (std::vector<cudf::size_type>{1, 1, 2, 0, 0, 0, 0, 0, 0}));
}

TEST_F(CountVariantStatusesTest, ManyBlocks)
{
  constexpr cudf::size_type num_rows = 1'000'003;
  std::vector<uint8_t> values(num_rows);
  for (cudf::size_type i = 0; i < num_rows; ++i) {
    values[i] = static_cast<uint8_t>(i % expns::num_variant_operation_statuses);
  }
  auto const status = make_status_rows(values);
  auto const counts = expns::count_variant_statuses(*status, cudf::test::get_default_stream());
  constexpr auto num_statuses = expns::num_variant_operation_statuses;
  std::vector<cudf::size_type> expected(num_statuses, num_rows / num_statuses);
  for (cudf::size_type s = 0; s < num_rows % num_statuses; ++s) {
    ++expected[s];
  }
  EXPECT_EQ(counts, expected);

  // A slice counts only its own rows: rows 5 to 22 hold every status twice
  auto const sliced = cudf::slice(*status, {5, 23}).front();
  EXPECT_EQ(expns::count_variant_statuses(sliced, cudf::test::get_default_stream()),
            std::vector<cudf::size_type>(num_statuses, 2));
}

TEST_F(CountVariantStatusesTest, EmptyInput)
{
  auto const status = make_status_rows({});
  EXPECT_EQ(expns::count_variant_statuses(*status, cudf::test::get_default_stream()),
            std::vector<cudf::size_type>(expns::num_variant_operation_statuses, 0));
}

TEST_F(CountVariantStatusesTest, RejectsInvalidInput)
{
  auto const stream       = cudf::test::get_default_stream();
  auto const not_a_status = make_status_rows({ST_SUCCESS, 9});
  EXPECT_THROW(static_cast<void>(expns::count_variant_statuses(*not_a_status, stream)),
               std::invalid_argument);

  cudf::test::fixed_width_column_wrapper<int8_t> wrong_type{0, 1};
  EXPECT_THROW(static_cast<void>(expns::count_variant_statuses(wrong_type, stream)),
               std::invalid_argument);

  cudf::test::fixed_width_column_wrapper<uint8_t> nullable{{0, 1}, {true, false}};
  EXPECT_THROW(static_cast<void>(expns::count_variant_statuses(nullable, stream)),
               std::invalid_argument);
}

namespace {

// A primitive blob of type `type` with `payload` bytes after its header
std::vector<uint8_t> enc_primitive(uint8_t type_id, std::vector<uint8_t> const& payload = {})
{
  std::vector<uint8_t> out{make_variant_header(variant_basic_type::PRIMITIVE, type_id)};
  out.insert(out.end(), payload.begin(), payload.end());
  return out;
}

std::vector<uint8_t> enc_fixed(variant_primitive_type type, uint64_t bits, int width)
{
  std::vector<uint8_t> out{make_variant_primitive(type)};
  append_le(out, bits, width);
  return out;
}

std::vector<uint8_t> enc_float32(float v)
{
  return enc_fixed(variant_primitive_type::FLOAT32, std::bit_cast<uint32_t>(v), 4);
}

std::vector<uint8_t> enc_uuid() { return enc_primitive(20, std::vector<uint8_t>(16, 0xab)); }

std::vector<uint8_t> enc_binary(std::size_t size)
{
  std::vector<uint8_t> out{make_variant_primitive(variant_primitive_type::BINARY)};
  append_le(out, size, 4);
  out.insert(out.end(), size, 0x5a);
  return out;
}

// An object of (field id, value) pairs with 1-byte ids and 4-byte offsets. The ids must be given in
// the order of their names
std::vector<uint8_t> enc_object(std::vector<std::pair<uint8_t, std::vector<uint8_t>>> const& fields)
{
  // value_header: field_offset_size - 1 = 3, field_id_size - 1 = 0, is_large = 0
  std::vector<uint8_t> out{make_variant_header(variant_basic_type::OBJECT, 3),
                           static_cast<uint8_t>(fields.size())};
  for (auto const& field : fields) {
    out.push_back(field.first);
  }
  uint32_t offset = 0;
  for (auto const& field : fields) {
    append_le(out, offset, 4);
    offset += static_cast<uint32_t>(field.second.size());
  }
  append_le(out, offset, 4);
  for (auto const& field : fields) {
    out.insert(out.end(), field.second.begin(), field.second.end());
  }
  return out;
}

// An array with 4-byte offsets
std::vector<uint8_t> enc_array(std::vector<std::vector<uint8_t>> const& elements)
{
  // value_header: field_offset_size - 1 = 3, is_large = 0
  std::vector<uint8_t> out{make_variant_header(variant_basic_type::ARRAY, 3),
                           static_cast<uint8_t>(elements.size())};
  uint32_t offset = 0;
  for (auto const& element : elements) {
    append_le(out, offset, 4);
    offset += static_cast<uint32_t>(element.size());
  }
  append_le(out, offset, 4);
  for (auto const& element : elements) {
    out.insert(out.end(), element.begin(), element.end());
  }
  return out;
}

// Every kind of leaf value the fused decode has to classify, for every target type
std::vector<std::vector<uint8_t>> fused_leaf_values()
{
  using pt = variant_primitive_type;
  std::string const long_text(1000, 'L');
  return {
    enc_null(),
    enc_bool(true),
    enc_bool(false),
    enc_int8(-7),
    enc_int8(127),
    enc_int16(-300),
    enc_int16(32767),
    enc_int32(70000),
    enc_int32(std::numeric_limits<int32_t>::min()),
    enc_int64(int64_t{1} << 40),
    enc_int64(std::numeric_limits<int64_t>::min()),
    enc_int64(-5),
    enc_float32(1.5f),
    enc_float64(-2.25),
    enc_decimal4(12345, 2),
    enc_decimal8(-987654321, 4),
    enc_decimal16((__int128_t{1} << 100) + 7, 10),
    enc_decimal4(99, 0),
    enc_fixed(pt::TIMESTAMP_MICROS, 1'700'000'000'000'000ull, 8),
    enc_fixed(pt::TIMESTAMP_NTZ_MICROS, 42, 8),
    enc_fixed(pt::TIMESTAMP_NANOS, 1'700'000'000'000'000'123ull, 8),
    enc_fixed(pt::TIMESTAMP_NTZ_NANOS, 7, 8),
    enc_fixed(pt::DATE, 19000, 4),
    enc_fixed(pt::TIME_NTZ_MICROS, 1234, 8),
    enc_short_string(""),
    enc_short_string("x"),
    enc_short_string(std::string(63, 's')),
    enc_long_string(""),
    enc_long_string("long but small"),
    enc_long_string(long_text),
    enc_uuid(),
    enc_binary(3),
    enc_primitive(25),                                // unknown type ID
    enc_primitive(static_cast<uint8_t>(pt::INT64)),   // truncated
    {make_variant_short_string_header(5), 'a', 'b'},  // truncated short string
    {make_variant_primitive(pt::LONG_STRING), 0x10, 0x00, 0x00, 0x00, 'a'},  // truncated long
                                                                             // string
    enc_decimal4(1, 39),                                                     // scale out of range
    enc_object({{0, enc_int8(1)}}),
    enc_array({enc_int8(1), enc_short_string("e")}),
  };
}

// Dictionary of the fused tests, in name order: a=0, arr=1, b=2, o=3, s=4, x=5, y=6
std::vector<std::string> const fused_keys{"a", "arr", "b", "o", "s", "x", "y"};

/**
 * @brief Builds `num_rows` rows of mixed shapes from the leaf values: objects with leaves at
 * several depths and in arrays, root-level primitives, empty and malformed blobs, Variant nulls
 * and null rows.
 */
cudf::test::structs_column_wrapper make_fused_input(cudf::size_type num_rows)
{
  auto const leaves = fused_leaf_values();
  auto const meta   = build_metadata(fused_keys, /*sorted=*/true);
  std::vector<std::vector<uint8_t>> val_rows(num_rows);
  std::vector<bool> valid(num_rows, true);
  uint64_t state  = 0x9e3779b97f4a7c15ull;
  auto const next = [&] {
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<std::size_t>(state >> 33);
  };
  for (cudf::size_type row = 0; row < num_rows; ++row) {
    auto const leaf = [&] { return leaves[next() % leaves.size()]; };
    switch (next() % 16) {
      case 0: valid[row] = false; break;
      case 1: break;                          // empty value blob
      case 2: val_rows[row] = leaf(); break;  // root-level primitive, string or container
      case 3: val_rows[row] = {make_variant_header(variant_basic_type::OBJECT, 3), 0x05}; break;
      default: {
        // a, arr, b, o: {x, y}, s
        auto inner = enc_object({{5, leaf()}, {6, leaf()}});
        auto array = enc_array({leaf(), leaf(), enc_object({{5, leaf()}})});
        std::vector<std::pair<uint8_t, std::vector<uint8_t>>> fields;
        if (next() % 8 != 0) { fields.push_back({0, leaf()}); }
        if (next() % 4 != 0) { fields.push_back({1, array}); }
        fields.push_back({2, leaf()});
        if (next() % 4 != 0) { fields.push_back({3, next() % 5 == 0 ? leaf() : inner}); }
        fields.push_back({4, leaf()});
        val_rows[row] = enc_object(fields);
      }
    }
  }
  return wrap_multi_row_variant(std::vector<std::vector<uint8_t>>(num_rows, meta), val_rows, valid);
}

std::vector<std::string> const fused_paths{
  "a", "b", "s", "o.x", "$.o.y", "arr[0]", "arr[1]", "arr[2].x", "arr[3]", "a.x", "o.x.y", "$[0]"};

std::vector<std::pair<cudf::data_type, bool>> fused_targets()
{
  using cudf::data_type;
  using cudf::type_id;
  return {{data_type{type_id::STRING}, false},
          {data_type{type_id::INT8}, false},
          {data_type{type_id::INT16}, false},
          {data_type{type_id::INT32}, false},
          {data_type{type_id::INT64}, false},
          {data_type{type_id::INT8}, true},
          {data_type{type_id::INT16}, true},
          {data_type{type_id::INT32}, true},
          {data_type{type_id::INT64}, true},
          {data_type{type_id::FLOAT32}, false},
          {data_type{type_id::FLOAT64}, false},
          {data_type{type_id::TIMESTAMP_MICROSECONDS}, false},
          {data_type{type_id::TIMESTAMP_NANOSECONDS}, false},
          {data_type{type_id::BOOL8}, false},
          {data_type{type_id::DECIMAL32, -2}, false},
          {data_type{type_id::DECIMAL64, 0}, false},
          {data_type{type_id::DECIMAL64, 3}, false},
          {data_type{type_id::DECIMAL128, -12}, false}};
}

/**
 * @brief The source types `extract_typed_variant_fields` should return for a path: the logical
 * type of the raw value of every `TYPE_MISMATCH` row (`get_variant_type_id` of the bytes that
 * `get_variant_fields` located), and `variant_no_source_type` elsewhere, with their counts.
 */
std::pair<std::vector<uint8_t>, std::vector<cudf::size_type>> reference_source_types(
  cudf::column_view const& raw_column, cudf::column_view const& final_status)
{
  auto const stream         = cudf::test::get_default_stream();
  auto const logical        = expns::get_variant_type_id(raw_column, stream);
  auto const [types, valid] = cudf::test::to_host<uint8_t>(*logical);
  auto const statuses       = cudf::test::to_host<uint8_t>(final_status).first;
  std::vector<uint8_t> expected(statuses.size(), expns::variant_no_source_type);
  std::vector<cudf::size_type> counts(expns::num_variant_logical_types, 0);
  for (std::size_t row = 0; row < statuses.size(); ++row) {
    if (statuses[row] != static_cast<uint8_t>(op_status::TYPE_MISMATCH)) { continue; }
    EXPECT_TRUE(valid.empty() || cudf::bit_is_set(valid.data(), row)) << "row " << row;
    expected[row] = types[row];
    ++counts.at(types[row]);
  }
  return {expected, counts};
}

/**
 * @brief Checks `extract_typed_variant_fields` against `get_variant_fields` followed by
 * `cast_variant` (or `cast_variant_integer`) with the walk's statuses, path by path: the values,
 * the statuses, the status counts and the null counts, with and without returned statuses. The
 * call with statuses also returns source types, which are checked against
 * `reference_source_types`; the call without returns none.
 */
void expect_fused_matches_reference(cudf::column_view const& variant,
                                    std::vector<std::string> const& paths,
                                    std::vector<cudf::data_type> const& types,
                                    std::vector<bool> const& any_width)
{
  auto const stream = cudf::test::get_default_stream();
  std::vector<std::string_view> const path_views(paths.begin(), paths.end());

  status_buffers status{paths.size(), variant.size()};
  auto const raw = expns::get_variant_fields(variant, path_views, status.views, stream);

  expns::extract_variant_fields_options options;
  options.any_width_integer   = any_width;
  options.return_statuses     = true;
  options.return_source_types = true;
  auto const got = expns::extract_typed_variant_fields(variant, path_views, types, options, stream);
  options.return_statuses     = false;
  options.return_source_types = false;
  auto const got_no_status =
    expns::extract_typed_variant_fields(variant, path_views, types, options, stream);

  ASSERT_EQ(got.columns->num_columns(), static_cast<cudf::size_type>(paths.size()));
  ASSERT_EQ(got.statuses.size(), paths.size());
  ASSERT_EQ(got.status_counts.size(), paths.size());
  ASSERT_EQ(got.source_types.size(), paths.size());
  ASSERT_EQ(got.source_type_counts.size(), paths.size());
  EXPECT_TRUE(got_no_status.statuses.empty());
  EXPECT_TRUE(got_no_status.source_types.empty());
  EXPECT_TRUE(got_no_status.source_type_counts.empty());

  for (std::size_t i = 0; i < paths.size(); ++i) {
    SCOPED_TRACE("path " + std::to_string(i) + ": " + paths[i] + " as " +
                 cudf::type_to_name(types[i]) +
                 (!any_width.empty() && any_width[i] ? " (any)" : ""));
    auto const raw_column = raw->get_column(static_cast<cudf::size_type>(i)).view();
    auto const expected =
      !any_width.empty() && any_width[i]
        ? expns::cast_variant_integer(raw_column, types[i], status.views[i], stream)
        : expns::cast_variant(raw_column, types[i], status.views[i], stream);
    auto const expected_counts = expns::count_variant_statuses(*status.columns[i], stream);

    auto const column = got.columns->get_column(static_cast<cudf::size_type>(i)).view();
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(column, *expected);
    EXPECT_EQ(column.null_count(), expected->null_count());
    EXPECT_EQ(column.nullable(), expected->nullable());
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got.statuses[i], *status.columns[i]);
    EXPECT_EQ(
      std::vector<cudf::size_type>(got.status_counts[i].begin(), got.status_counts[i].end()),
      expected_counts);

    CUDF_TEST_EXPECT_COLUMNS_EQUAL(
      got_no_status.columns->get_column(static_cast<cudf::size_type>(i)), *expected);
    EXPECT_EQ(got_no_status.status_counts[i], got.status_counts[i]);

    auto const [expected_sources, expected_source_counts] =
      reference_source_types(raw_column, *status.columns[i]);
    EXPECT_EQ(got.source_types[i]->type().id(), cudf::type_id::UINT8);
    EXPECT_FALSE(got.source_types[i]->nullable());
    auto const got_sources = cudf::test::to_host<uint8_t>(*got.source_types[i]).first;
    EXPECT_EQ(std::vector<uint8_t>(got_sources.begin(), got_sources.end()), expected_sources);
    EXPECT_EQ(std::vector<cudf::size_type>(got.source_type_counts[i].begin(),
                                           got.source_type_counts[i].end()),
              expected_source_counts);
  }
}

// Every fused path under every target type, in one call
void expect_all_targets_match(cudf::column_view const& variant)
{
  std::vector<std::string> paths;
  std::vector<cudf::data_type> types;
  std::vector<bool> any_width;
  for (auto const& [type, any] : fused_targets()) {
    for (auto const& path : fused_paths) {
      paths.push_back(path);
      types.push_back(type);
      any_width.push_back(any);
    }
  }
  expect_fused_matches_reference(variant, paths, types, any_width);
}

}  // namespace

struct ExtractTypedVariantFieldsTest : public cudf::test::BaseFixture {};

TEST_F(ExtractTypedVariantFieldsTest, EveryTypeMatchesGetAndCast)
{
  // More rows than one decode block takes for a path, and not a multiple of a mask word
  auto const col = make_fused_input(10'003);
  expect_all_targets_match(col);
}

TEST_F(ExtractTypedVariantFieldsTest, SlicedInput)
{
  auto const col    = make_fused_input(5'000);
  auto const sliced = cudf::slice(col, {1'237, 4'901}).front();
  expect_all_targets_match(sliced);
}

TEST_F(ExtractTypedVariantFieldsTest, SingleRowsAndMixedOrder)
{
  // Strings interleaved with other types, so the outputs are reordered on the way out, and
  // duplicate paths with different types
  auto const col = make_fused_input(97);
  using cudf::data_type;
  using cudf::type_id;
  expect_fused_matches_reference(col,
                                 {"a", "s", "a", "b", "s", "o.x", "a"},
                                 {data_type{type_id::INT64},
                                  data_type{type_id::STRING},
                                  data_type{type_id::STRING},
                                  data_type{type_id::FLOAT64},
                                  data_type{type_id::INT8},
                                  data_type{type_id::STRING},
                                  data_type{type_id::INT64}},
                                 {false, false, false, false, true, false, true});
  // Only strings, and only fixed-width types
  expect_fused_matches_reference(
    col, {"s", "a", "o.y"}, std::vector<cudf::data_type>(3, data_type{type_id::STRING}), {});
  expect_fused_matches_reference(
    col, {"s", "a", "o.y"}, std::vector<cudf::data_type>(3, data_type{type_id::BOOL8}), {});
  for (cudf::size_type row : {0, 1, 2, 3, 50}) {
    expect_fused_matches_reference(cudf::slice(col, {row, row + 1}).front(),
                                   {"s", "a"},
                                   {data_type{type_id::STRING}, data_type{type_id::INT32}},
                                   {});
  }
}

TEST_F(ExtractTypedVariantFieldsTest, ManyPathsAndDeepTrie)
{
  // Thousands of key children of one object, a chain of 20 parents (their located values still
  // fit in shared memory), and shared prefixes
  auto const col = make_fused_input(2'000);
  std::vector<std::string> paths;
  std::vector<cudf::data_type> types;
  for (int i = 0; i < 3000; ++i) {
    paths.push_back(std::format("$.f{}", i));
    types.push_back(cudf::data_type{i % 2 == 0 ? cudf::type_id::STRING : cudf::type_id::INT64});
  }
  std::string chain = "$.o";
  for (int i = 0; i < 20; ++i) {
    chain += ".x";
    paths.push_back(chain);
    types.push_back(cudf::data_type{cudf::type_id::STRING});
  }
  for (auto const& path : fused_paths) {
    paths.push_back(path);
    types.push_back(cudf::data_type{cudf::type_id::STRING});
  }
  expect_fused_matches_reference(col, paths, types, {});
}

TEST_F(ExtractTypedVariantFieldsTest, LongStrings)
{
  // Strings of every length class, enough of them that the chars span many copy batches
  constexpr cudf::size_type num_rows = 3'001;
  auto const meta                    = build_metadata(fused_keys, /*sorted=*/true);
  std::vector<std::vector<uint8_t>> val_rows;
  for (cudf::size_type row = 0; row < num_rows; ++row) {
    auto const n = static_cast<std::size_t>(row % 7 == 0 ? 5'000 + row : row % 70);
    std::string const text(n, static_cast<char>('a' + row % 26));
    auto leaf = n < 64 && row % 2 == 0 ? enc_short_string(text) : enc_long_string(text);
    val_rows.push_back(enc_object({{0, leaf}, {4, enc_short_string("")}}));
  }
  auto const col =
    wrap_multi_row_variant(std::vector<std::vector<uint8_t>>(num_rows, meta), val_rows);
  expect_fused_matches_reference(
    col,
    {"a", "s", "b"},
    std::vector<cudf::data_type>(3, cudf::data_type{cudf::type_id::STRING}),
    {});
}

TEST_F(ExtractTypedVariantFieldsTest, IntegerOverflowAtEveryWidth)
{
  auto const meta = build_metadata(fused_keys, /*sorted=*/true);
  std::vector<std::vector<uint8_t>> val_rows;
  for (int64_t v : {int64_t{127},
                    int64_t{128},
                    int64_t{-128},
                    int64_t{-129},
                    int64_t{32767},
                    int64_t{32768},
                    int64_t{-32769},
                    int64_t{std::numeric_limits<int32_t>::max()},
                    int64_t{std::numeric_limits<int32_t>::max()} + 1,
                    std::numeric_limits<int64_t>::min()}) {
    val_rows.push_back(enc_object({{0, enc_int64(v)}}));
    if (v >= std::numeric_limits<int32_t>::min() && v <= std::numeric_limits<int32_t>::max()) {
      val_rows.push_back(enc_object({{0, enc_int32(static_cast<int32_t>(v))}}));
    }
  }
  auto const col =
    wrap_multi_row_variant(std::vector<std::vector<uint8_t>>(val_rows.size(), meta), val_rows);
  using cudf::data_type;
  using cudf::type_id;
  std::vector<cudf::data_type> const types{data_type{type_id::INT8},
                                           data_type{type_id::INT16},
                                           data_type{type_id::INT32},
                                           data_type{type_id::INT64},
                                           data_type{type_id::INT32}};
  expect_fused_matches_reference(
    col, {"a", "a", "a", "a", "a"}, types, {true, true, true, true, false});
}

TEST_F(ExtractTypedVariantFieldsTest, EmptyInputAndNoPaths)
{
  auto const stream  = cudf::test::get_default_stream();
  auto const variant = cudf::empty_like(make_xyz_three_row_variant());
  std::vector<std::string_view> const paths{"x", "$.y.z"};
  std::vector<cudf::data_type> const types{cudf::data_type{cudf::type_id::STRING},
                                           cudf::data_type{cudf::type_id::DECIMAL64, -3}};
  expns::extract_variant_fields_options options;
  options.return_statuses     = true;
  options.return_source_types = true;
  auto const got = expns::extract_typed_variant_fields(*variant, paths, types, options, stream);
  ASSERT_EQ(got.columns->num_columns(), 2);
  ASSERT_EQ(got.source_types.size(), 2);
  ASSERT_EQ(got.source_type_counts.size(), 2);
  for (int i = 0; i < 2; ++i) {
    EXPECT_EQ(got.columns->get_column(i).type(), types[i]);
    EXPECT_EQ(got.columns->get_column(i).size(), 0);
    EXPECT_EQ(got.statuses[i]->size(), 0);
    EXPECT_EQ(got.statuses[i]->type().id(), cudf::type_id::UINT8);
    EXPECT_EQ(got.status_counts[i], (std::array<cudf::size_type, 9>{}));
    EXPECT_EQ(got.source_types[i]->size(), 0);
    EXPECT_EQ(got.source_types[i]->type().id(), cudf::type_id::UINT8);
    EXPECT_EQ(got.source_type_counts[i], (std::array<cudf::size_type, 15>{}));
  }

  auto const none = expns::extract_typed_variant_fields(
    make_xyz_three_row_variant(), std::vector<std::string_view>{}, {}, options, stream);
  EXPECT_EQ(none.columns->num_columns(), 0);
  EXPECT_TRUE(none.status_counts.empty());
  EXPECT_TRUE(none.source_types.empty());
  EXPECT_TRUE(none.source_type_counts.empty());
}

TEST_F(ExtractTypedVariantFieldsTest, SourceTypesOfEveryStoredType)
{
  using lt                       = expns::variant_logical_type;
  using pt                       = variant_primitive_type;
  constexpr uint8_t none         = expns::variant_no_source_type;
  constexpr auto ST_SUCCESS      = static_cast<uint8_t>(op_status::SUCCESS);
  constexpr auto ST_ROW_NULL     = static_cast<uint8_t>(op_status::ROW_NULL);
  constexpr auto ST_MISSING      = static_cast<uint8_t>(op_status::MISSING_PATH);
  constexpr auto ST_VARIANT_NULL = static_cast<uint8_t>(op_status::VARIANT_NULL);
  constexpr auto ST_MISMATCH     = static_cast<uint8_t>(op_status::TYPE_MISMATCH);
  constexpr auto ST_MALFORMED    = static_cast<uint8_t>(op_status::MALFORMED_VARIANT);
  auto const id                  = [](lt type) { return static_cast<uint8_t>(type); };

  // Field "a" (id 0) holds each leaf; "o" (id 3) holds {x: leaf} for the nested path
  std::vector<std::pair<std::vector<uint8_t>, lt>> const leaves{
    {enc_object({{5, enc_int8(1)}}), lt::OBJECT},
    {enc_array({enc_int8(1)}), lt::ARRAY},
    {enc_bool(true), lt::BOOLEAN},
    {enc_bool(false), lt::BOOLEAN},
    {enc_int8(-3), lt::LONG_VALUE},
    {enc_int16(300), lt::LONG_VALUE},
    {enc_int32(70000), lt::LONG_VALUE},
    {enc_int64(int64_t{1} << 40), lt::LONG_VALUE},
    {enc_short_string("hi"), lt::STRING},
    {enc_long_string("long"), lt::STRING},
    {enc_float64(2.5), lt::DOUBLE_VALUE},
    {enc_decimal4(12345, 2), lt::DECIMAL},
    {enc_decimal8(-987654321, 4), lt::DECIMAL},
    {enc_decimal16(__int128_t{1} << 100, 10), lt::DECIMAL},
    {enc_fixed(pt::DATE, 19000, 4), lt::DATE},
    {enc_fixed(pt::TIMESTAMP_MICROS, 1, 8), lt::TIMESTAMP},
    {enc_fixed(pt::TIMESTAMP_NANOS, 1, 8), lt::TIMESTAMP},
    {enc_fixed(pt::TIMESTAMP_NTZ_MICROS, 1, 8), lt::TIMESTAMP_NTZ},
    {enc_fixed(pt::TIMESTAMP_NTZ_NANOS, 1, 8), lt::TIMESTAMP_NTZ},
    {enc_float32(1.5f), lt::FLOAT_VALUE},
    {enc_binary(3), lt::BINARY},
    {enc_uuid(), lt::UUID},
    {enc_fixed(pt::TIME_NTZ_MICROS, 1, 8), lt::TIME_NTZ},
  };
  auto const meta = build_metadata(fused_keys, /*sorted=*/true);
  std::vector<std::vector<uint8_t>> val_rows;
  for (auto const& [leaf, type] : leaves) {
    val_rows.push_back(enc_object({{0, leaf}, {3, enc_object({{5, leaf}})}}));
  }
  auto const num_leaves = val_rows.size();
  val_rows.push_back(enc_object({{0, enc_null()}, {3, enc_object({{5, enc_null()}})}}));
  val_rows.push_back(enc_object({{2, enc_int8(1)}}));  // a and o missing
  val_rows.push_back({});                              // null row
  val_rows.push_back(
    enc_object({{0, enc_primitive(25)}, {3, enc_int8(1)}}));  // a of an unknown type ID; o.x
                                                              // through a primitive
  std::vector<bool> valid(val_rows.size(), true);
  valid[num_leaves + 2] = false;
  auto const col        = wrap_multi_row_variant(
    std::vector<std::vector<uint8_t>>(val_rows.size(), meta), val_rows, valid);

  // a as BIGINT, a as STRING, o.x as BIGINT, o.x as DOUBLE
  std::vector<std::string_view> const paths{"a", "$.a", "o.x", "$.o.x"};
  std::vector<cudf::data_type> const types{cudf::data_type{cudf::type_id::INT64},
                                           cudf::data_type{cudf::type_id::STRING},
                                           cudf::data_type{cudf::type_id::INT64},
                                           cudf::data_type{cudf::type_id::FLOAT64}};
  std::vector<bool> const any_width{true, false, true, false};
  auto const stream = cudf::test::get_default_stream();
  expns::extract_variant_fields_options options;
  options.any_width_integer   = any_width;
  options.return_statuses     = true;
  options.return_source_types = true;
  auto const got = expns::extract_typed_variant_fields(col, paths, types, options, stream);

  // The rows past the leaves: a Variant null, a missing path, a null row, an unknown type ID (a)
  // and a path step through a primitive (o.x)
  auto const expect_path = [&](std::size_t path, auto succeeds, std::array<uint8_t, 4> tail) {
    SCOPED_TRACE("path " + std::to_string(path));
    std::vector<uint8_t> expected_status;
    std::vector<uint8_t> expected_source;
    std::vector<cudf::size_type> expected_counts(expns::num_variant_logical_types, 0);
    for (auto const& [leaf, type] : leaves) {
      bool const ok = succeeds(type);
      expected_status.push_back(ok ? ST_SUCCESS : ST_MISMATCH);
      expected_source.push_back(ok ? none : id(type));
      if (!ok) { ++expected_counts[id(type)]; }
    }
    expected_status.insert(expected_status.end(), tail.begin(), tail.end());
    expected_source.insert(expected_source.end(), tail.size(), none);
    auto const status = cudf::test::to_host<uint8_t>(*got.statuses[path]).first;
    auto const source = cudf::test::to_host<uint8_t>(*got.source_types[path]).first;
    EXPECT_EQ(std::vector<uint8_t>(status.begin(), status.end()), expected_status);
    EXPECT_EQ(std::vector<uint8_t>(source.begin(), source.end()), expected_source);
    EXPECT_EQ(std::vector<cudf::size_type>(got.source_type_counts[path].begin(),
                                           got.source_type_counts[path].end()),
              expected_counts);
    EXPECT_EQ(got.status_counts[path][ST_MISMATCH],
              std::accumulate(expected_counts.begin(), expected_counts.end(), 0));
  };
  auto const is_long   = [](lt type) { return type == lt::LONG_VALUE; };
  auto const is_string = [](lt type) { return type == lt::STRING; };
  auto const is_double = [](lt type) { return type == lt::DOUBLE_VALUE; };
  expect_path(0, is_long, {ST_VARIANT_NULL, ST_MISSING, ST_ROW_NULL, ST_MALFORMED});
  expect_path(1, is_string, {ST_VARIANT_NULL, ST_MISSING, ST_ROW_NULL, ST_MALFORMED});
  expect_path(2, is_long, {ST_VARIANT_NULL, ST_MISSING, ST_ROW_NULL, ST_MISSING});
  expect_path(3, is_double, {ST_VARIANT_NULL, ST_MISSING, ST_ROW_NULL, ST_MISSING});

  // Asking for source types changes nothing else, and without them none come back
  options.return_source_types = false;
  auto const plain = expns::extract_typed_variant_fields(col, paths, types, options, stream);
  EXPECT_TRUE(plain.source_types.empty());
  EXPECT_TRUE(plain.source_type_counts.empty());
  for (std::size_t i = 0; i < paths.size(); ++i) {
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(got.columns->get_column(static_cast<cudf::size_type>(i)),
                                   plain.columns->get_column(static_cast<cudf::size_type>(i)));
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got.statuses[i], *plain.statuses[i]);
    EXPECT_EQ(got.status_counts[i], plain.status_counts[i]);
  }
}

TEST_F(ExtractTypedVariantFieldsTest, RejectsInvalidArguments)
{
  auto const stream = cudf::test::get_default_stream();
  auto const col    = make_xyz_three_row_variant();
  std::vector<std::string_view> const paths{"x", "y"};
  auto const extract = [&](std::vector<cudf::data_type> const& types, std::vector<bool> any) {
    expns::extract_variant_fields_options options;
    options.any_width_integer = std::move(any);
    return expns::extract_typed_variant_fields(col, paths, types, options, stream);
  };
  auto const int64  = cudf::data_type{cudf::type_id::INT64};
  auto const string = cudf::data_type{cudf::type_id::STRING};
  EXPECT_THROW(static_cast<void>(extract({int64}, {})), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(extract({int64, cudf::data_type{cudf::type_id::UINT32}}, {})),
               std::invalid_argument);
  EXPECT_THROW(static_cast<void>(extract({int64, string}, {true})), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(extract({int64, string}, {false, true})), std::invalid_argument);
  EXPECT_THROW(
    static_cast<void>(extract({int64, cudf::data_type{cudf::type_id::FLOAT64}}, {false, true})),
    std::invalid_argument);
  EXPECT_NO_THROW(static_cast<void>(extract({int64, string}, {true, false})));
  std::vector<std::string_view> const bad{"x", "$.a["};
  std::vector<cudf::data_type> const two{int64, int64};
  EXPECT_THROW(static_cast<void>(expns::extract_typed_variant_fields(col, bad, two, {}, stream)),
               std::invalid_argument);
  cudf::test::fixed_width_column_wrapper<int32_t> not_a_variant{1, 2};
  EXPECT_THROW(
    static_cast<void>(expns::extract_typed_variant_fields(not_a_variant, paths, two, {}, stream)),
    std::invalid_argument);
}

namespace {

constexpr uint8_t ST_UNKNOWN = static_cast<uint8_t>(op_status::UNKNOWN_TYPE);

constexpr uint64_t type_bit(variant_primitive_type type)
{
  return uint64_t{1} << static_cast<int>(type);
}

// Statuses of `paths` as strings over `variant`, with `mask` as the unknown type mask
std::vector<std::vector<uint8_t>> masked_statuses(cudf::column_view const& variant,
                                                  std::vector<std::string_view> const& paths,
                                                  uint64_t mask)
{
  auto const stream = cudf::test::get_default_stream();
  expns::extract_variant_fields_options options;
  options.unknown_type_mask = mask;
  options.return_statuses   = true;
  auto const got            = expns::extract_typed_variant_fields(
    variant,
    paths,
    std::vector<cudf::data_type>(paths.size(), cudf::data_type{cudf::type_id::STRING}),
    options,
    stream);
  std::vector<std::vector<uint8_t>> out;
  for (std::size_t i = 0; i < paths.size(); ++i) {
    auto const host = cudf::test::to_host<uint8_t>(*got.statuses[i]).first;
    out.emplace_back(host.begin(), host.end());
    auto const counts = got.status_counts[i];
    EXPECT_EQ(counts[ST_UNKNOWN], std::count(host.begin(), host.end(), ST_UNKNOWN));
  }
  return out;
}

}  // namespace

TEST_F(ExtractTypedVariantFieldsTest, UnknownTypeMaskAtEveryDepth)
{
  using pt        = variant_primitive_type;
  auto const meta = build_metadata(fused_keys, /*sorted=*/true);
  // Row 0: a root-level UUID; row 1: a root-level unknown type ID; row 2: {a: UUID};
  // row 3: {o: {x: UUID}}; row 4: {arr: [UUID, unknown ID 25]}; row 5: {a: null};
  // row 6: {a: INT64}; row 7: a root-level INT32; row 8: a null row
  std::vector<std::vector<uint8_t>> const rows{
    enc_uuid(),
    enc_primitive(25),
    enc_object({{0, enc_uuid()}}),
    enc_object({{3, enc_object({{5, enc_uuid()}})}}),
    enc_object({{1, enc_array({enc_uuid(), enc_primitive(25)})}}),
    enc_object({{0, enc_null()}}),
    enc_object({{0, enc_int64(1)}}),
    enc_int32(5),
    enc_int32(5)};
  auto const col = wrap_multi_row_variant(std::vector<std::vector<uint8_t>>(rows.size(), meta),
                                          rows,
                                          {true, true, true, true, true, true, true, true, false});

  // The tree shares "a", "o.x" and "arr" between paths, and "arr[1].b" passes through a node that
  // is no path's end
  std::vector<std::string_view> const paths{
    "a", "a.b", "a.b.c", "o.x", "o.x.y", "o.x[0]", "arr[0]", "arr[0].b", "arr[1].b", "$[0]"};

  constexpr auto M = ST_MISSING, U = ST_UNKNOWN, T = ST_MISMATCH, V = ST_VNULL, R = ST_ROW_NULL;
  // Without a mask every step through a primitive is a missing path
  // clang-format off
  std::vector<std::vector<uint8_t>> const unmasked{
    //  0  1  2  3  4  5  6  7  8
    {M, M, T, M, M, V, T, M, R},  // a
    {M, M, M, M, M, M, M, M, R},  // a.b
    {M, M, M, M, M, M, M, M, R},  // a.b.c
    {M, M, M, T, M, M, M, M, R},  // o.x
    {M, M, M, M, M, M, M, M, R},  // o.x.y
    {M, M, M, M, M, M, M, M, R},  // o.x[0]
    {M, M, M, M, T, M, M, M, R},  // arr[0]
    {M, M, M, M, M, M, M, M, R},  // arr[0].b
    {M, M, M, M, M, M, M, M, R},  // arr[1].b
    {M, M, M, M, M, M, M, M, R},  // $[0]
  };
  // clang-format on
  EXPECT_EQ(masked_statuses(col, paths, 0), unmasked);
  // A mask of types that never appear on a step changes nothing
  EXPECT_EQ(masked_statuses(col, paths, type_bit(pt::DATE) | type_bit(pt::BINARY)), unmasked);

  // UUID and ID 25 unknown: every step from one of them is UNKNOWN_TYPE, the leaves are unchanged
  // clang-format off
  std::vector<std::vector<uint8_t>> const masked{
    //  0  1  2  3  4  5  6  7  8
    {U, U, T, M, M, V, T, M, R},  // a
    {U, U, U, M, M, M, M, M, R},  // a.b
    {U, U, U, M, M, M, M, M, R},  // a.b.c
    {U, U, M, T, M, M, M, M, R},  // o.x
    {U, U, M, U, M, M, M, M, R},  // o.x.y
    {U, U, M, U, M, M, M, M, R},  // o.x[0]
    {U, U, M, M, T, M, M, M, R},  // arr[0]
    {U, U, M, M, U, M, M, M, R},  // arr[0].b
    {U, U, M, M, U, M, M, M, R},  // arr[1].b
    {U, U, M, M, M, M, M, M, R},  // $[0]
  };
  // clang-format on
  EXPECT_EQ(masked_statuses(col, paths, type_bit(pt::UUID) | (uint64_t{1} << 25)), masked);

  // Variant null and INT32/INT64 as unknown: a step from a null or from those integers
  auto expected = unmasked;
  for (auto path : {1, 2}) {
    expected[path][5] = U;  // {a: null}
    expected[path][6] = U;  // {a: INT64}
  }
  for (auto path : {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}) {
    expected[path][7] = U;  // root INT32
  }
  EXPECT_EQ(
    masked_statuses(col, paths, type_bit(pt::NULLVAL) | type_bit(pt::INT32) | type_bit(pt::INT64)),
    expected);

  // Every bit set: every step from any primitive is unknown
  auto const all = masked_statuses(col, paths, ~uint64_t{0});
  EXPECT_EQ(all[0], (std::vector<uint8_t>{U, U, T, M, M, V, T, U, R}));
  EXPECT_EQ(all[1], (std::vector<uint8_t>{U, U, U, M, M, U, U, U, R}));
  EXPECT_EQ(all[8], (std::vector<uint8_t>{U, U, M, M, U, M, M, U, R}));
}

TEST_F(ExtractTypedVariantFieldsTest, UnknownTypeMaskOnLargeInput)
{
  // Masked and unmasked results differ only where a path stepped through a masked primitive: those
  // rows were MISSING_PATH and become UNKNOWN_TYPE
  using pt       = variant_primitive_type;
  auto const col = make_fused_input(6'007);
  std::vector<std::string_view> const paths(fused_paths.begin(), fused_paths.end());
  auto const plain  = masked_statuses(col, paths, 0);
  auto const masked = masked_statuses(
    col,
    paths,
    type_bit(pt::UUID) | type_bit(pt::BINARY) | type_bit(pt::INT8) | (uint64_t{1} << 25));
  std::size_t changed = 0;
  for (std::size_t i = 0; i < paths.size(); ++i) {
    for (std::size_t row = 0; row < plain[i].size(); ++row) {
      if (plain[i][row] != masked[i][row]) {
        EXPECT_EQ(plain[i][row], ST_MISSING);
        EXPECT_EQ(masked[i][row], ST_UNKNOWN);
        ++changed;
      }
    }
  }
  EXPECT_GT(changed, 0u);
}

// Object lookup must give Spark's answer (`Variant.getFieldByKey`): a linear scan, first match
// wins, below 32 fields; Spark's binary search from 32 fields on; keys compared as Java strings;
// and MALFORMED_VARIANT wherever Spark's `getMetadataKey` throws on a field id it reads.

namespace {

// A row of a hand-built VARIANT: metadata and value bytes
struct variant_row {
  std::vector<uint8_t> meta;
  std::vector<uint8_t> value;
};

// Object value with 1-byte field ids and 2-byte offsets; field `i` has id `ids[i]` and value
// `values[i]`, laid out in slot order
std::vector<uint8_t> build_object(std::vector<int> const& ids,
                                  std::vector<std::vector<uint8_t>> const& values)
{
  CUDF_EXPECTS(ids.size() == values.size() && ids.size() < 256, "bad test object");
  // basic type object, field_offset_size - 1 = 1, field_id_size - 1 = 0, not large
  std::vector<uint8_t> out{static_cast<uint8_t>(0x02 | (0x01 << 2)),
                           static_cast<uint8_t>(ids.size())};
  for (auto const id : ids) {
    out.push_back(static_cast<uint8_t>(id));
  }
  uint32_t offset = 0;
  for (auto const& v : values) {
    append_le(out, offset, 2);
    offset += v.size();
  }
  append_le(out, offset, 2);
  for (auto const& v : values) {
    out.insert(out.end(), v.begin(), v.end());
  }
  return out;
}

// Array value with 2-byte offsets
std::vector<uint8_t> build_array(std::vector<std::vector<uint8_t>> const& elements)
{
  std::vector<uint8_t> out{static_cast<uint8_t>(0x03 | (0x01 << 2)),
                           static_cast<uint8_t>(elements.size())};
  uint32_t offset = 0;
  for (auto const& e : elements) {
    append_le(out, offset, 2);
    offset += e.size();
  }
  append_le(out, offset, 2);
  for (auto const& e : elements) {
    out.insert(out.end(), e.begin(), e.end());
  }
  return out;
}

// UTF-16 code units of valid UTF-8, as Java holds the string
std::u16string to_utf16(std::string_view s)
{
  std::u16string out;
  for (std::size_t i = 0; i < s.size();) {
    auto const c = static_cast<uint8_t>(s[i]);
    uint32_t cp  = 0;
    int extra    = 0;
    if (c < 0x80) {
      cp = c;
    } else if (c < 0xE0) {
      cp = c & 0x1F, extra = 1;
    } else if (c < 0xF0) {
      cp = c & 0x0F, extra = 2;
    } else {
      cp = c & 0x07, extra = 3;
    }
    for (int k = 1; k <= extra; ++k) {
      cp = (cp << 6) | (static_cast<uint8_t>(s[i + k]) & 0x3F);
    }
    i += extra + 1;
    if (cp >= 0x10000) {
      cp -= 0x10000;
      out.push_back(static_cast<char16_t>(0xD800 + (cp >> 10)));
      out.push_back(static_cast<char16_t>(0xDC00 + (cp & 0x3FF)));
    } else {
      out.push_back(static_cast<char16_t>(cp));
    }
  }
  return out;
}

// Reference: Spark's getFieldByKey over a top-level object whose dictionary keys are valid UTF-8
// and whose field values are INT8, giving the walk's status and the located value
std::pair<uint8_t, int64_t> spark_lookup(variant_row const& row, std::string const& key)
{
  auto const& meta  = row.meta;
  auto const& value = row.value;
  int const meta_w  = ((meta[0] >> 6) & 3) + 1;
  auto const read   = [](std::vector<uint8_t> const& b, std::size_t pos, int w) {
    uint32_t v = 0;
    for (int i = 0; i < w; ++i) {
      v |= static_cast<uint32_t>(b.at(pos + i)) << (8 * i);
    }
    return v;
  };
  auto const dict_size = read(meta, 1, meta_w);
  auto const get_key   = [&](uint32_t id) -> std::optional<std::string> {
    if (id >= dict_size) { return std::nullopt; }
    auto const start = 1 + (dict_size + 2) * meta_w;
    auto const s     = read(meta, 1 + (id + 1) * meta_w, meta_w);
    auto const e     = read(meta, 1 + (id + 2) * meta_w, meta_w);
    return std::string(meta.begin() + start + s, meta.begin() + start + e);
  };
  int const id_w   = ((value[0] >> 4) & 3) + 1;
  int const off_w  = ((value[0] >> 2) & 3) + 1;
  auto const n     = value[1];
  auto const ids   = std::size_t{2};
  auto const offs  = ids + n * id_w;
  auto const data  = offs + (n + 1) * off_w;
  auto const found = [&](uint32_t slot) {
    auto const offset = read(value, offs + slot * off_w, off_w);
    return std::pair<uint8_t, int64_t>{ST_SUCCESS,
                                       static_cast<int8_t>(value.at(data + offset + 1))};
  };
  if (n < 32) {
    for (uint32_t i = 0; i < n; ++i) {
      auto const k = get_key(read(value, ids + i * id_w, id_w));
      if (!k.has_value()) { return {ST_MALFORMED, 0}; }
      if (*k == key) { return found(i); }
    }
  } else {
    auto const target = to_utf16(key);
    int low = 0, high = n - 1;
    while (low <= high) {
      int const mid = static_cast<int>((static_cast<unsigned>(low) + high) >> 1);
      auto const k  = get_key(read(value, ids + mid * id_w, id_w));
      if (!k.has_value()) { return {ST_MALFORMED, 0}; }
      auto const cmp = to_utf16(*k).compare(target);
      if (cmp < 0) {
        low = mid + 1;
      } else if (cmp > 0) {
        high = mid - 1;
      } else {
        return found(mid);
      }
    }
  }
  return {ST_MISSING, 0};
}

std::vector<uint8_t> statuses_of(cudf::column_view const& status)
{
  auto const host = cudf::test::to_host<uint8_t>(status).first;
  return {host.begin(), host.end()};
}

/**
 * @brief Checks that both batched APIs give each (path, row) the expected status, and the expected
 * INT8 value where it is SUCCESS. `expected[p][row]` is {status, value}.
 */
void expect_lookup(std::vector<variant_row> const& rows,
                   std::vector<std::string> const& paths,
                   std::vector<std::vector<std::pair<uint8_t, int64_t>>> const& expected)
{
  auto const stream = cudf::test::get_default_stream();
  std::vector<std::vector<uint8_t>> metas, values;
  for (auto const& r : rows) {
    metas.push_back(r.meta);
    values.push_back(r.value);
  }
  auto const col = wrap_multi_row_variant(metas, values);
  std::vector<std::string_view> const views(paths.begin(), paths.end());

  for_each_walk_group_size([&] {
    // get_variant_fields: raw bytes and walk statuses
    status_buffers status{paths.size(), static_cast<cudf::size_type>(rows.size())};
    auto const raw = expns::get_variant_fields(col, views, status.views, stream);

    // extract_typed_variant_fields: decoded values, final statuses and counts
    expns::extract_variant_fields_options options;
    options.any_width_integer.assign(paths.size(), true);
    options.return_statuses = true;
    auto const typed        = expns::extract_typed_variant_fields(
      col,
      views,
      std::vector<cudf::data_type>(paths.size(), cudf::data_type{cudf::type_id::INT64}),
      options,
      stream);

    for (std::size_t p = 0; p < paths.size(); ++p) {
      SCOPED_TRACE("path: " + paths[p]);
      std::vector<uint8_t> want_status;
      std::vector<int64_t> want_value;
      std::vector<bool> want_valid;
      for (auto const& [st, v] : expected[p]) {
        want_status.push_back(st);
        want_value.push_back(st == ST_SUCCESS ? v : 0);
        want_valid.push_back(st == ST_SUCCESS);
      }
      EXPECT_EQ(statuses_of(*status.columns[p]), want_status);
      EXPECT_EQ(statuses_of(*typed.statuses[p]), want_status);
      for (std::size_t s = 0; s < typed.status_counts[p].size(); ++s) {
        EXPECT_EQ(typed.status_counts[p][s],
                  std::count(want_status.begin(), want_status.end(), static_cast<uint8_t>(s)));
      }
      cudf::test::fixed_width_column_wrapper<int64_t> const want(
        want_value.begin(), want_value.end(), want_valid.begin());
      CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
        typed.columns->get_column(static_cast<cudf::size_type>(p)), want);
      auto const cast =
        expns::cast_variant_integer(raw->get_column(static_cast<cudf::size_type>(p)).view(),
                                    cudf::data_type{cudf::type_id::INT64},
                                    std::nullopt,
                                    stream);
      CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*cast, want);
    }
  });
  // The batched walk must also agree with the single-path API
  expect_matches_looped_get(col, paths);
}

// The exact bytes of the customer probes (cudf-spark #25454): dictionary id 0 is "id"
std::vector<uint8_t> const probe_one_key{1, 1, 0, 2, 'i', 'd'};
// Dictionary ids 0 and 1 are "aa" and "id"
std::vector<uint8_t> const probe_two_keys{1, 2, 0, 2, 4, 'a', 'a', 'i', 'd'};
// Two fields with ids `first` and `second`, offsets 0, 2, 4, and INT8 values 7 and 8
std::vector<uint8_t> probe_object(uint8_t first, uint8_t second)
{
  return {2, 2, first, second, 0, 2, 4, 12, 7, 12, 8};
}

// An object of `n` fields over the sorted dictionary k00.., field `i` holding INT8 `i`, with the
// field ids of `overrides` replaced
variant_row numbered_object(int n, std::vector<std::pair<int, int>> const& overrides = {})
{
  std::vector<int> ids(n);
  std::vector<std::vector<uint8_t>> values;
  for (int i = 0; i < n; ++i) {
    ids[i] = i;
    values.push_back(enc_int8(static_cast<int8_t>(i)));
  }
  for (auto const& [slot, id] : overrides) {
    ids[slot] = id;
  }
  return {build_metadata(make_numeric_keys(n), /*sorted=*/true), build_object(ids, values)};
}

using lookup_result = std::pair<uint8_t, int64_t>;
lookup_result const malformed{ST_MALFORMED, 0};
lookup_result const missing{ST_MISSING, 0};
lookup_result value_of(int64_t v) { return {ST_SUCCESS, v}; }

}  // namespace

struct SparkExactLookupTest : public cudf::test::BaseFixture {};

TEST_F(SparkExactLookupTest, CustomerProbes)
{
  std::vector<variant_row> const rows{
    {probe_one_key, probe_object(127, 0)},   // original_invalid_id_missing
    {probe_two_keys, probe_object(127, 1)},  // invalid_id_missing, all_native_success_invalid_id
    {probe_two_keys, probe_object(0, 1)},    // wellformed_missing, wellformed_present
    {probe_two_keys, probe_object(1, 0)},    // unsorted_present
  };
  expect_lookup(rows,
                {"$.z", "$.id", "$.aa"},
                {
                  // $.z: an invalid id is scanned before the key is found absent
                  {malformed, malformed, missing, missing},
                  // $.id: slot 0's invalid id is read before slot 1 matches; with unsorted ids
                  // the scan still finds "id" in slot 0
                  {malformed, malformed, value_of(8), value_of(7)},
                  // $.aa: the first row's dictionary has no "aa"; in the unsorted row it is slot 1
                  {malformed, malformed, value_of(7), value_of(8)},
                });
}

TEST_F(SparkExactLookupTest, InvalidIdAfterMatchIsNotRead)
{
  // The linear scan stops at the match, so an invalid id after it is never read
  std::vector<variant_row> const rows{{probe_two_keys, probe_object(1, 127)},
                                      {probe_two_keys, probe_object(0, 127)}};
  expect_lookup(rows, {"$.id", "$.aa"}, {{value_of(7), malformed}, {malformed, value_of(7)}});
}

TEST_F(SparkExactLookupTest, DuplicateKeysFirstMatchWins)
{
  // The dictionary holds "a" twice, and the object uses both ids, or one id twice
  auto const meta = build_metadata({"a", "a", "b"});
  std::vector<variant_row> const rows{
    {meta, build_object({0, 1, 2}, {enc_int8(1), enc_int8(2), enc_int8(3)})},
    {meta, build_object({1, 0, 2}, {enc_int8(4), enc_int8(5), enc_int8(6)})},
    {meta, build_object({2, 2}, {enc_int8(7), enc_int8(8)})},
  };
  expect_lookup(rows,
                {"$.a", "$.b"},
                {{value_of(1), value_of(4), missing}, {value_of(3), value_of(6), value_of(7)}});
}

TEST_F(SparkExactLookupTest, LinearBinaryThreshold)
{
  // 31 fields are scanned: an invalid id in any slot before the match, or anywhere when the key is
  // absent, is malformed. 32 and 33 fields are binary searched: only the probed slots are read.
  // The first probe is slot 15 of 32 and slot 16 of 33
  std::vector<variant_row> const rows{
    numbered_object(31, {{0, 200}}),   // invalid id before every match
    numbered_object(31, {{30, 200}}),  // invalid id after k05's match
    numbered_object(32, {{0, 200}}),   // invalid id in a slot no probe for k05 or k20 reads
    numbered_object(32, {{15, 200}}),  // invalid id in the first probe
    numbered_object(33, {{16, 200}}),  // invalid id in the first probe
    numbered_object(33, {{32, 200}}),  // invalid id in a slot only a search for k32 reads
  };
  expect_lookup(rows,
                {"$.k05", "$.k20", "$.zz"},
                {
                  {malformed, value_of(5), value_of(5), malformed, malformed, value_of(5)},
                  {malformed, value_of(20), value_of(20), malformed, malformed, value_of(20)},
                  // "zz" sorts after every key: 32 fields probe 15, 23, 27, 29, 30, 31
                  {malformed, malformed, missing, malformed, malformed, malformed},
                });
}

TEST_F(SparkExactLookupTest, UnsortedIdsAtThreshold)
{
  // Field ids in descending key order: the scan of 31 fields finds every key, while Spark's binary
  // search over 32 fields only finds the keys its probes happen to meet
  auto reversed = [](int n) {
    std::vector<int> ids(n);
    std::vector<std::vector<uint8_t>> values;
    for (int i = 0; i < n; ++i) {
      ids[i] = n - 1 - i;
      values.push_back(enc_int8(static_cast<int8_t>(n - 1 - i)));
    }
    return variant_row{build_metadata(make_numeric_keys(n), true), build_object(ids, values)};
  };
  std::vector<variant_row> const rows{reversed(31), reversed(32), reversed(33)};
  std::vector<std::string> paths;
  for (int k = 0; k < 33; k += 4) {
    paths.push_back(std::format("$.k{:02}", k));
  }
  std::vector<std::vector<lookup_result>> expected;
  for (auto const& path : paths) {
    std::vector<lookup_result> per_row;
    for (std::size_t r = 0; r < rows.size(); ++r) {
      per_row.push_back(spark_lookup(rows[r], path.substr(2)));
    }
    expected.push_back(per_row);
  }
  // Row 0 is a linear scan, which finds every key it holds
  EXPECT_EQ(expected[0][0], value_of(0));
  EXPECT_EQ(expected[8][0], missing);  // k32 is not in 31 fields
  expect_lookup(rows, paths, expected);
}

TEST_F(SparkExactLookupTest, Utf16OrderAtBinarySearch)
{
  // Spark sorts fields by Java String order, UTF-16 code units: U+1F600 (a surrogate pair) sorts
  // below U+FF21, although its UTF-8 lead byte F0 is above EF. A byte-order binary search misses
  // one of them
  std::string const smile   = "\xF0\x9F\x98\x80";  // U+1F600
  std::string const wide    = "\xEF\xBC\xA1";      // U+FF21
  std::string const e_acute = "\xC3\xA9";          // U+00E9
  for (int n : {31, 32, 40}) {
    SCOPED_TRACE(std::format("fields: {}", n));
    auto keys = make_numeric_keys(n - 3);
    keys.push_back(e_acute);
    keys.push_back(smile);
    keys.push_back(wide);
    std::vector<int> ids(n);
    std::vector<std::vector<uint8_t>> values;
    for (int i = 0; i < n; ++i) {
      ids[i] = i;
      values.push_back(enc_int8(static_cast<int8_t>(i)));
    }
    std::vector<variant_row> const rows{{build_metadata(keys), build_object(ids, values)}};
    std::vector<std::string> const paths{
      "$." + smile, "$." + wide, "$." + e_acute, "$.k00", "$." + smile + "x"};
    expect_lookup(
      rows,
      paths,
      {{value_of(n - 2)}, {value_of(n - 1)}, {value_of(n - 3)}, {value_of(0)}, {missing}});
  }
}

TEST_F(SparkExactLookupTest, InvalidUtf8DictionaryKeys)
{
  // Java decodes an invalid key with U+FFFD in place of each bad sequence. A key without U+FFFD
  // cannot equal it, so a scan passes over it; whether it equals a key with U+FFFD, or where it
  // sorts among non-ASCII characters, needs Java's replacement, so those lookups are malformed
  // (the caller's CPU fallback then decides)
  std::string const replacement = "\xEF\xBF\xBD";
  std::string const e_acute     = "\xC3\xA9";
  auto const small_meta         = build_metadata({std::string{"\xFF"}, "b"});
  std::vector<variant_row> rows{
    {small_meta, build_object({0, 1}, {enc_int8(1), enc_int8(2)})},
  };
  // 32 fields whose first probe (slot 15) is "k15" and a truncated U+00E9
  auto keys = make_numeric_keys(32);
  keys[15]  = "k15\xC3";
  std::vector<int> ids(32);
  std::vector<std::vector<uint8_t>> values;
  for (int i = 0; i < 32; ++i) {
    ids[i] = i;
    values.push_back(enc_int8(static_cast<int8_t>(i)));
  }
  rows.push_back({build_metadata(keys), build_object(ids, values)});
  expect_lookup(rows,
                {"$.b", "$." + replacement, "$.k15", "$.k30", "$.k155", "$.k15" + e_acute},
                {
                  {value_of(2), missing},
                  // Scanning: "\xFF" may decode to the key. Searching: 'k' sorts below U+FFFD
                  {malformed, missing},
                  // "k15" is a proper prefix of the probe: decided without decoding
                  {missing, missing},
                  // An ASCII difference: decided
                  {missing, value_of(30)},
                  // The probe's invalid byte against '5': decided, it decodes above U+007F
                  {missing, missing},
                  // The probe stops inside the key's U+00E9: undecided
                  {missing, malformed},
                });
}

TEST_F(SparkExactLookupTest, NestedPathsAndArrays)
{
  // {"a": {"x": 1, "id": 2}, "arr": [{"id": 3}, {"bad": 4, "id": 5}], "b": {"z": 6}} with the inner
  // objects' ids unsorted, and one inner object holding an invalid id before "id"
  auto const meta = build_metadata({"a", "arr", "b", "id", "x", "z", "bad"});
  auto const a    = build_object({3, 4}, {enc_int8(2), enc_int8(1)});
  auto const arr  = build_array(
    {build_object({3}, {enc_int8(3)}), build_object({99, 3}, {enc_int8(4), enc_int8(5)})});
  auto const b = build_object({5}, {enc_int8(6)});
  std::vector<variant_row> const rows{
    {meta, build_object({1, 0, 2}, {arr, a, b})},
    {meta, build_object({0, 99}, {a, b})},
  };
  expect_lookup(rows,
                {"$.a.id", "$.a.x", "$.arr[0].id", "$.arr[1].id", "$.arr[2].id", "$.b.z", "$.a.z"},
                {
                  // Row 1's root holds an invalid id after "a", so only "a" is found there
                  {value_of(2), value_of(2)},
                  {value_of(1), value_of(1)},
                  {value_of(3), malformed},
                  {malformed, malformed},
                  {missing, malformed},
                  {value_of(6), malformed},
                  {missing, missing},
                });
}

TEST_F(SparkExactLookupTest, VariantConstructorChecks)
{
  // Spark's Variant constructor rejects metadata of another version before any step, whatever
  // the path
  auto const arr = build_array({enc_int8(1), enc_int8(2)});
  std::vector<variant_row> const rows{{{0x01, 0x00, 0x00}, arr}, {{0x02, 0x00, 0x00}, arr}};
  expect_lookup(rows, {"$[0]", "$[1]"}, {{value_of(1), malformed}, {value_of(2), malformed}});
}

TEST_F(SparkExactLookupTest, RandomObjectsMatchSpark)
{
  // Random objects around the threshold: sorted, shuffled, duplicate and out-of-range field ids,
  // over dictionaries with multi-byte keys, against the reference implementation of Spark's lookup
  std::mt19937 rng(25454);
  std::vector<std::string> const alphabet{
    "a", "b", "z", "\xC3\xA9", "\xEF\xBC\xA1", "\xF0\x9F\x98\x80"};
  auto random_key = [&] {
    std::string k;
    auto const len = 1 + rng() % 3;
    for (std::size_t i = 0; i < len; ++i) {
      k += alphabet[rng() % alphabet.size()];
    }
    return k;
  };
  std::vector<std::string> paths;
  std::vector<std::string> path_keys;
  for (int i = 0; i < 24; ++i) {
    path_keys.push_back(random_key());
    paths.push_back("$." + path_keys.back());
  }
  std::vector<variant_row> rows;
  for (int r = 0; r < 3000; ++r) {
    auto const n = static_cast<int>(rng() % 6 == 0 ? rng() % 64 : 26 + rng() % 12);
    std::vector<std::string> keys;
    for (int i = 0; i < n + 3; ++i) {
      keys.push_back(i < static_cast<int>(path_keys.size()) && rng() % 2
                       ? path_keys[rng() % path_keys.size()]
                       : random_key());
    }
    // Field slots in UTF-16 key order, as Spark writes them
    std::vector<int> ids(n);
    for (int i = 0; i < n; ++i) {
      ids[i] = static_cast<int>(rng() % keys.size());
    }
    std::stable_sort(
      ids.begin(), ids.end(), [&](int x, int y) { return to_utf16(keys[x]) < to_utf16(keys[y]); });
    switch (rng() % 5) {
      case 0: std::shuffle(ids.begin(), ids.end(), rng); break;
      case 1:
        if (n > 0) { ids[rng() % n] = 200 + static_cast<int>(rng() % 50); }
        break;
      case 2:
        if (n > 1) { ids[rng() % n] = ids[rng() % n]; }
        break;
      default: break;
    }
    std::vector<std::vector<uint8_t>> values;
    for (int i = 0; i < n; ++i) {
      values.push_back(enc_int8(static_cast<int8_t>(rng() % 120)));
    }
    rows.push_back({build_metadata(keys), build_object(ids, values)});
  }
  std::vector<std::vector<lookup_result>> expected;
  for (auto const& key : path_keys) {
    std::vector<lookup_result> per_row;
    for (auto const& row : rows) {
      per_row.push_back(row.value[1] == 0 ? missing : spark_lookup(row, key));
    }
    expected.push_back(per_row);
  }
  expect_lookup(rows, paths, expected);
}

TEST_F(SparkExactLookupTest, ManyKeyChildrenOfSmallObjects)
{
  // More key children than a walking group has lanes, over objects below the threshold, so the
  // children are finished in several rounds
  auto const row = numbered_object(20, {{19, 250}});
  std::vector<std::string> paths;
  std::vector<std::vector<lookup_result>> expected;
  for (int k = 0; k < 22; ++k) {
    paths.push_back(std::format("$.k{:02}", k));
    expected.push_back({k < 19 ? value_of(k) : malformed});
  }
  expect_lookup({row}, paths, expected);
}

TEST_F(SparkExactLookupTest, KeyChildrenInSeveralPasses)
{
  // More key children of one object than a linear scan compares in one pass, so the slots are
  // scanned again for each batch of children; the out-of-range id in the last slot stops the keys
  // still looking in every batch
  auto const row = numbered_object(20, {{19, 250}});
  std::vector<std::string> paths;
  std::vector<std::vector<lookup_result>> expected;
  for (int k = 0; k < 70; ++k) {
    paths.push_back(std::format("$.k{:02}", k));
    expected.push_back({k < 19 ? value_of(k) : malformed});
  }
  expect_lookup({row}, paths, expected);
}

CUDF_TEST_PROGRAM_MAIN()

namespace {

// The targets a path can be flagged for Spark's TRY cast with, in the order of the Spark tables
// below: boolean, tinyint, smallint, int, bigint, float, double, string
std::array<cudf::type_id, 8> const try_cast_targets{cudf::type_id::BOOL8,
                                                    cudf::type_id::INT8,
                                                    cudf::type_id::INT16,
                                                    cudf::type_id::INT32,
                                                    cudf::type_id::INT64,
                                                    cudf::type_id::FLOAT32,
                                                    cudf::type_id::FLOAT64,
                                                    cudf::type_id::STRING};

// One row's expected result for one target: its status, and when it is SUCCESS its value (an
// integer or boolean, the bits of a float, NaN, or the text of a string)
struct try_cell {
  uint8_t status;
  int64_t integer{0};
  uint64_t bits{0};
  bool nan{false};
  std::string text{};
};

try_cell ok_int(int64_t v) { return {static_cast<uint8_t>(op_status::SUCCESS), v}; }
try_cell ok_f32(uint32_t bits) { return {static_cast<uint8_t>(op_status::SUCCESS), 0, bits}; }
try_cell ok_f64(uint64_t bits) { return {static_cast<uint8_t>(op_status::SUCCESS), 0, bits}; }
try_cell ok_nan() { return {static_cast<uint8_t>(op_status::SUCCESS), 0, 0, true}; }
try_cell ok_str(std::string text)
{
  return {static_cast<uint8_t>(op_status::SUCCESS), 0, 0, false, std::move(text)};
}
// Spark's TRY cast gives null
try_cell ovf() { return {static_cast<uint8_t>(op_status::OVERFLOW)}; }
// The pair is left to the caller
try_cell unhandled() { return {static_cast<uint8_t>(op_status::TYPE_MISMATCH)}; }
try_cell malformed_cell() { return {static_cast<uint8_t>(op_status::MALFORMED_VARIANT)}; }

struct try_case {
  std::string label;
  std::vector<uint8_t> value;
  std::array<try_cell, 8> expected;
};

/**
 * @brief Extracts field "a" of rows `{a: value}`, one row per case, under every TRY cast target
 * (plus each target once more without the flag), and checks every row's status, validity, value
 * and source type against the cases.
 */
void expect_try_cases(std::vector<try_case> const& cases)
{
  auto const meta = build_metadata(fused_keys, /*sorted=*/true);
  std::vector<std::vector<uint8_t>> val_rows;
  for (auto const& c : cases) {
    val_rows.push_back(enc_object({{0, c.value}}));
  }
  auto const num_rows = static_cast<cudf::size_type>(val_rows.size());
  auto const col =
    wrap_multi_row_variant(std::vector<std::vector<uint8_t>>(val_rows.size(), meta), val_rows);

  std::vector<std::string_view> paths;
  std::vector<cudf::data_type> types;
  std::vector<bool> flags;
  for (bool const flag : {true, false}) {
    for (auto const id : try_cast_targets) {
      paths.push_back("a");
      types.emplace_back(id);
      flags.push_back(flag);
    }
  }
  expns::extract_variant_fields_options options;
  options.spark_try_cast      = flags;
  options.return_statuses     = true;
  options.return_source_types = true;
  auto const stream           = cudf::test::get_default_stream();
  auto const got = expns::extract_typed_variant_fields(col, paths, types, options, stream);

  for (std::size_t t = 0; t < try_cast_targets.size(); ++t) {
    auto const target = try_cast_targets[t];
    SCOPED_TRACE(cudf::type_to_name(cudf::data_type{target}));
    auto const column   = got.columns->get_column(static_cast<cudf::size_type>(t)).view();
    auto const statuses = cudf::test::to_host<uint8_t>(*got.statuses[t]).first;
    auto const sources  = cudf::test::to_host<uint8_t>(*got.source_types[t]).first;
    auto const plain_statuses =
      cudf::test::to_host<uint8_t>(*got.statuses[t + try_cast_targets.size()]).first;
    std::vector<std::string> texts;
    std::vector<int64_t> integers(num_rows);
    std::vector<uint64_t> bits(num_rows);
    switch (target) {
      case cudf::type_id::STRING: {
        auto const h = cudf::test::to_host<std::string>(column).first;
        texts.assign(h.begin(), h.end());
        break;
      }
      case cudf::type_id::BOOL8: {
        auto const h = cudf::test::to_host<bool>(column).first;
        std::copy(h.begin(), h.end(), integers.begin());
        break;
      }
      case cudf::type_id::INT8: {
        auto const h = cudf::test::to_host<int8_t>(column).first;
        std::copy(h.begin(), h.end(), integers.begin());
        break;
      }
      case cudf::type_id::INT16: {
        auto const h = cudf::test::to_host<int16_t>(column).first;
        std::copy(h.begin(), h.end(), integers.begin());
        break;
      }
      case cudf::type_id::INT32: {
        auto const h = cudf::test::to_host<int32_t>(column).first;
        std::copy(h.begin(), h.end(), integers.begin());
        break;
      }
      case cudf::type_id::INT64: {
        auto const h = cudf::test::to_host<int64_t>(column).first;
        std::copy(h.begin(), h.end(), integers.begin());
        break;
      }
      case cudf::type_id::FLOAT32: {
        auto const h = cudf::test::to_host<float>(column).first;
        std::transform(h.begin(), h.end(), bits.begin(), [](float v) {
          return uint64_t{std::bit_cast<uint32_t>(v)};
        });
        break;
      }
      default: {
        auto const h = cudf::test::to_host<double>(column).first;
        std::transform(
          h.begin(), h.end(), bits.begin(), [](double v) { return std::bit_cast<uint64_t>(v); });
      }
    }
    auto const mask =
      column.nullable() ? cudf::test::bitmask_to_host(column) : std::vector<cudf::bitmask_type>{};
    cudf::size_type successes = 0;
    for (cudf::size_type row = 0; row < num_rows; ++row) {
      auto const& c    = cases[row];
      auto const& cell = c.expected[t];
      SCOPED_TRACE(c.label);
      EXPECT_EQ(int{statuses[row]}, int{cell.status});
      bool const is_valid = mask.empty() || cudf::bit_is_set(mask.data(), row);
      EXPECT_EQ(is_valid, cell.status == static_cast<uint8_t>(op_status::SUCCESS));
      // Without the flag the row is what the plain decode gives, and only a value of another
      // type is converted with it
      if (plain_statuses[row] != static_cast<uint8_t>(op_status::TYPE_MISMATCH)) {
        EXPECT_EQ(int{statuses[row]}, int{plain_statuses[row]});
      }
      if (statuses[row] == static_cast<uint8_t>(op_status::TYPE_MISMATCH)) {
        EXPECT_NE(int{sources[row]}, int{expns::variant_no_source_type});
      } else {
        EXPECT_EQ(int{sources[row]}, int{expns::variant_no_source_type});
      }
      if (cell.status != static_cast<uint8_t>(op_status::SUCCESS) || !is_valid) { continue; }
      ++successes;
      switch (target) {
        case cudf::type_id::STRING: EXPECT_EQ(texts[row], cell.text); break;
        case cudf::type_id::FLOAT32:
          if (cell.nan) {
            EXPECT_TRUE(std::isnan(std::bit_cast<float>(static_cast<uint32_t>(bits[row]))));
          } else {
            EXPECT_EQ(bits[row], cell.bits)
              << std::bit_cast<float>(static_cast<uint32_t>(bits[row]));
          }
          break;
        case cudf::type_id::FLOAT64:
          if (cell.nan) {
            EXPECT_TRUE(std::isnan(std::bit_cast<double>(bits[row])));
          } else {
            EXPECT_EQ(bits[row], cell.bits) << std::bit_cast<double>(bits[row]);
          }
          break;
        default: EXPECT_EQ(integers[row], cell.integer);
      }
    }
    EXPECT_EQ(column.null_count(), num_rows - successes);
  }
}

}  // namespace

struct SparkTryCastTest : public cudf::test::BaseFixture {};

// Every row of this table was produced by CPU Spark 4.1.1 (spark-4.1.1-bin-hadoop3, local, Java
// 17): `try_variant_get(v, '$', t)` for t in boolean, tinyint, smallint, int, bigint, float, double
// and string, with v = parse_json('<integer or decimal text>'), parse_json('true' / 'false'),
// CAST(CAST('<text>' AS DOUBLE) AS VARIANT) or CAST(CAST('<text>' AS FLOAT) AS VARIANT)
// (multifield-native/coerce/n3-n4/spark/spark_expected.py, expected.json). The values are
// encoded as Spark stores them (the smallest integer width, the decimal width that holds the
// text's digits and scale). A null from Spark is OVERFLOW here; a pair that the native code leaves
// to the caller is TYPE_MISMATCH (DOUBLE and FLOAT to STRING, and decimals to DOUBLE or FLOAT
// outside the exactly computed range); every other result is Spark's.
TEST_F(SparkTryCastTest, MatchesSpark411)
{
  // clang-format off
  std::vector<try_case> const cases{
    {"long 0",
     enc_int8(0),
     {ok_int(0), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_f32(0x00000000U), ok_f64(0x0000000000000000ULL), ok_str("0")}},
    {"long 1",
     enc_int8(1),
     {ok_int(1), ok_int(1LL), ok_int(1LL), ok_int(1LL), ok_int(1LL), ok_f32(0x3f800000U), ok_f64(0x3ff0000000000000ULL), ok_str("1")}},
    {"long -1",
     enc_int8(-1),
     {ok_int(1), ok_int(-1LL), ok_int(-1LL), ok_int(-1LL), ok_int(-1LL), ok_f32(0xbf800000U), ok_f64(0xbff0000000000000ULL), ok_str("-1")}},
    {"long 7",
     enc_int8(7),
     {ok_int(1), ok_int(7LL), ok_int(7LL), ok_int(7LL), ok_int(7LL), ok_f32(0x40e00000U), ok_f64(0x401c000000000000ULL), ok_str("7")}},
    {"long 127",
     enc_int8(127),
     {ok_int(1), ok_int(127LL), ok_int(127LL), ok_int(127LL), ok_int(127LL), ok_f32(0x42fe0000U), ok_f64(0x405fc00000000000ULL), ok_str("127")}},
    {"long 128",
     enc_int16(128),
     {ok_int(1), ovf(), ok_int(128LL), ok_int(128LL), ok_int(128LL), ok_f32(0x43000000U), ok_f64(0x4060000000000000ULL), ok_str("128")}},
    {"long -128",
     enc_int8(-128),
     {ok_int(1), ok_int(-128LL), ok_int(-128LL), ok_int(-128LL), ok_int(-128LL), ok_f32(0xc3000000U), ok_f64(0xc060000000000000ULL), ok_str("-128")}},
    {"long -129",
     enc_int16(-129),
     {ok_int(1), ovf(), ok_int(-129LL), ok_int(-129LL), ok_int(-129LL), ok_f32(0xc3010000U), ok_f64(0xc060200000000000ULL), ok_str("-129")}},
    {"long 255",
     enc_int16(255),
     {ok_int(1), ovf(), ok_int(255LL), ok_int(255LL), ok_int(255LL), ok_f32(0x437f0000U), ok_f64(0x406fe00000000000ULL), ok_str("255")}},
    {"long 32767",
     enc_int16(32767),
     {ok_int(1), ovf(), ok_int(32767LL), ok_int(32767LL), ok_int(32767LL), ok_f32(0x46fffe00U), ok_f64(0x40dfffc000000000ULL), ok_str("32767")}},
    {"long 32768",
     enc_int32(32768),
     {ok_int(1), ovf(), ovf(), ok_int(32768LL), ok_int(32768LL), ok_f32(0x47000000U), ok_f64(0x40e0000000000000ULL), ok_str("32768")}},
    {"long -32768",
     enc_int16(-32768),
     {ok_int(1), ovf(), ok_int(-32768LL), ok_int(-32768LL), ok_int(-32768LL), ok_f32(0xc7000000U), ok_f64(0xc0e0000000000000ULL), ok_str("-32768")}},
    {"long -32769",
     enc_int32(-32769),
     {ok_int(1), ovf(), ovf(), ok_int(-32769LL), ok_int(-32769LL), ok_f32(0xc7000100U), ok_f64(0xc0e0002000000000ULL), ok_str("-32769")}},
    {"long 65535",
     enc_int32(65535),
     {ok_int(1), ovf(), ovf(), ok_int(65535LL), ok_int(65535LL), ok_f32(0x477fff00U), ok_f64(0x40efffe000000000ULL), ok_str("65535")}},
    {"long 2147483647",
     enc_int32(2147483647),
     {ok_int(1), ovf(), ovf(), ok_int(2147483647LL), ok_int(2147483647LL), ok_f32(0x4f000000U), ok_f64(0x41dfffffffc00000ULL), ok_str("2147483647")}},
    {"long 2147483648",
     enc_int64(2147483648LL),
     {ok_int(1), ovf(), ovf(), ovf(), ok_int(2147483648LL), ok_f32(0x4f000000U), ok_f64(0x41e0000000000000ULL), ok_str("2147483648")}},
    {"long -2147483648",
     enc_int32(-2147483648),
     {ok_int(1), ovf(), ovf(), ok_int(-2147483648LL), ok_int(-2147483648LL), ok_f32(0xcf000000U), ok_f64(0xc1e0000000000000ULL), ok_str("-2147483648")}},
    {"long -2147483649",
     enc_int64(-2147483649LL),
     {ok_int(1), ovf(), ovf(), ovf(), ok_int(-2147483649LL), ok_f32(0xcf000000U), ok_f64(0xc1e0000000200000ULL), ok_str("-2147483649")}},
    {"long 16777216",
     enc_int32(16777216),
     {ok_int(1), ovf(), ovf(), ok_int(16777216LL), ok_int(16777216LL), ok_f32(0x4b800000U), ok_f64(0x4170000000000000ULL), ok_str("16777216")}},
    {"long 16777217",
     enc_int32(16777217),
     {ok_int(1), ovf(), ovf(), ok_int(16777217LL), ok_int(16777217LL), ok_f32(0x4b800000U), ok_f64(0x4170000010000000ULL), ok_str("16777217")}},
    {"long 16777219",
     enc_int32(16777219),
     {ok_int(1), ovf(), ovf(), ok_int(16777219LL), ok_int(16777219LL), ok_f32(0x4b800002U), ok_f64(0x4170000030000000ULL), ok_str("16777219")}},
    {"long 123456789",
     enc_int32(123456789),
     {ok_int(1), ovf(), ovf(), ok_int(123456789LL), ok_int(123456789LL), ok_f32(0x4ceb79a3U), ok_f64(0x419d6f3454000000ULL), ok_str("123456789")}},
    {"long 9007199254740991",
     enc_int64(9007199254740991LL),
     {ok_int(1), ovf(), ovf(), ovf(), ok_int(9007199254740991LL), ok_f32(0x5a000000U), ok_f64(0x433fffffffffffffULL), ok_str("9007199254740991")}},
    {"long 9007199254740992",
     enc_int64(9007199254740992LL),
     {ok_int(1), ovf(), ovf(), ovf(), ok_int(9007199254740992LL), ok_f32(0x5a000000U), ok_f64(0x4340000000000000ULL), ok_str("9007199254740992")}},
    {"long 9007199254740993",
     enc_int64(9007199254740993LL),
     {ok_int(1), ovf(), ovf(), ovf(), ok_int(9007199254740993LL), ok_f32(0x5a000000U), ok_f64(0x4340000000000000ULL), ok_str("9007199254740993")}},
    {"long 9007199254740995",
     enc_int64(9007199254740995LL),
     {ok_int(1), ovf(), ovf(), ovf(), ok_int(9007199254740995LL), ok_f32(0x5a000000U), ok_f64(0x4340000000000002ULL), ok_str("9007199254740995")}},
    {"long 4611686018427387905",
     enc_int64(4611686018427387905LL),
     {ok_int(1), ovf(), ovf(), ovf(), ok_int(4611686018427387905LL), ok_f32(0x5e800000U), ok_f64(0x43d0000000000000ULL), ok_str("4611686018427387905")}},
    {"long 9223372036854775807",
     enc_int64(9223372036854775807LL),
     {ok_int(1), ovf(), ovf(), ovf(), ok_int(9223372036854775807LL), ok_f32(0x5f000000U), ok_f64(0x43e0000000000000ULL), ok_str("9223372036854775807")}},
    {"long -9223372036854775808",
     enc_int64(std::numeric_limits<int64_t>::min()),
     {ok_int(1), ovf(), ovf(), ovf(), ok_int(std::numeric_limits<int64_t>::min()), ok_f32(0xdf000000U), ok_f64(0xc3e0000000000000ULL), ok_str("-9223372036854775808")}},
    {"long -9223372036854775807",
     enc_int64(-9223372036854775807LL),
     {ok_int(1), ovf(), ovf(), ovf(), ok_int(-9223372036854775807LL), ok_f32(0xdf000000U), ok_f64(0xc3e0000000000000ULL), ok_str("-9223372036854775807")}},
    {"long 1000000000000",
     enc_int64(1000000000000LL),
     {ok_int(1), ovf(), ovf(), ovf(), ok_int(1000000000000LL), ok_f32(0x5368d4a5U), ok_f64(0x426d1a94a2000000ULL), ok_str("1000000000000")}},
    {"double 0.0",
     enc_float64(std::bit_cast<double>(uint64_t{0x0000000000000000ULL})),
     {ok_int(0), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_f32(0x00000000U), ok_f64(0x0000000000000000ULL), unhandled()}},
    {"double -0.0",
     enc_float64(std::bit_cast<double>(uint64_t{0x8000000000000000ULL})),
     {ok_int(0), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_f32(0x80000000U), ok_f64(0x8000000000000000ULL), unhandled()}},
    {"double 1.0",
     enc_float64(std::bit_cast<double>(uint64_t{0x3ff0000000000000ULL})),
     {ok_int(1), ok_int(1LL), ok_int(1LL), ok_int(1LL), ok_int(1LL), ok_f32(0x3f800000U), ok_f64(0x3ff0000000000000ULL), unhandled()}},
    {"double 1.5",
     enc_float64(std::bit_cast<double>(uint64_t{0x3ff8000000000000ULL})),
     {ok_int(1), ok_int(1LL), ok_int(1LL), ok_int(1LL), ok_int(1LL), ok_f32(0x3fc00000U), ok_f64(0x3ff8000000000000ULL), unhandled()}},
    {"double -1.5",
     enc_float64(std::bit_cast<double>(uint64_t{0xbff8000000000000ULL})),
     {ok_int(1), ok_int(-1LL), ok_int(-1LL), ok_int(-1LL), ok_int(-1LL), ok_f32(0xbfc00000U), ok_f64(0xbff8000000000000ULL), unhandled()}},
    {"double 2.5",
     enc_float64(std::bit_cast<double>(uint64_t{0x4004000000000000ULL})),
     {ok_int(1), ok_int(2LL), ok_int(2LL), ok_int(2LL), ok_int(2LL), ok_f32(0x40200000U), ok_f64(0x4004000000000000ULL), unhandled()}},
    {"double -2.5",
     enc_float64(std::bit_cast<double>(uint64_t{0xc004000000000000ULL})),
     {ok_int(1), ok_int(-2LL), ok_int(-2LL), ok_int(-2LL), ok_int(-2LL), ok_f32(0xc0200000U), ok_f64(0xc004000000000000ULL), unhandled()}},
    {"double 0.9999999",
     enc_float64(std::bit_cast<double>(uint64_t{0x3fefffffca501acbULL})),
     {ok_int(1), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_f32(0x3f7ffffeU), ok_f64(0x3fefffffca501acbULL), unhandled()}},
    {"double -0.9999999",
     enc_float64(std::bit_cast<double>(uint64_t{0xbfefffffca501acbULL})),
     {ok_int(1), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_f32(0xbf7ffffeU), ok_f64(0xbfefffffca501acbULL), unhandled()}},
    {"double 127.9",
     enc_float64(std::bit_cast<double>(uint64_t{0x405ff9999999999aULL})),
     {ok_int(1), ok_int(127LL), ok_int(127LL), ok_int(127LL), ok_int(127LL), ok_f32(0x42ffcccdU), ok_f64(0x405ff9999999999aULL), unhandled()}},
    {"double 128.0",
     enc_float64(std::bit_cast<double>(uint64_t{0x4060000000000000ULL})),
     {ok_int(1), ovf(), ok_int(128LL), ok_int(128LL), ok_int(128LL), ok_f32(0x43000000U), ok_f64(0x4060000000000000ULL), unhandled()}},
    {"double -128.9",
     enc_float64(std::bit_cast<double>(uint64_t{0xc0601ccccccccccdULL})),
     {ok_int(1), ok_int(-128LL), ok_int(-128LL), ok_int(-128LL), ok_int(-128LL), ok_f32(0xc300e666U), ok_f64(0xc0601ccccccccccdULL), unhandled()}},
    {"double -129.0",
     enc_float64(std::bit_cast<double>(uint64_t{0xc060200000000000ULL})),
     {ok_int(1), ovf(), ok_int(-129LL), ok_int(-129LL), ok_int(-129LL), ok_f32(0xc3010000U), ok_f64(0xc060200000000000ULL), unhandled()}},
    {"double 32767.99",
     enc_float64(std::bit_cast<double>(uint64_t{0x40dfffff5c28f5c3ULL})),
     {ok_int(1), ovf(), ok_int(32767LL), ok_int(32767LL), ok_int(32767LL), ok_f32(0x46fffffbU), ok_f64(0x40dfffff5c28f5c3ULL), unhandled()}},
    {"double 32768.0",
     enc_float64(std::bit_cast<double>(uint64_t{0x40e0000000000000ULL})),
     {ok_int(1), ovf(), ovf(), ok_int(32768LL), ok_int(32768LL), ok_f32(0x47000000U), ok_f64(0x40e0000000000000ULL), unhandled()}},
    {"double -32768.99",
     enc_float64(std::bit_cast<double>(uint64_t{0xc0e0001fae147ae1ULL})),
     {ok_int(1), ovf(), ok_int(-32768LL), ok_int(-32768LL), ok_int(-32768LL), ok_f32(0xc70000fdU), ok_f64(0xc0e0001fae147ae1ULL), unhandled()}},
    {"double 2147483647.5",
     enc_float64(std::bit_cast<double>(uint64_t{0x41dfffffffe00000ULL})),
     {ok_int(1), ovf(), ovf(), ok_int(2147483647LL), ok_int(2147483647LL), ok_f32(0x4f000000U), ok_f64(0x41dfffffffe00000ULL), unhandled()}},
    {"double 2147483648.0",
     enc_float64(std::bit_cast<double>(uint64_t{0x41e0000000000000ULL})),
     {ok_int(1), ovf(), ovf(), ovf(), ok_int(2147483648LL), ok_f32(0x4f000000U), ok_f64(0x41e0000000000000ULL), unhandled()}},
    {"double -2147483648.9",
     enc_float64(std::bit_cast<double>(uint64_t{0xc1e00000001ccccdULL})),
     {ok_int(1), ovf(), ovf(), ok_int(-2147483648LL), ok_int(-2147483648LL), ok_f32(0xcf000000U), ok_f64(0xc1e00000001ccccdULL), unhandled()}},
    {"double -2147483649.0",
     enc_float64(std::bit_cast<double>(uint64_t{0xc1e0000000200000ULL})),
     {ok_int(1), ovf(), ovf(), ovf(), ok_int(-2147483649LL), ok_f32(0xcf000000U), ok_f64(0xc1e0000000200000ULL), unhandled()}},
    {"double 9.223372036854775E18",
     enc_float64(std::bit_cast<double>(uint64_t{0x43dfffffffffffffULL})),
     {ok_int(1), ovf(), ovf(), ovf(), ok_int(9223372036854774784LL), ok_f32(0x5f000000U), ok_f64(0x43dfffffffffffffULL), unhandled()}},
    {"double 9.2233720368547758E18",
     enc_float64(std::bit_cast<double>(uint64_t{0x43e0000000000000ULL})),
     {ok_int(1), ovf(), ovf(), ovf(), ok_int(9223372036854775807LL), ok_f32(0x5f000000U), ok_f64(0x43e0000000000000ULL), unhandled()}},
    {"double -9.2233720368547758E18",
     enc_float64(std::bit_cast<double>(uint64_t{0xc3e0000000000000ULL})),
     {ok_int(1), ovf(), ovf(), ovf(), ok_int(std::numeric_limits<int64_t>::min()), ok_f32(0xdf000000U), ok_f64(0xc3e0000000000000ULL), unhandled()}},
    {"double -9.223372036854777E18",
     enc_float64(std::bit_cast<double>(uint64_t{0xc3e0000000000001ULL})),
     {ok_int(1), ovf(), ovf(), ovf(), ovf(), ok_f32(0xdf000000U), ok_f64(0xc3e0000000000001ULL), unhandled()}},
    {"double 1.8446744073709552E19",
     enc_float64(std::bit_cast<double>(uint64_t{0x43f0000000000000ULL})),
     {ok_int(1), ovf(), ovf(), ovf(), ovf(), ok_f32(0x5f800000U), ok_f64(0x43f0000000000000ULL), unhandled()}},
    {"double 1.0E19",
     enc_float64(std::bit_cast<double>(uint64_t{0x43e158e460913d00ULL})),
     {ok_int(1), ovf(), ovf(), ovf(), ovf(), ok_f32(0x5f0ac723U), ok_f64(0x43e158e460913d00ULL), unhandled()}},
    {"double NaN",
     enc_float64(std::bit_cast<double>(uint64_t{0x7ff8000000000000ULL})),
     {ok_int(1), ovf(), ovf(), ovf(), ovf(), ok_nan(), ok_nan(), unhandled()}},
    {"double Infinity",
     enc_float64(std::bit_cast<double>(uint64_t{0x7ff0000000000000ULL})),
     {ok_int(1), ovf(), ovf(), ovf(), ovf(), ok_f32(0x7f800000U), ok_f64(0x7ff0000000000000ULL), unhandled()}},
    {"double -Infinity",
     enc_float64(std::bit_cast<double>(uint64_t{0xfff0000000000000ULL})),
     {ok_int(1), ovf(), ovf(), ovf(), ovf(), ok_f32(0xff800000U), ok_f64(0xfff0000000000000ULL), unhandled()}},
    {"double 1.0E300",
     enc_float64(std::bit_cast<double>(uint64_t{0x7e37e43c8800759cULL})),
     {ok_int(1), ovf(), ovf(), ovf(), ovf(), ok_f32(0x7f800000U), ok_f64(0x7e37e43c8800759cULL), unhandled()}},
    {"double -1.0E300",
     enc_float64(std::bit_cast<double>(uint64_t{0xfe37e43c8800759cULL})),
     {ok_int(1), ovf(), ovf(), ovf(), ovf(), ok_f32(0xff800000U), ok_f64(0xfe37e43c8800759cULL), unhandled()}},
    {"double 3.4028234663852886E38",
     enc_float64(std::bit_cast<double>(uint64_t{0x47efffffe0000000ULL})),
     {ok_int(1), ovf(), ovf(), ovf(), ovf(), ok_f32(0x7f7fffffU), ok_f64(0x47efffffe0000000ULL), unhandled()}},
    {"double 3.4028235677973366E38",
     enc_float64(std::bit_cast<double>(uint64_t{0x47effffff0000000ULL})),
     {ok_int(1), ovf(), ovf(), ovf(), ovf(), ok_f32(0x7f800000U), ok_f64(0x47effffff0000000ULL), unhandled()}},
    {"double 3.402823567797337E38",
     enc_float64(std::bit_cast<double>(uint64_t{0x47effffff0000001ULL})),
     {ok_int(1), ovf(), ovf(), ovf(), ovf(), ok_f32(0x7f800000U), ok_f64(0x47effffff0000001ULL), unhandled()}},
    {"double 1.0E-50",
     enc_float64(std::bit_cast<double>(uint64_t{0x358dee7a4ad4b81fULL})),
     {ok_int(1), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_f32(0x00000000U), ok_f64(0x358dee7a4ad4b81fULL), unhandled()}},
    {"double 1.401298464324817E-45",
     enc_float64(std::bit_cast<double>(uint64_t{0x36a0000000000000ULL})),
     {ok_int(1), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_f32(0x00000001U), ok_f64(0x36a0000000000000ULL), unhandled()}},
    {"double 7.006492321624085E-46",
     enc_float64(std::bit_cast<double>(uint64_t{0x3690000000000000ULL})),
     {ok_int(1), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_f32(0x00000000U), ok_f64(0x3690000000000000ULL), unhandled()}},
    {"double 4.9E-324",
     enc_float64(std::bit_cast<double>(uint64_t{0x0000000000000001ULL})),
     {ok_int(1), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_f32(0x00000000U), ok_f64(0x0000000000000001ULL), unhandled()}},
    {"double 0.1",
     enc_float64(std::bit_cast<double>(uint64_t{0x3fb999999999999aULL})),
     {ok_int(1), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_f32(0x3dcccccdU), ok_f64(0x3fb999999999999aULL), unhandled()}},
    {"double 1.0E-7",
     enc_float64(std::bit_cast<double>(uint64_t{0x3e7ad7f29abcaf48ULL})),
     {ok_int(1), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_f32(0x33d6bf95U), ok_f64(0x3e7ad7f29abcaf48ULL), unhandled()}},
    {"double 123456.789",
     enc_float64(std::bit_cast<double>(uint64_t{0x40fe240c9fbe76c9ULL})),
     {ok_int(1), ovf(), ovf(), ok_int(123456LL), ok_int(123456LL), ok_f32(0x47f12065U), ok_f64(0x40fe240c9fbe76c9ULL), unhandled()}},
    {"double 9.007199254740993E15",
     enc_float64(std::bit_cast<double>(uint64_t{0x4340000000000000ULL})),
     {ok_int(1), ovf(), ovf(), ovf(), ok_int(9007199254740992LL), ok_f32(0x5a000000U), ok_f64(0x4340000000000000ULL), unhandled()}},
    {"double 1.0E20",
     enc_float64(std::bit_cast<double>(uint64_t{0x4415af1d78b58c40ULL})),
     {ok_int(1), ovf(), ovf(), ovf(), ovf(), ok_f32(0x60ad78ecU), ok_f64(0x4415af1d78b58c40ULL), unhandled()}},
    {"double -1.0E-300",
     enc_float64(std::bit_cast<double>(uint64_t{0x81a56e1fc2f8f359ULL})),
     {ok_int(1), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_f32(0x80000000U), ok_f64(0x81a56e1fc2f8f359ULL), unhandled()}},
    {"float 0.0",
     enc_float32(std::bit_cast<float>(uint32_t{0x00000000U})),
     {ok_int(0), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_f32(0x00000000U), ok_f64(0x0000000000000000ULL), unhandled()}},
    {"float -0.0",
     enc_float32(std::bit_cast<float>(uint32_t{0x80000000U})),
     {ok_int(0), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_f32(0x80000000U), ok_f64(0x8000000000000000ULL), unhandled()}},
    {"float 1.5",
     enc_float32(std::bit_cast<float>(uint32_t{0x3fc00000U})),
     {ok_int(1), ok_int(1LL), ok_int(1LL), ok_int(1LL), ok_int(1LL), ok_f32(0x3fc00000U), ok_f64(0x3ff8000000000000ULL), unhandled()}},
    {"float -2.5",
     enc_float32(std::bit_cast<float>(uint32_t{0xc0200000U})),
     {ok_int(1), ok_int(-2LL), ok_int(-2LL), ok_int(-2LL), ok_int(-2LL), ok_f32(0xc0200000U), ok_f64(0xc004000000000000ULL), unhandled()}},
    {"float 0.1",
     enc_float32(std::bit_cast<float>(uint32_t{0x3dcccccdU})),
     {ok_int(1), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_f32(0x3dcccccdU), ok_f64(0x3fb99999a0000000ULL), unhandled()}},
    {"float 2.14748352E9",
     enc_float32(std::bit_cast<float>(uint32_t{0x4effffffU})),
     {ok_int(1), ovf(), ovf(), ok_int(2147483520LL), ok_int(2147483520LL), ok_f32(0x4effffffU), ok_f64(0x41dfffffe0000000ULL), unhandled()}},
    {"float 2.14748365E9",
     enc_float32(std::bit_cast<float>(uint32_t{0x4f000000U})),
     {ok_int(1), ovf(), ovf(), ovf(), ok_int(2147483648LL), ok_f32(0x4f000000U), ok_f64(0x41e0000000000000ULL), unhandled()}},
    {"float -2.14748365E9",
     enc_float32(std::bit_cast<float>(uint32_t{0xcf000000U})),
     {ok_int(1), ovf(), ovf(), ok_int(-2147483648LL), ok_int(-2147483648LL), ok_f32(0xcf000000U), ok_f64(0xc1e0000000000000ULL), unhandled()}},
    {"float -2.14748378E9",
     enc_float32(std::bit_cast<float>(uint32_t{0xcf000001U})),
     {ok_int(1), ovf(), ovf(), ovf(), ok_int(-2147483904LL), ok_f32(0xcf000001U), ok_f64(0xc1e0000020000000ULL), unhandled()}},
    {"float 9.223372E18",
     enc_float32(std::bit_cast<float>(uint32_t{0x5f000000U})),
     {ok_int(1), ovf(), ovf(), ovf(), ok_int(9223372036854775807LL), ok_f32(0x5f000000U), ok_f64(0x43e0000000000000ULL), unhandled()}},
    {"float -9.223372E18",
     enc_float32(std::bit_cast<float>(uint32_t{0xdf000000U})),
     {ok_int(1), ovf(), ovf(), ovf(), ok_int(std::numeric_limits<int64_t>::min()), ok_f32(0xdf000000U), ok_f64(0xc3e0000000000000ULL), unhandled()}},
    {"float 9.2233725E18",
     enc_float32(std::bit_cast<float>(uint32_t{0x5f000000U})),
     {ok_int(1), ovf(), ovf(), ovf(), ok_int(9223372036854775807LL), ok_f32(0x5f000000U), ok_f64(0x43e0000000000000ULL), unhandled()}},
    {"float 1.0E20",
     enc_float32(std::bit_cast<float>(uint32_t{0x60ad78ecU})),
     {ok_int(1), ovf(), ovf(), ovf(), ovf(), ok_f32(0x60ad78ecU), ok_f64(0x4415af1d80000000ULL), unhandled()}},
    {"float NaN",
     enc_float32(std::bit_cast<float>(uint32_t{0x7fc00000U})),
     {ok_int(1), ovf(), ovf(), ovf(), ovf(), ok_nan(), ok_nan(), unhandled()}},
    {"float Infinity",
     enc_float32(std::bit_cast<float>(uint32_t{0x7f800000U})),
     {ok_int(1), ovf(), ovf(), ovf(), ovf(), ok_f32(0x7f800000U), ok_f64(0x7ff0000000000000ULL), unhandled()}},
    {"float -Infinity",
     enc_float32(std::bit_cast<float>(uint32_t{0xff800000U})),
     {ok_int(1), ovf(), ovf(), ovf(), ovf(), ok_f32(0xff800000U), ok_f64(0xfff0000000000000ULL), unhandled()}},
    {"float 3.4028235E38",
     enc_float32(std::bit_cast<float>(uint32_t{0x7f7fffffU})),
     {ok_int(1), ovf(), ovf(), ovf(), ovf(), ok_f32(0x7f7fffffU), ok_f64(0x47efffffe0000000ULL), unhandled()}},
    {"float 1.4E-45",
     enc_float32(std::bit_cast<float>(uint32_t{0x00000001U})),
     {ok_int(1), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_f32(0x00000001U), ok_f64(0x36a0000000000000ULL), unhandled()}},
    {"float 16777216.0",
     enc_float32(std::bit_cast<float>(uint32_t{0x4b800000U})),
     {ok_int(1), ovf(), ovf(), ok_int(16777216LL), ok_int(16777216LL), ok_f32(0x4b800000U), ok_f64(0x4170000000000000ULL), unhandled()}},
    {"float 16777218.0",
     enc_float32(std::bit_cast<float>(uint32_t{0x4b800001U})),
     {ok_int(1), ovf(), ovf(), ok_int(16777218LL), ok_int(16777218LL), ok_f32(0x4b800001U), ok_f64(0x4170000020000000ULL), unhandled()}},
    {"float 127.5",
     enc_float32(std::bit_cast<float>(uint32_t{0x42ff0000U})),
     {ok_int(1), ok_int(127LL), ok_int(127LL), ok_int(127LL), ok_int(127LL), ok_f32(0x42ff0000U), ok_f64(0x405fe00000000000ULL), unhandled()}},
    {"float -128.5",
     enc_float32(std::bit_cast<float>(uint32_t{0xc3008000U})),
     {ok_int(1), ok_int(-128LL), ok_int(-128LL), ok_int(-128LL), ok_int(-128LL), ok_f32(0xc3008000U), ok_f64(0xc060100000000000ULL), unhandled()}},
    {"float 32767.9",
     enc_float32(std::bit_cast<float>(uint32_t{0x46ffffcdU})),
     {ok_int(1), ovf(), ok_int(32767LL), ok_int(32767LL), ok_int(32767LL), ok_f32(0x46ffffcdU), ok_f64(0x40dffff9a0000000ULL), unhandled()}},
    {"float 1.0E-7",
     enc_float32(std::bit_cast<float>(uint32_t{0x33d6bf95U})),
     {ok_int(1), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_f32(0x33d6bf95U), ok_f64(0x3e7ad7f2a0000000ULL), unhandled()}},
    {"decimal 0.0",
     enc_decimal4(0, 1),
     {ok_int(0), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_f32(0x00000000U), ok_f64(0x0000000000000000ULL), ok_str("0")}},
    {"decimal 0.00000",
     enc_decimal4(0, 5),
     {ok_int(0), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_f32(0x00000000U), ok_f64(0x0000000000000000ULL), ok_str("0")}},
    {"decimal -0.0",
     enc_decimal4(0, 1),
     {ok_int(0), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_f32(0x00000000U), ok_f64(0x0000000000000000ULL), ok_str("0")}},
    {"decimal 1.0",
     enc_decimal4(10, 1),
     {ok_int(1), ok_int(1LL), ok_int(1LL), ok_int(1LL), ok_int(1LL), ok_f32(0x3f800000U), ok_f64(0x3ff0000000000000ULL), ok_str("1")}},
    {"decimal 1.500",
     enc_decimal4(1500, 3),
     {ok_int(1), ok_int(1LL), ok_int(1LL), ok_int(1LL), ok_int(1LL), ok_f32(0x3fc00000U), ok_f64(0x3ff8000000000000ULL), ok_str("1.5")}},
    {"decimal -1.500",
     enc_decimal4(-1500, 3),
     {ok_int(1), ok_int(-1LL), ok_int(-1LL), ok_int(-1LL), ok_int(-1LL), ok_f32(0xbfc00000U), ok_f64(0xbff8000000000000ULL), ok_str("-1.5")}},
    {"decimal 0.5",
     enc_decimal4(5, 1),
     {ok_int(1), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_f32(0x3f000000U), ok_f64(0x3fe0000000000000ULL), ok_str("0.5")}},
    {"decimal -0.5",
     enc_decimal4(-5, 1),
     {ok_int(1), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_f32(0xbf000000U), ok_f64(0xbfe0000000000000ULL), ok_str("-0.5")}},
    {"decimal 0.0000001",
     enc_decimal4(1, 7),
     {ok_int(1), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_f32(0x33d6bf95U), ok_f64(0x3e7ad7f29abcaf48ULL), ok_str("0.0000001")}},
    {"decimal 0.00000010",
     enc_decimal4(10, 8),
     {ok_int(1), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_f32(0x33d6bf95U), ok_f64(0x3e7ad7f29abcaf48ULL), ok_str("0.0000001")}},
    {"decimal 0.000001",
     enc_decimal4(1, 6),
     {ok_int(1), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_f32(0x358637bdU), ok_f64(0x3eb0c6f7a0b5ed8dULL), ok_str("0.000001")}},
    {"decimal 0.0000010",
     enc_decimal4(10, 7),
     {ok_int(1), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_f32(0x358637bdU), ok_f64(0x3eb0c6f7a0b5ed8dULL), ok_str("0.000001")}},
    {"decimal -0.0000001",
     enc_decimal4(-1, 7),
     {ok_int(1), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_f32(0xb3d6bf95U), ok_f64(0xbe7ad7f29abcaf48ULL), ok_str("-0.0000001")}},
    {"decimal 123.4500",
     enc_decimal4(1234500, 4),
     {ok_int(1), ok_int(123LL), ok_int(123LL), ok_int(123LL), ok_int(123LL), ok_f32(0x42f6e666U), ok_f64(0x405edccccccccccdULL), ok_str("123.45")}},
    {"decimal 100.0",
     enc_decimal4(1000, 1),
     {ok_int(1), ok_int(100LL), ok_int(100LL), ok_int(100LL), ok_int(100LL), ok_f32(0x42c80000U), ok_f64(0x4059000000000000ULL), ok_str("100")}},
    {"decimal 100.00",
     enc_decimal4(10000, 2),
     {ok_int(1), ok_int(100LL), ok_int(100LL), ok_int(100LL), ok_int(100LL), ok_f32(0x42c80000U), ok_f64(0x4059000000000000ULL), ok_str("100")}},
    {"decimal 1000000.0",
     enc_decimal4(10000000, 1),
     {ok_int(1), ovf(), ovf(), ok_int(1000000LL), ok_int(1000000LL), ok_f32(0x49742400U), ok_f64(0x412e848000000000ULL), ok_str("1000000")}},
    {"decimal 10.10",
     enc_decimal4(1010, 2),
     {ok_int(1), ok_int(10LL), ok_int(10LL), ok_int(10LL), ok_int(10LL), ok_f32(0x4121999aU), ok_f64(0x4024333333333333ULL), ok_str("10.1")}},
    {"decimal 1.1",
     enc_decimal4(11, 1),
     {ok_int(1), ok_int(1LL), ok_int(1LL), ok_int(1LL), ok_int(1LL), ok_f32(0x3f8ccccdU), ok_f64(0x3ff199999999999aULL), ok_str("1.1")}},
    {"decimal 0.1",
     enc_decimal4(1, 1),
     {ok_int(1), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_f32(0x3dcccccdU), ok_f64(0x3fb999999999999aULL), ok_str("0.1")}},
    {"decimal 0.2",
     enc_decimal4(2, 1),
     {ok_int(1), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_f32(0x3e4ccccdU), ok_f64(0x3fc999999999999aULL), ok_str("0.2")}},
    {"decimal 0.3",
     enc_decimal4(3, 1),
     {ok_int(1), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_f32(0x3e99999aU), ok_f64(0x3fd3333333333333ULL), ok_str("0.3")}},
    {"decimal 3.14159",
     enc_decimal4(314159, 5),
     {ok_int(1), ok_int(3LL), ok_int(3LL), ok_int(3LL), ok_int(3LL), ok_f32(0x40490fd0U), ok_f64(0x400921f9f01b866eULL), ok_str("3.14159")}},
    {"decimal -3.14159",
     enc_decimal4(-314159, 5),
     {ok_int(1), ok_int(-3LL), ok_int(-3LL), ok_int(-3LL), ok_int(-3LL), ok_f32(0xc0490fd0U), ok_f64(0xc00921f9f01b866eULL), ok_str("-3.14159")}},
    {"decimal 127.9",
     enc_decimal4(1279, 1),
     {ok_int(1), ok_int(127LL), ok_int(127LL), ok_int(127LL), ok_int(127LL), ok_f32(0x42ffcccdU), ok_f64(0x405ff9999999999aULL), ok_str("127.9")}},
    {"decimal 127.99999999999999999",
     enc_decimal16(((__int128_t{0LL} << 64) | __int128_t{0xb1a2bc2ec4ffffffULL}), 17),
     {ok_int(1), ovf(), ok_int(128LL), ok_int(128LL), ok_int(127LL), unhandled(), unhandled(), ok_str("127.99999999999999999")}},
    {"decimal 128.0",
     enc_decimal4(1280, 1),
     {ok_int(1), ovf(), ok_int(128LL), ok_int(128LL), ok_int(128LL), ok_f32(0x43000000U), ok_f64(0x4060000000000000ULL), ok_str("128")}},
    {"decimal -128.9",
     enc_decimal4(-1289, 1),
     {ok_int(1), ok_int(-128LL), ok_int(-128LL), ok_int(-128LL), ok_int(-128LL), ok_f32(0xc300e666U), ok_f64(0xc0601ccccccccccdULL), ok_str("-128.9")}},
    {"decimal -128.99999999999999999",
     enc_decimal16(((__int128_t{-1LL} << 64) | __int128_t{0x4cf9fe58dd760001ULL}), 17),
     {ok_int(1), ovf(), ok_int(-129LL), ok_int(-129LL), ok_int(-128LL), unhandled(), unhandled(), ok_str("-128.99999999999999999")}},
    {"decimal -129.0",
     enc_decimal4(-1290, 1),
     {ok_int(1), ovf(), ok_int(-129LL), ok_int(-129LL), ok_int(-129LL), ok_f32(0xc3010000U), ok_f64(0xc060200000000000ULL), ok_str("-129")}},
    {"decimal 32767.5",
     enc_decimal4(327675, 1),
     {ok_int(1), ovf(), ok_int(32767LL), ok_int(32767LL), ok_int(32767LL), ok_f32(0x46ffff00U), ok_f64(0x40dfffe000000000ULL), ok_str("32767.5")}},
    {"decimal 32768.0",
     enc_decimal4(327680, 1),
     {ok_int(1), ovf(), ovf(), ok_int(32768LL), ok_int(32768LL), ok_f32(0x47000000U), ok_f64(0x40e0000000000000ULL), ok_str("32768")}},
    {"decimal -32768.9",
     enc_decimal4(-327689, 1),
     {ok_int(1), ovf(), ok_int(-32768LL), ok_int(-32768LL), ok_int(-32768LL), ok_f32(0xc70000e6U), ok_f64(0xc0e0001ccccccccdULL), ok_str("-32768.9")}},
    {"decimal 2147483647.4",
     enc_decimal8(21474836474LL, 1),
     {ok_int(1), ovf(), ovf(), ok_int(2147483647LL), ok_int(2147483647LL), ok_f32(0x4f000000U), ok_f64(0x41dfffffffd9999aULL), ok_str("2147483647.4")}},
    {"decimal 2147483647.9999999",
     enc_decimal8(21474836479999999LL, 7),
     {ok_int(1), ovf(), ovf(), ovf(), ok_int(2147483647LL), unhandled(), unhandled(), ok_str("2147483647.9999999")}},
    {"decimal 2147483647.9999999999",
     enc_decimal16(((__int128_t{1LL} << 64) | __int128_t{0x2a05f1ffffffffffULL}), 10),
     {ok_int(1), ovf(), ovf(), ovf(), ok_int(2147483647LL), unhandled(), unhandled(), ok_str("2147483647.9999999999")}},
    {"decimal 2147483647.99999999999999999999",
     enc_decimal16(((__int128_t{11641532182LL} << 64) | __int128_t{0xb187ffffffffffffULL}), 20),
     {ok_int(1), ovf(), ovf(), ovf(), ok_int(2147483647LL), unhandled(), unhandled(), ok_str("2147483647.99999999999999999999")}},
    {"decimal 2147483648.0",
     enc_decimal8(21474836480LL, 1),
     {ok_int(1), ovf(), ovf(), ovf(), ok_int(2147483648LL), ok_f32(0x4f000000U), ok_f64(0x41e0000000000000ULL), ok_str("2147483648")}},
    {"decimal -2147483648.9999999",
     enc_decimal8(-21474836489999999LL, 7),
     {ok_int(1), ovf(), ovf(), ovf(), ok_int(-2147483648LL), unhandled(), unhandled(), ok_str("-2147483648.9999999")}},
    {"decimal -2147483648.9999999999",
     enc_decimal16(((__int128_t{-2LL} << 64) | __int128_t{0xd5fa0dfdabf41c01ULL}), 10),
     {ok_int(1), ovf(), ovf(), ovf(), ok_int(-2147483648LL), unhandled(), unhandled(), ok_str("-2147483648.9999999999")}},
    {"decimal -2147483649.0",
     enc_decimal8(-21474836490LL, 1),
     {ok_int(1), ovf(), ovf(), ovf(), ok_int(-2147483649LL), ok_f32(0xcf000000U), ok_f64(0xc1e0000000200000ULL), ok_str("-2147483649")}},
    {"decimal 5.99999999999999999999999",
     enc_decimal16(((__int128_t{32526LL} << 64) | __int128_t{0x10af47c1c6ffffffULL}), 23),
     {ok_int(1), ok_int(6LL), ok_int(6LL), ok_int(6LL), ok_int(5LL), unhandled(), unhandled(), ok_str("5.99999999999999999999999")}},
    {"decimal 5.9999999999999999",
     enc_decimal8(59999999999999999LL, 16),
     {ok_int(1), ok_int(6LL), ok_int(6LL), ok_int(6LL), ok_int(5LL), unhandled(), unhandled(), ok_str("5.9999999999999999")}},
    {"decimal 5.999999999999999",
     enc_decimal8(5999999999999999LL, 15),
     {ok_int(1), ok_int(5LL), ok_int(5LL), ok_int(5LL), ok_int(5LL), ok_f32(0x40c00000U), ok_f64(0x4017ffffffffffffULL), ok_str("5.999999999999999")}},
    {"decimal 0.99999999999999999",
     enc_decimal8(99999999999999999LL, 17),
     {ok_int(1), ok_int(1LL), ok_int(1LL), ok_int(1LL), ok_int(0LL), unhandled(), unhandled(), ok_str("0.99999999999999999")}},
    {"decimal -0.99999999999999999",
     enc_decimal8(-99999999999999999LL, 17),
     {ok_int(1), ok_int(-1LL), ok_int(-1LL), ok_int(-1LL), ok_int(0LL), unhandled(), unhandled(), ok_str("-0.99999999999999999")}},
    {"decimal 0.9999999999999999",
     enc_decimal8(9999999999999999LL, 16),
     {ok_int(1), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_int(0LL), unhandled(), unhandled(), ok_str("0.9999999999999999")}},
    {"decimal 9223372036854775807.5",
     enc_decimal16(((__int128_t{4LL} << 64) | __int128_t{0xfffffffffffffffbULL}), 1),
     {ok_int(1), ovf(), ovf(), ovf(), ok_int(9223372036854775807LL), unhandled(), unhandled(), ok_str("9223372036854775807.5")}},
    {"decimal 9223372036854775807.9999",
     enc_decimal16(((__int128_t{4999LL} << 64) | __int128_t{0xffffffffffffffffULL}), 4),
     {ok_int(1), ovf(), ovf(), ovf(), ok_int(9223372036854775807LL), unhandled(), unhandled(), ok_str("9223372036854775807.9999")}},
    {"decimal 9223372036854775808.0",
     enc_decimal16(((__int128_t{5LL} << 64) | __int128_t{0x0ULL}), 1),
     {ok_int(1), ovf(), ovf(), ovf(), ovf(), unhandled(), unhandled(), ok_str("9223372036854775808")}},
    {"decimal -9223372036854775808.9",
     enc_decimal16(((__int128_t{-6LL} << 64) | __int128_t{0xfffffffffffffff7ULL}), 1),
     {ok_int(1), ovf(), ovf(), ovf(), ok_int(std::numeric_limits<int64_t>::min()), unhandled(), unhandled(), ok_str("-9223372036854775808.9")}},
    {"decimal -9223372036854775809.0",
     enc_decimal16(((__int128_t{-6LL} << 64) | __int128_t{0xfffffffffffffff6ULL}), 1),
     {ok_int(1), ovf(), ovf(), ovf(), ovf(), unhandled(), unhandled(), ok_str("-9223372036854775809")}},
    {"decimal 9007199254740993.0",
     enc_decimal8(90071992547409930LL, 1),
     {ok_int(1), ovf(), ovf(), ovf(), ok_int(9007199254740993LL), ok_f32(0x5a000000U), ok_f64(0x4340000000000000ULL), ok_str("9007199254740993")}},
    {"decimal 9007199254740991.5",
     enc_decimal8(90071992547409915LL, 1),
     {ok_int(1), ovf(), ovf(), ovf(), ok_int(9007199254740991LL), unhandled(), unhandled(), ok_str("9007199254740991.5")}},
    {"decimal 4503599627370497.5",
     enc_decimal8(45035996273704975LL, 1),
     {ok_int(1), ovf(), ovf(), ovf(), ok_int(4503599627370497LL), unhandled(), unhandled(), ok_str("4503599627370497.5")}},
    {"decimal 1234567.1234567",
     enc_decimal8(12345671234567LL, 7),
     {ok_int(1), ovf(), ovf(), ok_int(1234567LL), ok_int(1234567LL), ok_f32(0x4996b439U), ok_f64(0x4132d6871f9adbb9ULL), ok_str("1234567.1234567")}},
    {"decimal -1234567.1234567",
     enc_decimal8(-12345671234567LL, 7),
     {ok_int(1), ovf(), ovf(), ok_int(-1234567LL), ok_int(-1234567LL), ok_f32(0xc996b439U), ok_f64(0xc132d6871f9adbb9ULL), ok_str("-1234567.1234567")}},
    {"decimal 123456789.123456789",
     enc_decimal8(123456789123456789LL, 9),
     {ok_int(1), ovf(), ovf(), ok_int(123456789LL), ok_int(123456789LL), unhandled(), unhandled(), ok_str("123456789.123456789")}},
    {"decimal 0.1234567890123456789012",
     enc_decimal16(((__int128_t{66LL} << 64) | __int128_t{0xed123b0bd8203a14ULL}), 22),
     {ok_int(1), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_int(0LL), unhandled(), unhandled(), ok_str("0.1234567890123456789012")}},
    {"decimal 0.12345678901234567890123",
     enc_decimal16(((__int128_t{669LL} << 64) | __int128_t{0x42b64e76714244cbULL}), 23),
     {ok_int(1), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_int(0LL), unhandled(), unhandled(), ok_str("0.12345678901234567890123")}},
    {"decimal 16777217.0",
     enc_decimal4(167772170, 1),
     {ok_int(1), ovf(), ovf(), ok_int(16777217LL), ok_int(16777217LL), ok_f32(0x4b800000U), ok_f64(0x4170000010000000ULL), ok_str("16777217")}},
    {"decimal 16777216.5",
     enc_decimal4(167772165, 1),
     {ok_int(1), ovf(), ovf(), ok_int(16777216LL), ok_int(16777216LL), ok_f32(0x4b800000U), ok_f64(0x4170000008000000ULL), ok_str("16777216.5")}},
    {"decimal 8388609.5",
     enc_decimal4(83886095, 1),
     {ok_int(1), ovf(), ovf(), ok_int(8388609LL), ok_int(8388609LL), ok_f32(0x4b000002U), ok_f64(0x4160000030000000ULL), ok_str("8388609.5")}},
    {"decimal 4194305.25",
     enc_decimal4(419430525, 2),
     {ok_int(1), ovf(), ovf(), ok_int(4194305LL), ok_int(4194305LL), ok_f32(0x4a800002U), ok_f64(0x4150000050000000ULL), ok_str("4194305.25")}},
    {"decimal 0.3333333333",
     enc_decimal8(3333333333LL, 10),
     {ok_int(1), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_f32(0x3eaaaaabU), ok_f64(0x3fd55555554c2bb5ULL), ok_str("0.3333333333")}},
    {"decimal 0.33333333333",
     enc_decimal8(33333333333LL, 11),
     {ok_int(1), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_f32(0x3eaaaaabU), ok_f64(0x3fd5555555546ac5ULL), ok_str("0.33333333333")}},
    {"decimal 1234567890.1",
     enc_decimal8(12345678901LL, 1),
     {ok_int(1), ovf(), ovf(), ok_int(1234567890LL), ok_int(1234567890LL), ok_f32(0x4e932c06U), ok_f64(0x41d26580b4866666ULL), ok_str("1234567890.1")}},
    {"decimal 12345678.1",
     enc_decimal4(123456781, 1),
     {ok_int(1), ovf(), ovf(), ok_int(12345678LL), ok_int(12345678LL), ok_f32(0x4b3c614eU), ok_f64(0x41678c29c3333333ULL), ok_str("12345678.1")}},
    {"decimal 99999999999999999999999999999999999999",
     enc_decimal16(((__int128_t{5421010862427522170LL} << 64) | __int128_t{0x98a223fffffffffULL}), 0),
     {ok_int(1), ovf(), ovf(), ovf(), ovf(), unhandled(), unhandled(), ok_str("99999999999999999999999999999999999999")}},
    {"decimal -99999999999999999999999999999999999999",
     enc_decimal16(((__int128_t{-5421010862427522171LL} << 64) | __int128_t{0xf675ddc000000001ULL}), 0),
     {ok_int(1), ovf(), ovf(), ovf(), ovf(), unhandled(), unhandled(), ok_str("-99999999999999999999999999999999999999")}},
    {"decimal 0.00000000000000000000000000000000000001",
     enc_decimal16(__int128_t{1LL}, 38),
     {ok_int(1), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_int(0LL), unhandled(), unhandled(), ok_str("0.00000000000000000000000000000000000001")}},
    {"decimal -0.00000000000000000000000000000000000001",
     enc_decimal16(__int128_t{-1LL}, 38),
     {ok_int(1), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_int(0LL), unhandled(), unhandled(), ok_str("-0.00000000000000000000000000000000000001")}},
    {"decimal 9.9999999999999999999999999999999999999",
     enc_decimal16(((__int128_t{5421010862427522170LL} << 64) | __int128_t{0x98a223fffffffffULL}), 37),
     {ok_int(1), ok_int(10LL), ok_int(10LL), ok_int(10LL), ok_int(9LL), unhandled(), unhandled(), ok_str("9.9999999999999999999999999999999999999")}},
    {"decimal 0.99999999999999999999999999999999999999",
     enc_decimal16(((__int128_t{5421010862427522170LL} << 64) | __int128_t{0x98a223fffffffffULL}), 38),
     {ok_int(1), ok_int(1LL), ok_int(1LL), ok_int(1LL), ok_int(0LL), unhandled(), unhandled(), ok_str("0.99999999999999999999999999999999999999")}},
    {"decimal 10000000000000000000000000000000000000",
     enc_decimal16(((__int128_t{542101086242752217LL} << 64) | __int128_t{0xf436a000000000ULL}), 0),
     {ok_int(1), ovf(), ovf(), ovf(), ovf(), unhandled(), unhandled(), ok_str("10000000000000000000000000000000000000")}},
    {"decimal 12345678901234567890.123456",
     enc_decimal16(((__int128_t{669260LL} << 64) | __int128_t{0x98227eaa6adcbac0ULL}), 6),
     {ok_int(1), ovf(), ovf(), ovf(), ovf(), unhandled(), unhandled(), ok_str("12345678901234567890.123456")}},
    {"decimal 99999999999999999999.0",
     enc_decimal16(((__int128_t{54LL} << 64) | __int128_t{0x35c9adc5de9ffff6ULL}), 1),
     {ok_int(1), ovf(), ovf(), ovf(), ovf(), unhandled(), unhandled(), ok_str("99999999999999999999")}},
    {"decimal 18446744073709551616.0",
     enc_decimal16(((__int128_t{10LL} << 64) | __int128_t{0x0ULL}), 1),
     {ok_int(1), ovf(), ovf(), ovf(), ovf(), unhandled(), unhandled(), ok_str("18446744073709551616")}},
    {"decimal 0.000000000000000000001",
     enc_decimal16(__int128_t{1LL}, 21),
     {ok_int(1), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_f32(0x1c971da0U), ok_f64(0x3b92e3b40a0e9b4fULL), ok_str("0.000000000000000000001")}},
    {"decimal 1.000000000000000000000000000000000000",
     enc_decimal16(((__int128_t{54210108624275221LL} << 64) | __int128_t{0xb34b9f1000000000ULL}), 36),
     {ok_int(1), ok_int(1LL), ok_int(1LL), ok_int(1LL), ok_int(1LL), ok_f32(0x3f800000U), ok_f64(0x3ff0000000000000ULL), ok_str("1")}},
    {"boolean true",
     enc_bool(true),
     {ok_int(1), ok_int(1LL), ok_int(1LL), ok_int(1LL), ok_int(1LL), ok_f32(0x3f800000U), ok_f64(0x3ff0000000000000ULL), ok_str("true")}},
    {"boolean false",
     enc_bool(false),
     {ok_int(0), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_int(0LL), ok_f32(0x00000000U), ok_f64(0x0000000000000000ULL), ok_str("false")}},

  };
  // clang-format on
  expect_try_cases(cases);
}

TEST_F(SparkTryCastTest, OtherStoredTypesAndMalformedValues)
{
  using pt         = variant_primitive_type;
  auto const vnull = try_cell{static_cast<uint8_t>(op_status::VARIANT_NULL)};
  auto const all   = [](try_cell cell) {
    return std::array<try_cell, 8>{cell, cell, cell, cell, cell, cell, cell, cell};
  };
  auto const but_string = [](try_cell cell, try_cell text) {
    return std::array<try_cell, 8>{cell, cell, cell, cell, cell, cell, cell, std::move(text)};
  };
  std::vector<uint8_t> uuid{make_variant_primitive(pt::UUID)};
  for (int i = 0; i < 16; ++i) {
    uuid.push_back(static_cast<uint8_t>(i * 0x11));
  }
  std::vector<uint8_t> const short_uuid(uuid.begin(), uuid.begin() + 9);
  std::vector<uint8_t> const short_decimal{make_variant_primitive(pt::DECIMAL4), 2, 0x01, 0x02};
  std::vector<uint8_t> const short_long{make_variant_primitive(pt::INT64), 1, 2, 3};
  std::vector<uint8_t> const short_double{make_variant_primitive(pt::FLOAT64), 0, 0};
  auto const nines37 = [] {
    __int128_t v = 0;
    for (int i = 0; i < 38; ++i) {
      v = v * 10 + 9;
    }
    return v;
  }();
  std::vector<try_case> const cases{
    // A UUID becomes its canonical text (java.util.UUID.toString) and nothing else
    {"uuid", uuid, but_string(unhandled(), ok_str("00112233-4455-6677-8899-aabbccddeeff"))},
    // The walk already finds a value longer than its slot malformed
    {"truncated uuid", short_uuid, all(malformed_cell())},
    // Decimals Spark rejects when it reads them (VariantUtil.checkDecimal) and truncated payloads
    {"decimal4 of 10 digits", enc_decimal4(1'000'000'000, 0), all(malformed_cell())},
    {"decimal4 of scale 10", enc_decimal4(1, 10), all(malformed_cell())},
    {"decimal8 of 19 digits", enc_decimal8(-1'000'000'000'000'000'000LL, 0), all(malformed_cell())},
    {"decimal8 of scale 19", enc_decimal8(1, 19), all(malformed_cell())},
    {"decimal16 of 39 digits", enc_decimal16(nines37 + 1, 0), all(malformed_cell())},
    {"decimal16 of scale 39", enc_decimal16(1, 39), all(malformed_cell())},
    {"truncated decimal", short_decimal, all(malformed_cell())},
    {"truncated long", short_long, all(malformed_cell())},
    {"truncated double", short_double, all(malformed_cell())},
    // Decimals at the edge of their width's digits are read
    {"decimal4 of 9 digits",
     enc_decimal4(-999'999'999, 9),
     {ok_int(1),
      ok_int(-0),
      ok_int(0),
      ok_int(0),
      ok_int(0),
      ok_f32(0xbf800000U),
      ok_f64(std::bit_cast<uint64_t>(-0.999999999)),
      ok_str("-0.999999999")}},
    {"decimal16 of 38 digits, scale 38",
     enc_decimal16(-nines37, 38),
     {ok_int(1),
      ok_int(-1),
      ok_int(-1),
      ok_int(-1),
      ok_int(0),
      unhandled(),
      unhandled(),
      ok_str("-0.99999999999999999999999999999999999999")}},
    {"decimal -0.00",
     enc_decimal4(0, 2),
     {ok_int(0), ok_int(0), ok_int(0), ok_int(0), ok_int(0), ok_f32(0), ok_f64(0), ok_str("0")}},
    {"decimal 1.0E+2 as 100 of scale 0",
     enc_decimal16(100, 0),
     {ok_int(1),
      ok_int(100),
      ok_int(100),
      ok_int(100),
      ok_int(100),
      ok_f32(0x42c80000U),
      ok_f64(std::bit_cast<uint64_t>(100.0)),
      ok_str("100")}},
    // Types that are not converted natively
    {"date", enc_fixed(pt::DATE, 19000, 4), all(unhandled())},
    {"timestamp", enc_fixed(pt::TIMESTAMP_MICROS, 1, 8), all(unhandled())},
    {"timestamp_ntz", enc_fixed(pt::TIMESTAMP_NTZ_MICROS, 1, 8), all(unhandled())},
    {"binary", enc_binary(3), all(unhandled())},
    {"time", enc_fixed(pt::TIME_NTZ_MICROS, 1, 8), all(unhandled())},
    {"object", enc_object({{5, enc_int8(1)}}), all(unhandled())},
    {"array", enc_array({enc_int8(1)}), all(unhandled())},
    {"short string", enc_short_string("12"), but_string(unhandled(), ok_str("12"))},
    {"long string", enc_long_string("true"), but_string(unhandled(), ok_str("true"))},
    {"unknown type id", enc_primitive(25), all(malformed_cell())},
    {"variant null", enc_null(), all(vnull)},
  };
  expect_try_cases(cases);
}

namespace {

// Host reference of Spark's TRY cast (VariantGet.cast, then Cast(..., EvalMode.TRY)), written
// apart from the device code: a decimal is converted to DOUBLE and FLOAT from its text with
// strtod and strtof (correctly rounded by glibc), and to INT, SMALLINT and TINYINT through that
// DOUBLE, as Decimal.roundToInt does. The native range of decimal to DOUBLE and FLOAT is
// checked separately.

std::string u128_digits(unsigned __int128 v)
{
  std::string out;
  do {
    out.insert(out.begin(), static_cast<char>('0' + static_cast<int>(v % 10)));
    v /= 10;
  } while (v != 0);
  return out;
}

unsigned __int128 u128_magnitude(__int128_t v)
{
  return v < 0 ? -static_cast<unsigned __int128>(v) : static_cast<unsigned __int128>(v);
}

// `unscaled * 10^-scale` in plain notation, every digit kept
std::string decimal_plain_text(__int128_t unscaled, int scale)
{
  auto digits = u128_digits(u128_magnitude(unscaled));
  if (static_cast<int>(digits.size()) <= scale) {
    digits.insert(0, static_cast<std::size_t>(scale + 1) - digits.size(), '0');
  }
  if (scale > 0) { digits.insert(digits.size() - static_cast<std::size_t>(scale), 1, '.'); }
  return (unscaled < 0 ? "-" : "") + digits;
}

// Spark's string of a VARIANT decimal: the plain text with its trailing fractional zeros dropped
std::string spark_decimal_text(__int128_t unscaled, int scale)
{
  auto text = decimal_plain_text(unscaled, scale);
  if (text.find('.') != std::string::npos) {
    while (text.back() == '0') {
      text.pop_back();
    }
    if (text.back() == '.') { text.pop_back(); }
  }
  return text == "-0" ? "0" : text;
}

struct ref_source {
  enum class kind { OTHER, MALFORMED, BOOLEAN, LONG, DOUBLE, FLOAT, DECIMAL, UUID } type;
  bool boolean{false};
  int64_t long_value{0};
  double double_value{0};
  float float_value{0};
  __int128_t unscaled{0};
  int scale{0};
  std::vector<uint8_t> uuid{};
};

int64_t read_signed_le(std::vector<uint8_t> const& v, std::size_t pos, int width)
{
  uint64_t bits = 0;
  for (int i = 0; i < width; ++i) {
    bits |= uint64_t{v[pos + i]} << (8 * i);
  }
  int const shift = 64 - 8 * width;
  return static_cast<int64_t>(bits << shift) >> shift;
}

ref_source parse_ref_source(std::vector<uint8_t> const& v)
{
  using kind = ref_source::kind;
  ref_source src{kind::OTHER};
  if (v.empty() || (v[0] & 3) != 0) { return src; }
  auto const fits = [&](std::size_t payload) { return v.size() >= 1 + payload; };
  switch (v[0] >> 2) {
    case 1:
    case 2:
      src.type    = kind::BOOLEAN;
      src.boolean = (v[0] >> 2) == 1;
      break;
    case 3:
    case 4:
    case 5:
    case 6: {
      int const width = 1 << ((v[0] >> 2) - 3);
      if (!fits(width)) { return {kind::MALFORMED}; }
      src.type       = kind::LONG;
      src.long_value = read_signed_le(v, 1, width);
      break;
    }
    case 7:
      if (!fits(8)) { return {kind::MALFORMED}; }
      src.type         = kind::DOUBLE;
      src.double_value = std::bit_cast<double>(static_cast<uint64_t>(read_signed_le(v, 1, 8)));
      break;
    case 14:
      if (!fits(4)) { return {kind::MALFORMED}; }
      src.type        = kind::FLOAT;
      src.float_value = std::bit_cast<float>(static_cast<uint32_t>(read_signed_le(v, 1, 4)));
      break;
    case 8:
    case 9:
    case 10: {
      int const width = 4 << ((v[0] >> 2) - 8);
      if (!fits(1 + width)) { return {kind::MALFORMED}; }
      int const max_precision = width == 4 ? 9 : (width == 8 ? 18 : 38);
      __int128_t u            = 0;
      if (width == 16) {
        u = static_cast<__int128_t>(
          (static_cast<unsigned __int128>(static_cast<uint64_t>(read_signed_le(v, 10, 8))) << 64) |
          static_cast<uint64_t>(read_signed_le(v, 2, 8)));
      } else {
        u = read_signed_le(v, 2, width);
      }
      int const scale = v[1];
      if (scale > max_precision ||
          static_cast<int>(u128_digits(u128_magnitude(u)).size()) > max_precision) {
        return {kind::MALFORMED};
      }
      src.type     = kind::DECIMAL;
      src.unscaled = u;
      src.scale    = scale;
      break;
    }
    case 20:
      src.type = kind::UUID;
      src.uuid = v;
      break;
    default: break;
  }
  return src;
}

// The result for one row and target: a status, and when SUCCESS the value
struct ref_result {
  uint8_t status;
  int64_t integer{0};
  double f64{0};
  float f32{0};
  std::string text{};
};

constexpr auto REF_OK        = static_cast<uint8_t>(op_status::SUCCESS);
constexpr auto REF_OVERFLOW  = static_cast<uint8_t>(op_status::OVERFLOW);
constexpr auto REF_MISMATCH  = static_cast<uint8_t>(op_status::TYPE_MISMATCH);
constexpr auto REF_MALFORMED = static_cast<uint8_t>(op_status::MALFORMED_VARIANT);

std::optional<int64_t> ref_double_to_integral(double d, cudf::type_id target)
{
  if (target == cudf::type_id::INT64) {
    double const two_63 = 9223372036854775808.0;
    if (!(std::floor(d) <= two_63 && std::ceil(d) >= -two_63)) { return std::nullopt; }
    return d >= two_63 ? std::numeric_limits<int64_t>::max() : static_cast<int64_t>(d);
  }
  if (!(std::floor(d) <= 2147483647.0 && std::ceil(d) >= -2147483648.0)) { return std::nullopt; }
  auto const i = static_cast<int64_t>(static_cast<int32_t>(d));
  if (target == cudf::type_id::INT16 && (i < -32768 || i > 32767)) { return std::nullopt; }
  if (target == cudf::type_id::INT8 && (i < -128 || i > 127)) { return std::nullopt; }
  return i;
}

std::optional<int64_t> ref_long_to_integral(int64_t v, cudf::type_id target)
{
  int64_t lo = std::numeric_limits<int64_t>::min(), hi = std::numeric_limits<int64_t>::max();
  if (target == cudf::type_id::INT32) {
    lo = std::numeric_limits<int32_t>::min(), hi = std::numeric_limits<int32_t>::max();
  }
  if (target == cudf::type_id::INT16) { lo = -32768, hi = 32767; }
  if (target == cudf::type_id::INT8) { lo = -128, hi = 127; }
  if (v < lo || v > hi) { return std::nullopt; }
  return v;
}

// Whether the native code converts this decimal to DOUBLE and FLOAT: after its trailing zeros are
// dropped, an integer in the int64 range, or below 2^53 with a scale of at most 22
bool native_decimal_range(__int128_t unscaled, int scale)
{
  while (scale > 0 && unscaled % 10 == 0) {
    unscaled /= 10;
    --scale;
  }
  if (unscaled == 0 || scale == 0) {
    return unscaled >= std::numeric_limits<int64_t>::min() &&
           unscaled <= std::numeric_limits<int64_t>::max();
  }
  auto const limit = __int128_t{1} << 53;
  return scale <= 22 && unscaled < limit && unscaled > -limit;
}

bool is_int64_integer(__int128_t unscaled, int scale)
{
  while (scale > 0 && unscaled % 10 == 0) {
    unscaled /= 10;
    --scale;
  }
  return (unscaled == 0 || scale == 0) && unscaled >= std::numeric_limits<int64_t>::min() &&
         unscaled <= std::numeric_limits<int64_t>::max();
}

ref_result with_integer(std::optional<int64_t> v)
{
  return v.has_value() ? ref_result{REF_OK, *v} : ref_result{REF_OVERFLOW};
}

ref_result reference_try_cast(std::vector<uint8_t> const& val, cudf::type_id target)
{
  using kind     = ref_source::kind;
  auto const src = parse_ref_source(val);
  if (src.type == kind::MALFORMED) { return {REF_MALFORMED}; }
  if (src.type == kind::OTHER) { return {REF_MISMATCH}; }
  if (src.type == kind::UUID && target != cudf::type_id::STRING) { return {REF_MISMATCH}; }
  auto const decimal_text = [&] { return decimal_plain_text(src.unscaled, src.scale); };
  switch (target) {
    case cudf::type_id::BOOL8:
      switch (src.type) {
        case kind::LONG: return {REF_OK, src.long_value != 0};
        case kind::DOUBLE: return {REF_OK, src.double_value != 0};
        case kind::FLOAT: return {REF_OK, src.float_value != 0};
        case kind::DECIMAL: return {REF_OK, src.unscaled != 0};
        default: return {REF_MISMATCH};
      }
    case cudf::type_id::INT8:
    case cudf::type_id::INT16:
    case cudf::type_id::INT32:
    case cudf::type_id::INT64:
      switch (src.type) {
        case kind::BOOLEAN: return {REF_OK, src.boolean ? 1 : 0};
        case kind::LONG: return with_integer(ref_long_to_integral(src.long_value, target));
        case kind::DOUBLE: return with_integer(ref_double_to_integral(src.double_value, target));
        case kind::FLOAT:
          return with_integer(ref_double_to_integral(static_cast<double>(src.float_value), target));
        case kind::DECIMAL: {
          if (target == cudf::type_id::INT64) {
            __int128_t pow10 = 1;
            for (int i = 0; i < src.scale; ++i) {
              pow10 *= 10;
            }
            auto const truncated = src.unscaled / pow10;
            if (truncated < std::numeric_limits<int64_t>::min() ||
                truncated > std::numeric_limits<int64_t>::max()) {
              return {REF_OVERFLOW};
            }
            return {REF_OK, static_cast<int64_t>(truncated)};
          }
          return with_integer(
            ref_double_to_integral(std::strtod(decimal_text().c_str(), nullptr), target));
        }
        default: return {REF_MISMATCH};
      }
    case cudf::type_id::FLOAT64:
      switch (src.type) {
        case kind::BOOLEAN: return {REF_OK, 0, src.boolean ? 1.0 : 0.0};
        case kind::LONG: return {REF_OK, 0, static_cast<double>(src.long_value)};
        case kind::FLOAT: return {REF_OK, 0, static_cast<double>(src.float_value)};
        case kind::DECIMAL:
          if (!native_decimal_range(src.unscaled, src.scale)) { return {REF_MISMATCH}; }
          return {REF_OK, 0, std::strtod(decimal_text().c_str(), nullptr)};
        default: return {REF_MISMATCH};
      }
    case cudf::type_id::FLOAT32:
      switch (src.type) {
        case kind::BOOLEAN: return {REF_OK, 0, 0, src.boolean ? 1.0f : 0.0f};
        case kind::LONG: return {REF_OK, 0, 0, static_cast<float>(src.long_value)};
        case kind::DOUBLE: return {REF_OK, 0, 0, static_cast<float>(src.double_value)};
        case kind::DECIMAL: {
          if (!native_decimal_range(src.unscaled, src.scale)) { return {REF_MISMATCH}; }
          auto const text = decimal_text();
          auto const f    = std::strtof(text.c_str(), nullptr);
          if (!is_int64_integer(src.unscaled, src.scale)) {
            // The native code gives up where its DOUBLE is exactly halfway between two FLOATs and
            // is not the decimal itself
            auto const d = std::strtod(text.c_str(), nullptr);
            auto const g = static_cast<float>(d);
            if (static_cast<double>(g) != d) {
              auto const other = std::nextafter(g, d > g ? INFINITY : -INFINITY);
              if ((static_cast<double>(g) + static_cast<double>(other)) / 2 == d) {
                // Exact when d * 10^scale is the unscaled value (both exact doubles once the
                // trailing zeros are dropped)
                auto u = src.unscaled;
                int sc = src.scale;
                while (sc > 0 && u % 10 == 0) {
                  u /= 10;
                  --sc;
                }
                if (std::fma(d, std::pow(10.0, sc), -static_cast<double>(u)) != 0) {
                  return {REF_MISMATCH};
                }
              }
            }
          }
          return {REF_OK, 0, 0, f};
        }
        default: return {REF_MISMATCH};
      }
    default:  // STRING
      switch (src.type) {
        case kind::BOOLEAN: return {REF_OK, 0, 0, 0, src.boolean ? "true" : "false"};
        case kind::LONG: return {REF_OK, 0, 0, 0, std::to_string(src.long_value)};
        case kind::DECIMAL: return {REF_OK, 0, 0, 0, spark_decimal_text(src.unscaled, src.scale)};
        case kind::UUID: {
          if (src.uuid.size() < 17) { return {REF_MALFORMED}; }
          std::string text;
          for (int i = 0; i < 16; ++i) {
            if (i == 4 || i == 6 || i == 8 || i == 10) { text += '-'; }
            text += std::format("{:02x}", src.uuid[1 + i]);
          }
          return {REF_OK, 0, 0, 0, text};
        }
        default: return {REF_MISMATCH};
      }
  }
}

/**
 * @brief Checks every path flagged for the TRY cast against the same call without the flags and
 * the host reference: a row that the plain decode does not find to be of another type is
 * unchanged, and every other row is what `reference_try_cast` gives for its raw value; with source
 * types, the rows still TYPE_MISMATCH carry their stored type.
 */
void expect_try_cast_matches_reference(cudf::column_view const& variant,
                                       std::vector<std::string> const& paths,
                                       std::vector<cudf::data_type> const& types,
                                       std::vector<bool> const& any_width,
                                       std::vector<bool> const& try_cast)
{
  auto const stream = cudf::test::get_default_stream();
  std::vector<std::string_view> const path_views(paths.begin(), paths.end());
  auto const raw = expns::get_variant_fields(variant, path_views, {}, stream);

  expns::extract_variant_fields_options options;
  options.any_width_integer = any_width;
  options.return_statuses   = true;
  auto const plain =
    expns::extract_typed_variant_fields(variant, path_views, types, options, stream);
  options.spark_try_cast      = try_cast;
  options.return_source_types = true;
  auto const got = expns::extract_typed_variant_fields(variant, path_views, types, options, stream);
  options.return_statuses     = false;
  options.return_source_types = false;
  auto const bare =
    expns::extract_typed_variant_fields(variant, path_views, types, options, stream);

  for (std::size_t i = 0; i < paths.size(); ++i) {
    auto const target = types[i].id();
    SCOPED_TRACE("path " + std::to_string(i) + ": " + paths[i] + " as " +
                 cudf::type_to_name(types[i]) + (try_cast[i] ? " (try)" : ""));
    auto const index  = static_cast<cudf::size_type>(i);
    auto const column = got.columns->get_column(index).view();
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(bare.columns->get_column(index), column);
    EXPECT_EQ(bare.status_counts[i], got.status_counts[i]);
    if (!try_cast[i]) {
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(plain.columns->get_column(index), column);
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(*plain.statuses[i], *got.statuses[i]);
      continue;
    }
    auto const raw_list    = cudf::lists_column_view{raw->get_column(index).view()};
    auto const raw_offsets = cudf::test::to_host<cudf::size_type>(raw_list.offsets()).first;
    auto const raw_bytes   = cudf::test::to_host<uint8_t>(raw_list.child()).first;
    auto const statuses    = cudf::test::to_host<uint8_t>(*got.statuses[i]).first;
    auto const plain_st    = cudf::test::to_host<uint8_t>(*plain.statuses[i]).first;
    auto const sources     = cudf::test::to_host<uint8_t>(*got.source_types[i]).first;
    auto const logical     = cudf::test::to_host<uint8_t>(
                           *expns::get_variant_type_id(raw->get_column(index).view(), stream))
                           .first;
    auto const mask =
      column.nullable() ? cudf::test::bitmask_to_host(column) : std::vector<cudf::bitmask_type>{};

    // The plain column, with the converted rows' values in place
    std::vector<int64_t> integers;
    std::vector<double> f64;
    std::vector<float> f32;
    std::vector<std::string> texts;
    auto const plain_column  = plain.columns->get_column(index).view();
    auto const load_integers = [&](auto tag) {
      using T      = decltype(tag);
      auto const h = cudf::test::to_host<T>(column).first;
      integers.assign(h.begin(), h.end());
    };
    switch (target) {
      case cudf::type_id::BOOL8: load_integers(bool{}); break;
      case cudf::type_id::INT8: load_integers(int8_t{}); break;
      case cudf::type_id::INT16: load_integers(int16_t{}); break;
      case cudf::type_id::INT32: load_integers(int32_t{}); break;
      case cudf::type_id::INT64: load_integers(int64_t{}); break;
      case cudf::type_id::FLOAT32: {
        auto const h = cudf::test::to_host<float>(column).first;
        f32.assign(h.begin(), h.end());
        break;
      }
      case cudf::type_id::FLOAT64: {
        auto const h = cudf::test::to_host<double>(column).first;
        f64.assign(h.begin(), h.end());
        break;
      }
      default: {
        auto const h = cudf::test::to_host<std::string>(column).first;
        texts.assign(h.begin(), h.end());
        auto const p  = cudf::test::to_host<std::string>(plain_column).first;
        auto const pm = plain_column.nullable() ? cudf::test::bitmask_to_host(plain_column)
                                                : std::vector<cudf::bitmask_type>{};
        // Rows the plain decode gave keep their strings
        for (std::size_t row = 0; row < p.size(); ++row) {
          if (pm.empty() || cudf::bit_is_set(pm.data(), row)) { EXPECT_EQ(texts[row], p[row]); }
        }
      }
    }
    std::vector<cudf::size_type> mismatch_counts(expns::num_variant_logical_types, 0);
    for (std::size_t row = 0; row < statuses.size(); ++row) {
      bool const is_valid = mask.empty() || cudf::bit_is_set(mask.data(), row);
      EXPECT_EQ(is_valid, statuses[row] == REF_OK) << "row " << row;
      if (plain_st[row] != REF_MISMATCH) {
        EXPECT_EQ(int{statuses[row]}, int{plain_st[row]}) << "row " << row;
      } else {
        std::vector<uint8_t> const val(raw_bytes.begin() + raw_offsets[row],
                                       raw_bytes.begin() + raw_offsets[row + 1]);
        auto const expected = reference_try_cast(val, target);
        EXPECT_EQ(int{statuses[row]}, int{expected.status}) << "row " << row;
        if (statuses[row] == REF_OK && expected.status == REF_OK) {
          switch (target) {
            case cudf::type_id::FLOAT32:
              if (std::isnan(expected.f32)) {
                EXPECT_TRUE(std::isnan(f32[row])) << "row " << row;
              } else {
                EXPECT_EQ(std::bit_cast<uint32_t>(f32[row]), std::bit_cast<uint32_t>(expected.f32))
                  << "row " << row << ": " << f32[row] << " vs " << expected.f32;
              }
              break;
            case cudf::type_id::FLOAT64:
              EXPECT_EQ(std::bit_cast<uint64_t>(f64[row]), std::bit_cast<uint64_t>(expected.f64))
                << "row " << row << ": " << f64[row] << " vs " << expected.f64;
              break;
            case cudf::type_id::STRING:
              EXPECT_EQ(texts[row], expected.text) << "row " << row;
              break;
            default: EXPECT_EQ(integers[row], expected.integer) << "row " << row;
          }
        }
      }
      if (statuses[row] == REF_MISMATCH) {
        EXPECT_EQ(int{sources[row]}, int{logical[row]}) << "row " << row;
        ++mismatch_counts[logical[row]];
      } else {
        EXPECT_EQ(int{sources[row]}, int{expns::variant_no_source_type}) << "row " << row;
      }
    }
    EXPECT_EQ(std::vector<cudf::size_type>(got.source_type_counts[i].begin(),
                                           got.source_type_counts[i].end()),
              mismatch_counts);
  }
}

// Random scalars of every type the TRY cast converts, weighted to the edges: integers near each
// width's range, doubles and floats near the integer ranges and halfway points plus random bits,
// decimals of every width, precision and scale (some past what their width allows), with values
// just below an integer, and strings, UUIDs and other types mixed in
std::vector<std::vector<uint8_t>> random_try_cast_values(std::size_t count, uint64_t seed)
{
  std::mt19937_64 gen{seed};
  auto const pick = [&](auto const& list) { return list[gen() % list.size()]; };
  std::vector<int64_t> const edges{0,
                                   1,
                                   -1,
                                   127,
                                   128,
                                   -128,
                                   -129,
                                   32767,
                                   32768,
                                   -32768,
                                   -32769,
                                   std::numeric_limits<int32_t>::max(),
                                   int64_t{std::numeric_limits<int32_t>::max()} + 1,
                                   std::numeric_limits<int32_t>::min(),
                                   int64_t{std::numeric_limits<int32_t>::min()} - 1,
                                   (int64_t{1} << 53) + 1,
                                   (int64_t{1} << 24) + 1,
                                   std::numeric_limits<int64_t>::max(),
                                   std::numeric_limits<int64_t>::min()};
  auto const pow10 = [](int e) {
    __int128_t v = 1;
    for (int i = 0; i < e; ++i) {
      v *= 10;
    }
    return v;
  };
  std::vector<std::vector<uint8_t>> out;
  for (std::size_t i = 0; i < count; ++i) {
    switch (gen() % 12) {
      case 0: {
        auto const v = pick(edges) + static_cast<int64_t>(gen() % 5) - 2;
        if (v >= -128 && v <= 127) {
          out.push_back(enc_int8(static_cast<int8_t>(v)));
        } else if (v >= -32768 && v <= 32767) {
          out.push_back(enc_int16(static_cast<int16_t>(v)));
        } else if (v >= std::numeric_limits<int32_t>::min() &&
                   v <= std::numeric_limits<int32_t>::max()) {
          out.push_back(enc_int32(static_cast<int32_t>(v)));
        } else {
          out.push_back(enc_int64(v));
        }
        break;
      }
      case 1: out.push_back(enc_int64(static_cast<int64_t>(gen()) >> (gen() % 64))); break;
      case 2: {
        // Near an integer edge, or a halfway point
        double const base = static_cast<double>(pick(edges));
        double const off  = (static_cast<double>(gen() % 2001) - 1000.0) / 400.0;
        out.push_back(enc_float64(base + off));
        break;
      }
      case 3: {
        auto bits = gen();
        if (gen() % 4 == 0) { bits = 0x7ff0000000000000ULL | (gen() % 3 == 0 ? (gen() >> 12) : 0); }
        out.push_back(enc_float64(std::bit_cast<double>(bits)));
        break;
      }
      case 4: {
        auto const f = gen() % 2 == 0 ? std::bit_cast<float>(static_cast<uint32_t>(gen()))
                                      : static_cast<float>(pick(edges)) *
                                          (1.0f + (static_cast<float>(gen() % 9) - 4.0f) / 8.0f);
        out.push_back(enc_float32(f));
        break;
      }
      case 5:
      case 6:
      case 7: {
        // A decimal of random width, digit count and scale
        // A 4 or 8 byte decimal may have one digit too many, which Spark rejects
        int const width_pick = static_cast<int>(gen() % 3);
        int const max_p      = width_pick == 0 ? 9 : (width_pick == 1 ? 18 : 38);
        int const extra      = width_pick < 2 && gen() % 16 == 0 ? 1 : 0;
        int const digits     = 1 + static_cast<int>(gen() % static_cast<uint64_t>(max_p + extra));
        int const scale =
          static_cast<int>(gen() % static_cast<uint64_t>(max_p + 1 + (gen() % 32 == 0 ? 1 : 0)));
        __int128_t u = 0;
        for (int d = 0; d < digits; ++d) {
          u = u * 10 + static_cast<int>(gen() % 10);
        }
        if (gen() % 2 == 0) { u = -u; }
        if (width_pick == 0) {
          out.push_back(enc_decimal4(static_cast<int32_t>(u), static_cast<uint8_t>(scale)));
        } else if (width_pick == 1) {
          out.push_back(enc_decimal8(static_cast<int64_t>(u), static_cast<uint8_t>(scale)));
        } else {
          out.push_back(enc_decimal16(u, static_cast<uint8_t>(scale)));
        }
        break;
      }
      case 8: {
        // Just below or above an integer by a few units of the last digit: n.999..9k, n.00..0k
        auto const whole   = static_cast<__int128_t>(pick(edges) % (int64_t{1} << 40));
        auto const digits  = static_cast<int>(u128_digits(u128_magnitude(whole)).size());
        int const scale    = 1 + static_cast<int>(gen() % static_cast<uint64_t>(38 - digits));
        auto const delta   = static_cast<__int128_t>(gen() % 5);
        auto const fracts  = gen() % 2 == 0 ? pow10(scale) - 1 - delta : delta + 1;
        __int128_t const u = whole * pow10(scale) + (whole < 0 ? -fracts : fracts);
        out.push_back(enc_decimal16(u, static_cast<uint8_t>(scale)));
        break;
      }
      case 9: out.push_back(enc_bool(gen() % 2 == 0)); break;
      case 10: {
        std::vector<uint8_t> uuid{make_variant_primitive(variant_primitive_type::UUID)};
        for (int b = 0; b < 16; ++b) {
          uuid.push_back(static_cast<uint8_t>(gen()));
        }
        if (gen() % 8 == 0) { uuid.resize(1 + gen() % 16); }
        out.push_back(uuid);
        break;
      }
      default: {
        auto const leaves = fused_leaf_values();
        out.push_back(leaves[gen() % leaves.size()]);
      }
    }
  }
  return out;
}

}  // namespace

TEST_F(SparkTryCastTest, RandomValuesMatchReference)
{
  auto const values = random_try_cast_values(20'000, 20261128);
  auto const meta   = build_metadata(fused_keys, /*sorted=*/true);
  std::vector<std::vector<uint8_t>> val_rows;
  std::vector<bool> valid;
  for (std::size_t i = 0; i < values.size(); ++i) {
    // a: the value; o: {x: the value}; s: a string, so that a string path mixes copied and
    // formatted strings
    val_rows.push_back(enc_object({{0, values[i]},
                                   {3, enc_object({{5, values[i]}})},
                                   {4,
                                    i % 3 == 0 ? enc_short_string("s" + std::to_string(i))
                                               : values[(i * 7) % values.size()]}}));
    valid.push_back(i % 97 != 0);
  }
  auto const col = wrap_multi_row_variant(
    std::vector<std::vector<uint8_t>>(val_rows.size(), meta), val_rows, valid);

  std::vector<std::string> paths;
  std::vector<cudf::data_type> types;
  std::vector<bool> any_width;
  std::vector<bool> try_cast;
  for (auto const id : try_cast_targets) {
    for (auto const& path : {"a", "$.o.x", "s"}) {
      paths.push_back(path);
      types.emplace_back(id);
      any_width.push_back(false);
      try_cast.push_back(true);
    }
  }
  // The same paths without the flag, and integer paths that also decode every width
  for (auto const id : try_cast_targets) {
    paths.push_back("s");
    types.emplace_back(id);
    any_width.push_back(false);
    try_cast.push_back(false);
  }
  for (auto const id : {cudf::type_id::INT8, cudf::type_id::INT32, cudf::type_id::INT64}) {
    paths.push_back("a");
    types.emplace_back(id);
    any_width.push_back(true);
    try_cast.push_back(true);
  }
  expect_try_cast_matches_reference(col, paths, types, any_width, try_cast);
  auto const sliced = cudf::slice(col, {1'111, 17'777}).front();
  expect_try_cast_matches_reference(sliced, paths, types, any_width, try_cast);
}

TEST_F(SparkTryCastTest, MixedPathsMatchReference)
{
  // The fused tests' input, every path as every TRY cast target, flagged or not
  auto const col = make_fused_input(4'001);
  std::vector<std::string> paths;
  std::vector<cudf::data_type> types;
  std::vector<bool> try_cast;
  for (auto const id : try_cast_targets) {
    for (auto const& path : fused_paths) {
      for (bool const flag : {true, false}) {
        paths.push_back(path);
        types.emplace_back(id);
        try_cast.push_back(flag);
      }
    }
  }
  expect_try_cast_matches_reference(col, paths, types, {}, try_cast);
  // Without any string path, and with only formatted strings
  expect_try_cast_matches_reference(
    col,
    {"a", "b"},
    {cudf::data_type{cudf::type_id::FLOAT64}, cudf::data_type{cudf::type_id::INT16}},
    {},
    {true, true});
}

TEST_F(SparkTryCastTest, OnlyFormattedStrings)
{
  auto const meta = build_metadata(fused_keys, /*sorted=*/true);
  std::vector<std::vector<uint8_t>> val_rows;
  for (int i = 0; i < 5'000; ++i) {
    val_rows.push_back(enc_object({{0, enc_int64(int64_t{i} * 1'000'003 - 2'500'000'000LL)},
                                   {2, enc_decimal8(int64_t{i} * 7 - 100, i % 19)}}));
  }
  auto const col =
    wrap_multi_row_variant(std::vector<std::vector<uint8_t>>(val_rows.size(), meta), val_rows);
  expect_try_cast_matches_reference(
    col,
    {"a", "b"},
    std::vector<cudf::data_type>(2, cudf::data_type{cudf::type_id::STRING}),
    {},
    {true, true});
}

TEST_F(SparkTryCastTest, RejectsInvalidFlags)
{
  auto const stream = cudf::test::get_default_stream();
  auto const col    = make_xyz_three_row_variant();
  std::vector<std::string_view> const paths{"x", "y"};
  auto const extract = [&](std::vector<cudf::data_type> const& types, std::vector<bool> flags) {
    expns::extract_variant_fields_options options;
    options.spark_try_cast = std::move(flags);
    return expns::extract_typed_variant_fields(col, paths, types, options, stream);
  };
  auto const int64  = cudf::data_type{cudf::type_id::INT64};
  auto const string = cudf::data_type{cudf::type_id::STRING};
  EXPECT_THROW(static_cast<void>(extract({int64, string}, {true})), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(
                 extract({int64, cudf::data_type{cudf::type_id::DECIMAL64, -2}}, {false, true})),
               std::invalid_argument);
  EXPECT_THROW(static_cast<void>(extract(
                 {cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS}, string}, {true, false})),
               std::invalid_argument);
  EXPECT_NO_THROW(static_cast<void>(
    extract({int64, cudf::data_type{cudf::type_id::DECIMAL64, -2}}, {true, false})));
  EXPECT_NO_THROW(static_cast<void>(extract({int64, string}, {true, true})));
}

namespace {

// A row's expected result for a Spark decimal target: its status, and when it is SUCCESS the
// unscaled value at the target's scale
struct decimal_cell {
  uint8_t status;
  __int128_t value{0};
};

decimal_cell dec_ok(__int128_t v) { return {static_cast<uint8_t>(op_status::SUCCESS), v}; }
// Spark's TRY cast gives null: the value needs more digits than the target's precision
decimal_cell dec_ovf() { return {static_cast<uint8_t>(op_status::OVERFLOW)}; }
decimal_cell dec_status(op_status status) { return {static_cast<uint8_t>(status)}; }

constexpr auto src_long    = static_cast<uint8_t>(expns::variant_logical_type::LONG_VALUE);
constexpr auto src_boolean = static_cast<uint8_t>(expns::variant_logical_type::BOOLEAN);

struct decimal_case {
  std::string label;
  // Encodings of the same value, each its own row
  std::vector<std::vector<uint8_t>> encodings;
  // An integer or a boolean (or a value of that type that is malformed), which is converted only
  // with the TRY cast flag and is TYPE_MISMATCH without it
  bool needs_flag;
  // One cell per target, or a single cell for every target
  std::vector<decimal_cell> expected;
  // The stored type a TYPE_MISMATCH row reports
  uint8_t source{expns::variant_no_source_type};
};

// The cuDF type of Spark's decimal(precision, scale) (`DecimalUtil.createCudfDecimal`), or
// DECIMAL128 when `wide`
cudf::data_type spark_decimal_type(int precision, int scale, bool wide = false)
{
  auto const id = wide || precision > 18 ? cudf::type_id::DECIMAL128
                  : precision > 9        ? cudf::type_id::DECIMAL64
                                         : cudf::type_id::DECIMAL32;
  return cudf::data_type{id, -scale};
}

// The unscaled values of a decimal column
std::vector<__int128_t> decimal_unscaled(cudf::column_view const& c)
{
  std::vector<__int128_t> out;
  auto const load = [&](auto tag) {
    using T      = decltype(tag);
    auto const h = cudf::test::to_host<T>(c).first;
    out.assign(h.begin(), h.end());
  };
  switch (c.type().id()) {
    case cudf::type_id::DECIMAL32: load(int32_t{}); break;
    case cudf::type_id::DECIMAL64: load(int64_t{}); break;
    default: load(__int128_t{});
  }
  return out;
}

std::string i128_text(__int128_t v) { return (v < 0 ? "-" : "") + u128_digits(u128_magnitude(v)); }

/**
 * @brief Extracts field "a" of rows `{a: value}`, one row per encoding of each case, plus a row
 * where "a" is missing and a null row, as every target: flagged for the TRY cast, not flagged, and
 * flagged with a DECIMAL128 output. Checks every row's status, validity, value and source type
 * against the cases, the status counts, and that the call without statuses gives the same columns.
 */
void expect_spark_decimal_cases(std::vector<decimal_case> const& cases,
                                std::vector<std::pair<int, int>> const& targets)
{
  auto const meta = build_metadata(fused_keys, /*sorted=*/true);
  std::vector<std::vector<uint8_t>> val_rows;
  std::vector<bool> valid;
  std::vector<std::size_t> row_case;
  for (std::size_t c = 0; c < cases.size(); ++c) {
    for (auto const& e : cases[c].encodings) {
      val_rows.push_back(enc_object({{0, e}}));
      valid.push_back(true);
      row_case.push_back(c);
    }
  }
  auto const missing_row = val_rows.size();
  val_rows.push_back(enc_object({{2, enc_int8(1)}}));
  valid.push_back(true);
  auto const null_row = val_rows.size();
  val_rows.push_back(enc_object({{0, enc_int8(1)}}));
  valid.push_back(false);
  auto const num_rows = static_cast<cudf::size_type>(val_rows.size());
  auto const col      = wrap_multi_row_variant(
    std::vector<std::vector<uint8_t>>(val_rows.size(), meta), val_rows, valid);

  constexpr int variants = 3;  // flagged, not flagged, flagged into DECIMAL128
  std::vector<std::string_view> paths;
  std::vector<cudf::data_type> types;
  std::vector<bool> flags;
  std::vector<int32_t> precisions;
  for (auto const& [p, s] : targets) {
    for (int v = 0; v < variants; ++v) {
      paths.push_back("a");
      types.push_back(spark_decimal_type(p, s, v == 2));
      flags.push_back(v != 1);
      precisions.push_back(p);
    }
  }
  expns::extract_variant_fields_options options;
  options.spark_try_cast           = flags;
  options.spark_decimal_precisions = precisions;
  options.return_statuses          = true;
  options.return_source_types      = true;
  auto const stream                = cudf::test::get_default_stream();
  auto const got          = expns::extract_typed_variant_fields(col, paths, types, options, stream);
  options.return_statuses = false;
  options.return_source_types = false;
  auto const bare = expns::extract_typed_variant_fields(col, paths, types, options, stream);

  for (std::size_t t = 0; t < targets.size(); ++t) {
    for (int v = 0; v < variants; ++v) {
      auto const k = t * variants + static_cast<std::size_t>(v);
      SCOPED_TRACE("decimal(" + std::to_string(targets[t].first) + ", " +
                   std::to_string(targets[t].second) + ") as " + cudf::type_to_name(types[k]) +
                   (flags[k] ? " (try)" : ""));
      auto const column = got.columns->get_column(static_cast<cudf::size_type>(k)).view();
      EXPECT_EQ(column.type(), types[k]);
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(bare.columns->get_column(static_cast<cudf::size_type>(k)),
                                     column);
      EXPECT_EQ(bare.status_counts[k], got.status_counts[k]);
      auto const statuses = cudf::test::to_host<uint8_t>(*got.statuses[k]).first;
      auto const sources  = cudf::test::to_host<uint8_t>(*got.source_types[k]).first;
      auto const values   = decimal_unscaled(column);
      auto const mask =
        column.nullable() ? cudf::test::bitmask_to_host(column) : std::vector<cudf::bitmask_type>{};
      std::array<cudf::size_type, expns::num_variant_operation_statuses> counts{};
      std::array<cudf::size_type, expns::num_variant_logical_types> source_counts{};
      for (cudf::size_type row = 0; row < num_rows; ++row) {
        auto const r      = static_cast<std::size_t>(row);
        uint8_t status    = 0;
        __int128_t value  = 0;
        uint8_t source    = expns::variant_no_source_type;
        std::string label = "missing path";
        if (r == missing_row) {
          status = static_cast<uint8_t>(op_status::MISSING_PATH);
        } else if (r == null_row) {
          status = static_cast<uint8_t>(op_status::ROW_NULL);
          label  = "null row";
        } else {
          auto const& c    = cases[row_case[r]];
          auto const& cell = c.expected.size() == 1 ? c.expected[0] : c.expected[t];
          label            = c.label;
          status           = cell.status;
          value            = cell.value;
          if (!flags[k] && c.needs_flag) {
            status = static_cast<uint8_t>(op_status::TYPE_MISMATCH);
          }
          if (status == static_cast<uint8_t>(op_status::TYPE_MISMATCH)) { source = c.source; }
        }
        SCOPED_TRACE(label + ", row " + std::to_string(row));
        EXPECT_EQ(int{statuses[r]}, int{status});
        bool const is_valid = mask.empty() || cudf::bit_is_set(mask.data(), row);
        EXPECT_EQ(is_valid, status == static_cast<uint8_t>(op_status::SUCCESS));
        if (is_valid && status == static_cast<uint8_t>(op_status::SUCCESS)) {
          EXPECT_EQ(i128_text(values[r]), i128_text(value));
        }
        EXPECT_EQ(int{sources[r]}, int{source});
        ++counts[statuses[r]];
        if (sources[r] != expns::variant_no_source_type) { ++source_counts[sources[r]]; }
      }
      EXPECT_EQ(got.status_counts[k], counts);
      EXPECT_EQ(got.source_type_counts[k], source_counts);
      EXPECT_EQ(column.null_count(),
                num_rows - counts[static_cast<std::size_t>(op_status::SUCCESS)]);
    }
  }
}

// The Spark decimal targets of the table below, (precision, scale)
std::vector<std::pair<int, int>> const spark_decimal_targets{
  {1, 0},  {1, 1},   {2, 1},  {5, 2},  {9, 0},   {9, 2},   {9, 9},
  {10, 0}, {10, 5},  {18, 0}, {18, 2}, {18, 18}, {19, 0},  {19, 4},
  {20, 2}, {28, 10}, {38, 0}, {38, 2}, {38, 10}, {38, 37}, {38, 38}};

}  // namespace

struct SparkDecimalTest : public cudf::test::BaseFixture {};

// Every row of this table was produced by CPU Spark 4.1.1 (spark-4.1.1-bin-hadoop3, local, Java
// 17): `try_variant_get(v, '$', 'decimal(p,s)')` for each target above, with
// v = CAST(CAST('<text>' AS DECIMAL(<digits>,<scale of the text>)) AS VARIANT),
// parse_json('<integer>') or parse_json('true' / 'false')
// (multifield-native/coerce/n5/spark/spark_expected_n5.py, expected.json, turned into C++ by
// gen_decimal_table.py). Each value is encoded as Spark stores it (the smallest integer width, the
// decimal width that holds its digits and scale) and also in the wider decimal widths (or as an
// INT64), since Spark's result depends only on the value. A null from Spark is OVERFLOW here; an
// integer or boolean is TYPE_MISMATCH without the TRY cast flag.
TEST_F(SparkDecimalTest, MatchesSpark411)
{
  // clang-format off
  std::vector<decimal_case> const cases{
    {"decimal 0", {enc_decimal4(0, 0), enc_decimal8(0LL, 0), enc_decimal16(0, 0)}, false,
     {dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0)}},
    {"decimal 0.0", {enc_decimal4(0, 1), enc_decimal8(0LL, 1), enc_decimal16(0, 1)}, false,
     {dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0)}},
    {"decimal 0.00000", {enc_decimal4(0, 5), enc_decimal8(0LL, 5), enc_decimal16(0, 5)}, false,
     {dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0)}},
    {"decimal -0.0", {enc_decimal4(0, 1), enc_decimal8(0LL, 1), enc_decimal16(0, 1)}, false,
     {dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0)}},
    {"decimal 1", {enc_decimal4(1, 0), enc_decimal8(1LL, 0), enc_decimal16(1, 0)}, false,
     {dec_ok(1), dec_ovf(), dec_ok(10), dec_ok(100), dec_ok(1), dec_ok(100), dec_ovf(), dec_ok(1), dec_ok(100000), dec_ok(1), dec_ok(100), dec_ovf(), dec_ok(1), dec_ok(10000), dec_ok(100), dec_ok(10000000000LL), dec_ok(1), dec_ok(100), dec_ok(10000000000LL), dec_ok(((__int128_t{542101086242752217LL} << 64) | __int128_t{0xf436a000000000ULL})), dec_ovf()}},
    {"decimal -1", {enc_decimal4(-1, 0), enc_decimal8(-1LL, 0), enc_decimal16(-1, 0)}, false,
     {dec_ok(-1), dec_ovf(), dec_ok(-10), dec_ok(-100), dec_ok(-1), dec_ok(-100), dec_ovf(), dec_ok(-1), dec_ok(-100000), dec_ok(-1), dec_ok(-100), dec_ovf(), dec_ok(-1), dec_ok(-10000), dec_ok(-100), dec_ok(-10000000000LL), dec_ok(-1), dec_ok(-100), dec_ok(-10000000000LL), dec_ok((-((__int128_t{542101086242752217LL} << 64) | __int128_t{0xf436a000000000ULL}))), dec_ovf()}},
    {"decimal 100", {enc_decimal4(100, 0), enc_decimal8(100LL, 0), enc_decimal16(100, 0)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(10000), dec_ok(100), dec_ok(10000), dec_ovf(), dec_ok(100), dec_ok(10000000), dec_ok(100), dec_ok(10000), dec_ovf(), dec_ok(100), dec_ok(1000000), dec_ok(10000), dec_ok(1000000000000LL), dec_ok(100), dec_ok(10000), dec_ok(1000000000000LL), dec_ovf(), dec_ovf()}},
    {"decimal 100.00", {enc_decimal4(10000, 2), enc_decimal8(10000LL, 2), enc_decimal16(10000, 2)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(10000), dec_ok(100), dec_ok(10000), dec_ovf(), dec_ok(100), dec_ok(10000000), dec_ok(100), dec_ok(10000), dec_ovf(), dec_ok(100), dec_ok(1000000), dec_ok(10000), dec_ok(1000000000000LL), dec_ok(100), dec_ok(10000), dec_ok(1000000000000LL), dec_ovf(), dec_ovf()}},
    {"decimal 1.500", {enc_decimal4(1500, 3), enc_decimal8(1500LL, 3), enc_decimal16(1500, 3)}, false,
     {dec_ok(2), dec_ovf(), dec_ok(15), dec_ok(150), dec_ok(2), dec_ok(150), dec_ovf(), dec_ok(2), dec_ok(150000), dec_ok(2), dec_ok(150), dec_ovf(), dec_ok(2), dec_ok(15000), dec_ok(150), dec_ok(15000000000LL), dec_ok(2), dec_ok(150), dec_ok(15000000000LL), dec_ok(((__int128_t{813151629364128325LL} << 64) | __int128_t{0x816e51f000000000ULL})), dec_ovf()}},
    {"decimal 123.4500", {enc_decimal4(1234500, 4), enc_decimal8(1234500LL, 4), enc_decimal16(1234500, 4)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(12345), dec_ok(123), dec_ok(12345), dec_ovf(), dec_ok(123), dec_ok(12345000), dec_ok(123), dec_ok(12345), dec_ovf(), dec_ok(123), dec_ok(1234500), dec_ok(12345), dec_ok(1234500000000LL), dec_ok(123), dec_ok(12345), dec_ok(1234500000000LL), dec_ovf(), dec_ovf()}},
    {"decimal 1.5", {enc_decimal4(15, 1), enc_decimal8(15LL, 1), enc_decimal16(15, 1)}, false,
     {dec_ok(2), dec_ovf(), dec_ok(15), dec_ok(150), dec_ok(2), dec_ok(150), dec_ovf(), dec_ok(2), dec_ok(150000), dec_ok(2), dec_ok(150), dec_ovf(), dec_ok(2), dec_ok(15000), dec_ok(150), dec_ok(15000000000LL), dec_ok(2), dec_ok(150), dec_ok(15000000000LL), dec_ok(((__int128_t{813151629364128325LL} << 64) | __int128_t{0x816e51f000000000ULL})), dec_ovf()}},
    {"decimal -1.5", {enc_decimal4(-15, 1), enc_decimal8(-15LL, 1), enc_decimal16(-15, 1)}, false,
     {dec_ok(-2), dec_ovf(), dec_ok(-15), dec_ok(-150), dec_ok(-2), dec_ok(-150), dec_ovf(), dec_ok(-2), dec_ok(-150000), dec_ok(-2), dec_ok(-150), dec_ovf(), dec_ok(-2), dec_ok(-15000), dec_ok(-150), dec_ok(-15000000000LL), dec_ok(-2), dec_ok(-150), dec_ok(-15000000000LL), dec_ok((-((__int128_t{813151629364128325LL} << 64) | __int128_t{0x816e51f000000000ULL}))), dec_ovf()}},
    {"decimal 2.5", {enc_decimal4(25, 1), enc_decimal8(25LL, 1), enc_decimal16(25, 1)}, false,
     {dec_ok(3), dec_ovf(), dec_ok(25), dec_ok(250), dec_ok(3), dec_ok(250), dec_ovf(), dec_ok(3), dec_ok(250000), dec_ok(3), dec_ok(250), dec_ovf(), dec_ok(3), dec_ok(25000), dec_ok(250), dec_ok(25000000000LL), dec_ok(3), dec_ok(250), dec_ok(25000000000LL), dec_ok(((__int128_t{1355252715606880542LL} << 64) | __int128_t{0x8262889000000000ULL})), dec_ovf()}},
    {"decimal -2.5", {enc_decimal4(-25, 1), enc_decimal8(-25LL, 1), enc_decimal16(-25, 1)}, false,
     {dec_ok(-3), dec_ovf(), dec_ok(-25), dec_ok(-250), dec_ok(-3), dec_ok(-250), dec_ovf(), dec_ok(-3), dec_ok(-250000), dec_ok(-3), dec_ok(-250), dec_ovf(), dec_ok(-3), dec_ok(-25000), dec_ok(-250), dec_ok(-25000000000LL), dec_ok(-3), dec_ok(-250), dec_ok(-25000000000LL), dec_ok((-((__int128_t{1355252715606880542LL} << 64) | __int128_t{0x8262889000000000ULL}))), dec_ovf()}},
    {"decimal 0.5", {enc_decimal4(5, 1), enc_decimal8(5LL, 1), enc_decimal16(5, 1)}, false,
     {dec_ok(1), dec_ok(5), dec_ok(5), dec_ok(50), dec_ok(1), dec_ok(50), dec_ok(500000000), dec_ok(1), dec_ok(50000), dec_ok(1), dec_ok(50), dec_ok(500000000000000000LL), dec_ok(1), dec_ok(5000), dec_ok(50), dec_ok(5000000000LL), dec_ok(1), dec_ok(50), dec_ok(5000000000LL), dec_ok(((__int128_t{271050543121376108LL} << 64) | __int128_t{0x807a1b5000000000ULL})), dec_ok(((__int128_t{2710505431213761085LL} << 64) | __int128_t{0x4c5112000000000ULL}))}},
    {"decimal -0.5", {enc_decimal4(-5, 1), enc_decimal8(-5LL, 1), enc_decimal16(-5, 1)}, false,
     {dec_ok(-1), dec_ok(-5), dec_ok(-5), dec_ok(-50), dec_ok(-1), dec_ok(-50), dec_ok(-500000000), dec_ok(-1), dec_ok(-50000), dec_ok(-1), dec_ok(-50), dec_ok(-500000000000000000LL), dec_ok(-1), dec_ok(-5000), dec_ok(-50), dec_ok(-5000000000LL), dec_ok(-1), dec_ok(-50), dec_ok(-5000000000LL), dec_ok((-((__int128_t{271050543121376108LL} << 64) | __int128_t{0x807a1b5000000000ULL}))), dec_ok((-((__int128_t{2710505431213761085LL} << 64) | __int128_t{0x4c5112000000000ULL})))}},
    {"decimal 0.05", {enc_decimal4(5, 2), enc_decimal8(5LL, 2), enc_decimal16(5, 2)}, false,
     {dec_ok(0), dec_ok(1), dec_ok(1), dec_ok(5), dec_ok(0), dec_ok(5), dec_ok(50000000), dec_ok(0), dec_ok(5000), dec_ok(0), dec_ok(5), dec_ok(50000000000000000LL), dec_ok(0), dec_ok(500), dec_ok(5), dec_ok(500000000), dec_ok(0), dec_ok(5), dec_ok(500000000), dec_ok(((__int128_t{27105054312137610LL} << 64) | __int128_t{0xd9a5cf8800000000ULL})), dec_ok(((__int128_t{271050543121376108LL} << 64) | __int128_t{0x807a1b5000000000ULL}))}},
    {"decimal -0.05", {enc_decimal4(-5, 2), enc_decimal8(-5LL, 2), enc_decimal16(-5, 2)}, false,
     {dec_ok(0), dec_ok(-1), dec_ok(-1), dec_ok(-5), dec_ok(0), dec_ok(-5), dec_ok(-50000000), dec_ok(0), dec_ok(-5000), dec_ok(0), dec_ok(-5), dec_ok(-50000000000000000LL), dec_ok(0), dec_ok(-500), dec_ok(-5), dec_ok(-500000000), dec_ok(0), dec_ok(-5), dec_ok(-500000000), dec_ok((-((__int128_t{27105054312137610LL} << 64) | __int128_t{0xd9a5cf8800000000ULL}))), dec_ok((-((__int128_t{271050543121376108LL} << 64) | __int128_t{0x807a1b5000000000ULL})))}},
    {"decimal 0.15", {enc_decimal4(15, 2), enc_decimal8(15LL, 2), enc_decimal16(15, 2)}, false,
     {dec_ok(0), dec_ok(2), dec_ok(2), dec_ok(15), dec_ok(0), dec_ok(15), dec_ok(150000000), dec_ok(0), dec_ok(15000), dec_ok(0), dec_ok(15), dec_ok(150000000000000000LL), dec_ok(0), dec_ok(1500), dec_ok(15), dec_ok(1500000000), dec_ok(0), dec_ok(15), dec_ok(1500000000), dec_ok(((__int128_t{81315162936412832LL} << 64) | __int128_t{0x8cf16e9800000000ULL})), dec_ok(((__int128_t{813151629364128325LL} << 64) | __int128_t{0x816e51f000000000ULL}))}},
    {"decimal -0.15", {enc_decimal4(-15, 2), enc_decimal8(-15LL, 2), enc_decimal16(-15, 2)}, false,
     {dec_ok(0), dec_ok(-2), dec_ok(-2), dec_ok(-15), dec_ok(0), dec_ok(-15), dec_ok(-150000000), dec_ok(0), dec_ok(-15000), dec_ok(0), dec_ok(-15), dec_ok(-150000000000000000LL), dec_ok(0), dec_ok(-1500), dec_ok(-15), dec_ok(-1500000000), dec_ok(0), dec_ok(-15), dec_ok(-1500000000), dec_ok((-((__int128_t{81315162936412832LL} << 64) | __int128_t{0x8cf16e9800000000ULL}))), dec_ok((-((__int128_t{813151629364128325LL} << 64) | __int128_t{0x816e51f000000000ULL})))}},
    {"decimal 0.25", {enc_decimal4(25, 2), enc_decimal8(25LL, 2), enc_decimal16(25, 2)}, false,
     {dec_ok(0), dec_ok(3), dec_ok(3), dec_ok(25), dec_ok(0), dec_ok(25), dec_ok(250000000), dec_ok(0), dec_ok(25000), dec_ok(0), dec_ok(25), dec_ok(250000000000000000LL), dec_ok(0), dec_ok(2500), dec_ok(25), dec_ok(2500000000LL), dec_ok(0), dec_ok(25), dec_ok(2500000000LL), dec_ok(((__int128_t{135525271560688054LL} << 64) | __int128_t{0x403d0da800000000ULL})), dec_ok(((__int128_t{1355252715606880542LL} << 64) | __int128_t{0x8262889000000000ULL}))}},
    {"decimal -0.25", {enc_decimal4(-25, 2), enc_decimal8(-25LL, 2), enc_decimal16(-25, 2)}, false,
     {dec_ok(0), dec_ok(-3), dec_ok(-3), dec_ok(-25), dec_ok(0), dec_ok(-25), dec_ok(-250000000), dec_ok(0), dec_ok(-25000), dec_ok(0), dec_ok(-25), dec_ok(-250000000000000000LL), dec_ok(0), dec_ok(-2500), dec_ok(-25), dec_ok(-2500000000LL), dec_ok(0), dec_ok(-25), dec_ok(-2500000000LL), dec_ok((-((__int128_t{135525271560688054LL} << 64) | __int128_t{0x403d0da800000000ULL}))), dec_ok((-((__int128_t{1355252715606880542LL} << 64) | __int128_t{0x8262889000000000ULL})))}},
    {"decimal 0.45", {enc_decimal4(45, 2), enc_decimal8(45LL, 2), enc_decimal16(45, 2)}, false,
     {dec_ok(0), dec_ok(5), dec_ok(5), dec_ok(45), dec_ok(0), dec_ok(45), dec_ok(450000000), dec_ok(0), dec_ok(45000), dec_ok(0), dec_ok(45), dec_ok(450000000000000000LL), dec_ok(0), dec_ok(4500), dec_ok(45), dec_ok(4500000000LL), dec_ok(0), dec_ok(45), dec_ok(4500000000LL), dec_ok(((__int128_t{243945488809238497LL} << 64) | __int128_t{0xa6d44bc800000000ULL})), dec_ok(((__int128_t{2439454888092384976LL} << 64) | __int128_t{0x844af5d000000000ULL}))}},
    {"decimal 0.449", {enc_decimal4(449, 3), enc_decimal8(449LL, 3), enc_decimal16(449, 3)}, false,
     {dec_ok(0), dec_ok(4), dec_ok(4), dec_ok(45), dec_ok(0), dec_ok(45), dec_ok(449000000), dec_ok(0), dec_ok(44900), dec_ok(0), dec_ok(45), dec_ok(449000000000000000LL), dec_ok(0), dec_ok(4490), dec_ok(45), dec_ok(4490000000LL), dec_ok(0), dec_ok(45), dec_ok(4490000000LL), dec_ok(((__int128_t{243403387722995745LL} << 64) | __int128_t{0x6f46bd6400000000ULL})), dec_ok(((__int128_t{2434033877229957454LL} << 64) | __int128_t{0x58c365e800000000ULL}))}},
    {"decimal -0.449", {enc_decimal4(-449, 3), enc_decimal8(-449LL, 3), enc_decimal16(-449, 3)}, false,
     {dec_ok(0), dec_ok(-4), dec_ok(-4), dec_ok(-45), dec_ok(0), dec_ok(-45), dec_ok(-449000000), dec_ok(0), dec_ok(-44900), dec_ok(0), dec_ok(-45), dec_ok(-449000000000000000LL), dec_ok(0), dec_ok(-4490), dec_ok(-45), dec_ok(-4490000000LL), dec_ok(0), dec_ok(-45), dec_ok(-4490000000LL), dec_ok((-((__int128_t{243403387722995745LL} << 64) | __int128_t{0x6f46bd6400000000ULL}))), dec_ok((-((__int128_t{2434033877229957454LL} << 64) | __int128_t{0x58c365e800000000ULL})))}},
    {"decimal 0.55", {enc_decimal4(55, 2), enc_decimal8(55LL, 2), enc_decimal16(55, 2)}, false,
     {dec_ok(1), dec_ok(6), dec_ok(6), dec_ok(55), dec_ok(1), dec_ok(55), dec_ok(550000000), dec_ok(1), dec_ok(55000), dec_ok(1), dec_ok(55), dec_ok(550000000000000000LL), dec_ok(1), dec_ok(5500), dec_ok(55), dec_ok(5500000000LL), dec_ok(1), dec_ok(55), dec_ok(5500000000LL), dec_ok(((__int128_t{298155597433513719LL} << 64) | __int128_t{0x5a1fead800000000ULL})), dec_ok(((__int128_t{2981555974335137193LL} << 64) | __int128_t{0x853f2c7000000000ULL}))}},
    {"decimal 1.05", {enc_decimal4(105, 2), enc_decimal8(105LL, 2), enc_decimal16(105, 2)}, false,
     {dec_ok(1), dec_ovf(), dec_ok(11), dec_ok(105), dec_ok(1), dec_ok(105), dec_ovf(), dec_ok(1), dec_ok(105000), dec_ok(1), dec_ok(105), dec_ovf(), dec_ok(1), dec_ok(10500), dec_ok(105), dec_ok(10500000000LL), dec_ok(1), dec_ok(105), dec_ok(10500000000LL), dec_ok(((__int128_t{569206140554889827LL} << 64) | __int128_t{0xda9a062800000000ULL})), dec_ovf()}},
    {"decimal -1.05", {enc_decimal4(-105, 2), enc_decimal8(-105LL, 2), enc_decimal16(-105, 2)}, false,
     {dec_ok(-1), dec_ovf(), dec_ok(-11), dec_ok(-105), dec_ok(-1), dec_ok(-105), dec_ovf(), dec_ok(-1), dec_ok(-105000), dec_ok(-1), dec_ok(-105), dec_ovf(), dec_ok(-1), dec_ok(-10500), dec_ok(-105), dec_ok(-10500000000LL), dec_ok(-1), dec_ok(-105), dec_ok(-10500000000LL), dec_ok((-((__int128_t{569206140554889827LL} << 64) | __int128_t{0xda9a062800000000ULL}))), dec_ovf()}},
    {"decimal 12.345", {enc_decimal4(12345, 3), enc_decimal8(12345LL, 3), enc_decimal16(12345, 3)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(1235), dec_ok(12), dec_ok(1235), dec_ovf(), dec_ok(12), dec_ok(1234500), dec_ok(12), dec_ok(1235), dec_ovf(), dec_ok(12), dec_ok(123450), dec_ok(1235), dec_ok(123450000000LL), dec_ok(12), dec_ok(1235), dec_ok(123450000000LL), dec_ovf(), dec_ovf()}},
    {"decimal -12.345", {enc_decimal4(-12345, 3), enc_decimal8(-12345LL, 3), enc_decimal16(-12345, 3)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(-1235), dec_ok(-12), dec_ok(-1235), dec_ovf(), dec_ok(-12), dec_ok(-1234500), dec_ok(-12), dec_ok(-1235), dec_ovf(), dec_ok(-12), dec_ok(-123450), dec_ok(-1235), dec_ok(-123450000000LL), dec_ok(-12), dec_ok(-1235), dec_ok(-123450000000LL), dec_ovf(), dec_ovf()}},
    {"decimal 12.355", {enc_decimal4(12355, 3), enc_decimal8(12355LL, 3), enc_decimal16(12355, 3)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(1236), dec_ok(12), dec_ok(1236), dec_ovf(), dec_ok(12), dec_ok(1235500), dec_ok(12), dec_ok(1236), dec_ovf(), dec_ok(12), dec_ok(123550), dec_ok(1236), dec_ok(123550000000LL), dec_ok(12), dec_ok(1236), dec_ok(123550000000LL), dec_ovf(), dec_ovf()}},
    {"decimal -12.355", {enc_decimal4(-12355, 3), enc_decimal8(-12355LL, 3), enc_decimal16(-12355, 3)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(-1236), dec_ok(-12), dec_ok(-1236), dec_ovf(), dec_ok(-12), dec_ok(-1235500), dec_ok(-12), dec_ok(-1236), dec_ovf(), dec_ok(-12), dec_ok(-123550), dec_ok(-1236), dec_ok(-123550000000LL), dec_ok(-12), dec_ok(-1236), dec_ok(-123550000000LL), dec_ovf(), dec_ovf()}},
    {"decimal 0.005", {enc_decimal4(5, 3), enc_decimal8(5LL, 3), enc_decimal16(5, 3)}, false,
     {dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(1), dec_ok(0), dec_ok(1), dec_ok(5000000), dec_ok(0), dec_ok(500), dec_ok(0), dec_ok(1), dec_ok(5000000000000000LL), dec_ok(0), dec_ok(50), dec_ok(1), dec_ok(50000000), dec_ok(0), dec_ok(1), dec_ok(50000000), dec_ok(((__int128_t{2710505431213761LL} << 64) | __int128_t{0x15c3c7f400000000ULL})), dec_ok(((__int128_t{27105054312137610LL} << 64) | __int128_t{0xd9a5cf8800000000ULL}))}},
    {"decimal -0.005", {enc_decimal4(-5, 3), enc_decimal8(-5LL, 3), enc_decimal16(-5, 3)}, false,
     {dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(-1), dec_ok(0), dec_ok(-1), dec_ok(-5000000), dec_ok(0), dec_ok(-500), dec_ok(0), dec_ok(-1), dec_ok(-5000000000000000LL), dec_ok(0), dec_ok(-50), dec_ok(-1), dec_ok(-50000000), dec_ok(0), dec_ok(-1), dec_ok(-50000000), dec_ok((-((__int128_t{2710505431213761LL} << 64) | __int128_t{0x15c3c7f400000000ULL}))), dec_ok((-((__int128_t{27105054312137610LL} << 64) | __int128_t{0xd9a5cf8800000000ULL})))}},
    {"decimal 0.0049999", {enc_decimal4(49999, 7), enc_decimal8(49999LL, 7), enc_decimal16(49999, 7)}, false,
     {dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(4999900), dec_ok(0), dec_ok(500), dec_ok(0), dec_ok(0), dec_ok(4999900000000000LL), dec_ok(0), dec_ok(50), dec_ok(0), dec_ok(49999000), dec_ok(0), dec_ok(0), dec_ok(49999000), dec_ok(((__int128_t{2710451221105136LL} << 64) | __int128_t{0xcf4eda09c0000000ULL})), dec_ok(((__int128_t{27104512211051368LL} << 64) | __int128_t{0x1914846180000000ULL}))}},
    {"decimal -0.0049999", {enc_decimal4(-49999, 7), enc_decimal8(-49999LL, 7), enc_decimal16(-49999, 7)}, false,
     {dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(-4999900), dec_ok(0), dec_ok(-500), dec_ok(0), dec_ok(0), dec_ok(-4999900000000000LL), dec_ok(0), dec_ok(-50), dec_ok(0), dec_ok(-49999000), dec_ok(0), dec_ok(0), dec_ok(-49999000), dec_ok((-((__int128_t{2710451221105136LL} << 64) | __int128_t{0xcf4eda09c0000000ULL}))), dec_ok((-((__int128_t{27104512211051368LL} << 64) | __int128_t{0x1914846180000000ULL})))}},
    {"decimal 9.995", {enc_decimal4(9995, 3), enc_decimal8(9995LL, 3), enc_decimal16(9995, 3)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(1000), dec_ok(10), dec_ok(1000), dec_ovf(), dec_ok(10), dec_ok(999500), dec_ok(10), dec_ok(1000), dec_ovf(), dec_ok(10), dec_ok(99950), dec_ok(1000), dec_ok(99950000000LL), dec_ok(10), dec_ok(1000), dec_ok(99950000000LL), dec_ok(((__int128_t{5418300356996308408LL} << 64) | __int128_t{0xf3c65a4c00000000ULL})), dec_ovf()}},
    {"decimal -9.995", {enc_decimal4(-9995, 3), enc_decimal8(-9995LL, 3), enc_decimal16(-9995, 3)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(-1000), dec_ok(-10), dec_ok(-1000), dec_ovf(), dec_ok(-10), dec_ok(-999500), dec_ok(-10), dec_ok(-1000), dec_ovf(), dec_ok(-10), dec_ok(-99950), dec_ok(-1000), dec_ok(-99950000000LL), dec_ok(-10), dec_ok(-1000), dec_ok(-99950000000LL), dec_ok((-((__int128_t{5418300356996308408LL} << 64) | __int128_t{0xf3c65a4c00000000ULL}))), dec_ovf()}},
    {"decimal 9.9949", {enc_decimal4(99949, 4), enc_decimal8(99949LL, 4), enc_decimal16(99949, 4)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(999), dec_ok(10), dec_ok(999), dec_ovf(), dec_ok(10), dec_ok(999490), dec_ok(10), dec_ok(999), dec_ovf(), dec_ok(10), dec_ok(99949), dec_ok(999), dec_ok(99949000000LL), dec_ok(10), dec_ok(999), dec_ok(99949000000LL), dec_ok(((__int128_t{5418246146887684133LL} << 64) | __int128_t{0xbb04ff4200000000ULL})), dec_ovf()}},
    {"decimal 0.000005", {enc_decimal4(5, 6), enc_decimal8(5LL, 6), enc_decimal16(5, 6)}, false,
     {dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(5000), dec_ok(0), dec_ok(1), dec_ok(0), dec_ok(0), dec_ok(5000000000000LL), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(50000), dec_ok(0), dec_ok(0), dec_ok(50000), dec_ok(((__int128_t{2710505431213LL} << 64) | __int128_t{0xc2d677c080000000ULL})), dec_ok(((__int128_t{27105054312137LL} << 64) | __int128_t{0x9c60ad8500000000ULL}))}},
    {"decimal 0.0000049", {enc_decimal4(49, 7), enc_decimal8(49LL, 7), enc_decimal16(49, 7)}, false,
     {dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(4900), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(4900000000000LL), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(49000), dec_ok(0), dec_ok(0), dec_ok(49000), dec_ok(((__int128_t{2656295322589LL} << 64) | __int128_t{0x7c6189d640000000ULL})), dec_ok(((__int128_t{26562953225894LL} << 64) | __int128_t{0xdbcf625e80000000ULL}))}},
    {"decimal -0.000005", {enc_decimal4(-5, 6), enc_decimal8(-5LL, 6), enc_decimal16(-5, 6)}, false,
     {dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(-5000), dec_ok(0), dec_ok(-1), dec_ok(0), dec_ok(0), dec_ok(-5000000000000LL), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(-50000), dec_ok(0), dec_ok(0), dec_ok(-50000), dec_ok((-((__int128_t{2710505431213LL} << 64) | __int128_t{0xc2d677c080000000ULL}))), dec_ok((-((__int128_t{27105054312137LL} << 64) | __int128_t{0x9c60ad8500000000ULL})))}},
    {"decimal 0.4999999999", {enc_decimal8(4999999999LL, 10), enc_decimal16(4999999999LL, 10)}, false,
     {dec_ok(0), dec_ok(5), dec_ok(5), dec_ok(50), dec_ok(0), dec_ok(50), dec_ok(500000000), dec_ok(0), dec_ok(50000), dec_ok(0), dec_ok(50), dec_ok(499999999900000000LL), dec_ok(0), dec_ok(5000), dec_ok(50), dec_ok(4999999999LL), dec_ok(0), dec_ok(50), dec_ok(4999999999LL), dec_ok(((__int128_t{271050543067165999LL} << 64) | __int128_t{0xe0a99b1318000000ULL})), dec_ok(((__int128_t{2710505430671659998LL} << 64) | __int128_t{0xc6a00ebef0000000ULL}))}},
    {"decimal 0.50000000001", {enc_decimal8(50000000001LL, 11), enc_decimal16(50000000001LL, 11)}, false,
     {dec_ok(1), dec_ok(5), dec_ok(5), dec_ok(50), dec_ok(1), dec_ok(50), dec_ok(500000000), dec_ok(1), dec_ok(50000), dec_ok(1), dec_ok(50), dec_ok(500000000010000000LL), dec_ok(1), dec_ok(5000), dec_ok(50), dec_ok(5000000000LL), dec_ok(1), dec_ok(50), dec_ok(5000000000LL), dec_ok(((__int128_t{271050543126797119LL} << 64) | __int128_t{0x5d422822e4000000ULL})), dec_ok(((__int128_t{2710505431267971193LL} << 64) | __int128_t{0xa495915ce8000000ULL}))}},
    {"decimal -0.50000000001", {enc_decimal8(-50000000001LL, 11), enc_decimal16(-50000000001LL, 11)}, false,
     {dec_ok(-1), dec_ok(-5), dec_ok(-5), dec_ok(-50), dec_ok(-1), dec_ok(-50), dec_ok(-500000000), dec_ok(-1), dec_ok(-50000), dec_ok(-1), dec_ok(-50), dec_ok(-500000000010000000LL), dec_ok(-1), dec_ok(-5000), dec_ok(-50), dec_ok(-5000000000LL), dec_ok(-1), dec_ok(-50), dec_ok(-5000000000LL), dec_ok((-((__int128_t{271050543126797119LL} << 64) | __int128_t{0x5d422822e4000000ULL}))), dec_ok((-((__int128_t{2710505431267971193LL} << 64) | __int128_t{0xa495915ce8000000ULL})))}},
    {"decimal 999.995", {enc_decimal4(999995, 3), enc_decimal8(999995LL, 3), enc_decimal16(999995, 3)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(1000), dec_ok(100000), dec_ovf(), dec_ok(1000), dec_ok(99999500), dec_ok(1000), dec_ok(100000), dec_ovf(), dec_ok(1000), dec_ok(9999950), dec_ok(100000), dec_ok(9999950000000LL), dec_ok(1000), dec_ok(100000), dec_ok(9999950000000LL), dec_ovf(), dec_ovf()}},
    {"decimal -999.995", {enc_decimal4(-999995, 3), enc_decimal8(-999995LL, 3), enc_decimal16(-999995, 3)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(-1000), dec_ok(-100000), dec_ovf(), dec_ok(-1000), dec_ok(-99999500), dec_ok(-1000), dec_ok(-100000), dec_ovf(), dec_ok(-1000), dec_ok(-9999950), dec_ok(-100000), dec_ok(-9999950000000LL), dec_ok(-1000), dec_ok(-100000), dec_ok(-9999950000000LL), dec_ovf(), dec_ovf()}},
    {"decimal 999.994", {enc_decimal4(999994, 3), enc_decimal8(999994LL, 3), enc_decimal16(999994, 3)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(99999), dec_ok(1000), dec_ok(99999), dec_ovf(), dec_ok(1000), dec_ok(99999400), dec_ok(1000), dec_ok(99999), dec_ovf(), dec_ok(1000), dec_ok(9999940), dec_ok(99999), dec_ok(9999940000000LL), dec_ok(1000), dec_ok(99999), dec_ok(9999940000000LL), dec_ovf(), dec_ovf()}},
    {"decimal 9999999.99", {enc_decimal4(999999999, 2), enc_decimal8(999999999LL, 2), enc_decimal16(999999999, 2)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(10000000), dec_ok(999999999), dec_ovf(), dec_ok(10000000), dec_ovf(), dec_ok(10000000), dec_ok(999999999), dec_ovf(), dec_ok(10000000), dec_ok(99999999900LL), dec_ok(999999999), dec_ok(99999999900000000LL), dec_ok(10000000), dec_ok(999999999), dec_ok(99999999900000000LL), dec_ovf(), dec_ovf()}},
    {"decimal -9999999.99", {enc_decimal4(-999999999, 2), enc_decimal8(-999999999LL, 2), enc_decimal16(-999999999, 2)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(-10000000), dec_ok(-999999999), dec_ovf(), dec_ok(-10000000), dec_ovf(), dec_ok(-10000000), dec_ok(-999999999), dec_ovf(), dec_ok(-10000000), dec_ok(-99999999900LL), dec_ok(-999999999), dec_ok(-99999999900000000LL), dec_ok(-10000000), dec_ok(-999999999), dec_ok(-99999999900000000LL), dec_ovf(), dec_ovf()}},
    {"decimal 9999999.995", {enc_decimal8(9999999995LL, 3), enc_decimal16(9999999995LL, 3)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(10000000), dec_ovf(), dec_ovf(), dec_ok(10000000), dec_ovf(), dec_ok(10000000), dec_ok(1000000000), dec_ovf(), dec_ok(10000000), dec_ok(99999999950LL), dec_ok(1000000000), dec_ok(99999999950000000LL), dec_ok(10000000), dec_ok(1000000000), dec_ok(99999999950000000LL), dec_ovf(), dec_ovf()}},
    {"decimal -9999999.995", {enc_decimal8(-9999999995LL, 3), enc_decimal16(-9999999995LL, 3)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(-10000000), dec_ovf(), dec_ovf(), dec_ok(-10000000), dec_ovf(), dec_ok(-10000000), dec_ok(-1000000000), dec_ovf(), dec_ok(-10000000), dec_ok(-99999999950LL), dec_ok(-1000000000), dec_ok(-99999999950000000LL), dec_ok(-10000000), dec_ok(-1000000000), dec_ok(-99999999950000000LL), dec_ovf(), dec_ovf()}},
    {"decimal 9999999.994", {enc_decimal8(9999999994LL, 3), enc_decimal16(9999999994LL, 3)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(10000000), dec_ok(999999999), dec_ovf(), dec_ok(10000000), dec_ovf(), dec_ok(10000000), dec_ok(999999999), dec_ovf(), dec_ok(10000000), dec_ok(99999999940LL), dec_ok(999999999), dec_ok(99999999940000000LL), dec_ok(10000000), dec_ok(999999999), dec_ok(99999999940000000LL), dec_ovf(), dec_ovf()}},
    {"decimal 10000000.00", {enc_decimal8(1000000000LL, 2), enc_decimal16(1000000000, 2)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(10000000), dec_ovf(), dec_ovf(), dec_ok(10000000), dec_ovf(), dec_ok(10000000), dec_ok(1000000000), dec_ovf(), dec_ok(10000000), dec_ok(100000000000LL), dec_ok(1000000000), dec_ok(100000000000000000LL), dec_ok(10000000), dec_ok(1000000000), dec_ok(100000000000000000LL), dec_ovf(), dec_ovf()}},
    {"decimal 999999999.5", {enc_decimal8(9999999995LL, 1), enc_decimal16(9999999995LL, 1)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(1000000000), dec_ovf(), dec_ok(1000000000), dec_ok(99999999950LL), dec_ovf(), dec_ok(1000000000), dec_ok(9999999995000LL), dec_ok(99999999950LL), dec_ok(((__int128_t{0LL} << 64) | __int128_t{0x8ac723035fe20e00ULL})), dec_ok(1000000000), dec_ok(99999999950LL), dec_ok(((__int128_t{0LL} << 64) | __int128_t{0x8ac723035fe20e00ULL})), dec_ovf(), dec_ovf()}},
    {"decimal -999999999.5", {enc_decimal8(-9999999995LL, 1), enc_decimal16(-9999999995LL, 1)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(-1000000000), dec_ovf(), dec_ok(-1000000000), dec_ok(-99999999950LL), dec_ovf(), dec_ok(-1000000000), dec_ok(-9999999995000LL), dec_ok(-99999999950LL), dec_ok((-((__int128_t{0LL} << 64) | __int128_t{0x8ac723035fe20e00ULL}))), dec_ok(-1000000000), dec_ok(-99999999950LL), dec_ok((-((__int128_t{0LL} << 64) | __int128_t{0x8ac723035fe20e00ULL}))), dec_ovf(), dec_ovf()}},
    {"decimal 999999999.4", {enc_decimal8(9999999994LL, 1), enc_decimal16(9999999994LL, 1)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(999999999), dec_ovf(), dec_ovf(), dec_ok(999999999), dec_ovf(), dec_ok(999999999), dec_ok(99999999940LL), dec_ovf(), dec_ok(999999999), dec_ok(9999999994000LL), dec_ok(99999999940LL), dec_ok(((__int128_t{0LL} << 64) | __int128_t{0x8ac7230324474400ULL})), dec_ok(999999999), dec_ok(99999999940LL), dec_ok(((__int128_t{0LL} << 64) | __int128_t{0x8ac7230324474400ULL})), dec_ovf(), dec_ovf()}},
    {"decimal -999999999.4", {enc_decimal8(-9999999994LL, 1), enc_decimal16(-9999999994LL, 1)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(-999999999), dec_ovf(), dec_ovf(), dec_ok(-999999999), dec_ovf(), dec_ok(-999999999), dec_ok(-99999999940LL), dec_ovf(), dec_ok(-999999999), dec_ok(-9999999994000LL), dec_ok(-99999999940LL), dec_ok((-((__int128_t{0LL} << 64) | __int128_t{0x8ac7230324474400ULL}))), dec_ok(-999999999), dec_ok(-99999999940LL), dec_ok((-((__int128_t{0LL} << 64) | __int128_t{0x8ac7230324474400ULL}))), dec_ovf(), dec_ovf()}},
    {"decimal 99999999.95", {enc_decimal8(9999999995LL, 2), enc_decimal16(9999999995LL, 2)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(100000000), dec_ovf(), dec_ovf(), dec_ok(100000000), dec_ovf(), dec_ok(100000000), dec_ok(9999999995LL), dec_ovf(), dec_ok(100000000), dec_ok(999999999500LL), dec_ok(9999999995LL), dec_ok(999999999500000000LL), dec_ok(100000000), dec_ok(9999999995LL), dec_ok(999999999500000000LL), dec_ovf(), dec_ovf()}},
    {"decimal 0.9999999995", {enc_decimal8(9999999995LL, 10), enc_decimal16(9999999995LL, 10)}, false,
     {dec_ok(1), dec_ovf(), dec_ok(10), dec_ok(100), dec_ok(1), dec_ok(100), dec_ovf(), dec_ok(1), dec_ok(100000), dec_ok(1), dec_ok(100), dec_ok(999999999500000000LL), dec_ok(1), dec_ok(10000), dec_ok(100), dec_ok(9999999995LL), dec_ok(1), dec_ok(100), dec_ok(9999999995LL), dec_ok(((__int128_t{542101085971701673LL} << 64) | __int128_t{0xe1e1b56f78000000ULL})), dec_ok(((__int128_t{5421010859717016738LL} << 64) | __int128_t{0xd2d1165ab0000000ULL}))}},
    {"decimal 0.9999999994", {enc_decimal8(9999999994LL, 10), enc_decimal16(9999999994LL, 10)}, false,
     {dec_ok(1), dec_ovf(), dec_ok(10), dec_ok(100), dec_ok(1), dec_ok(100), dec_ok(999999999), dec_ok(1), dec_ok(100000), dec_ok(1), dec_ok(100), dec_ok(999999999400000000LL), dec_ok(1), dec_ok(10000), dec_ok(100), dec_ok(9999999994LL), dec_ok(1), dec_ok(100), dec_ok(9999999994LL), dec_ok(((__int128_t{542101085917491565LL} << 64) | __int128_t{0x4211353290000000ULL})), dec_ok(((__int128_t{5421010859174915652LL} << 64) | __int128_t{0x94ac13f9a0000000ULL}))}},
    {"decimal -0.9999999995", {enc_decimal8(-9999999995LL, 10), enc_decimal16(-9999999995LL, 10)}, false,
     {dec_ok(-1), dec_ovf(), dec_ok(-10), dec_ok(-100), dec_ok(-1), dec_ok(-100), dec_ovf(), dec_ok(-1), dec_ok(-100000), dec_ok(-1), dec_ok(-100), dec_ok(-999999999500000000LL), dec_ok(-1), dec_ok(-10000), dec_ok(-100), dec_ok(-9999999995LL), dec_ok(-1), dec_ok(-100), dec_ok(-9999999995LL), dec_ok((-((__int128_t{542101085971701673LL} << 64) | __int128_t{0xe1e1b56f78000000ULL}))), dec_ok((-((__int128_t{5421010859717016738LL} << 64) | __int128_t{0xd2d1165ab0000000ULL})))}},
    {"decimal 999999999", {enc_decimal4(999999999, 0), enc_decimal8(999999999LL, 0), enc_decimal16(999999999, 0)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(999999999), dec_ovf(), dec_ovf(), dec_ok(999999999), dec_ovf(), dec_ok(999999999), dec_ok(99999999900LL), dec_ovf(), dec_ok(999999999), dec_ok(9999999990000LL), dec_ok(99999999900LL), dec_ok(((__int128_t{0LL} << 64) | __int128_t{0x8ac7230235dc1c00ULL})), dec_ok(999999999), dec_ok(99999999900LL), dec_ok(((__int128_t{0LL} << 64) | __int128_t{0x8ac7230235dc1c00ULL})), dec_ovf(), dec_ovf()}},
    {"decimal -999999999", {enc_decimal4(-999999999, 0), enc_decimal8(-999999999LL, 0), enc_decimal16(-999999999, 0)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(-999999999), dec_ovf(), dec_ovf(), dec_ok(-999999999), dec_ovf(), dec_ok(-999999999), dec_ok(-99999999900LL), dec_ovf(), dec_ok(-999999999), dec_ok(-9999999990000LL), dec_ok(-99999999900LL), dec_ok((-((__int128_t{0LL} << 64) | __int128_t{0x8ac7230235dc1c00ULL}))), dec_ok(-999999999), dec_ok(-99999999900LL), dec_ok((-((__int128_t{0LL} << 64) | __int128_t{0x8ac7230235dc1c00ULL}))), dec_ovf(), dec_ovf()}},
    {"decimal 0.999999999", {enc_decimal4(999999999, 9), enc_decimal8(999999999LL, 9), enc_decimal16(999999999, 9)}, false,
     {dec_ok(1), dec_ovf(), dec_ok(10), dec_ok(100), dec_ok(1), dec_ok(100), dec_ok(999999999), dec_ok(1), dec_ok(100000), dec_ok(1), dec_ok(100), dec_ok(999999999000000000LL), dec_ok(1), dec_ok(10000), dec_ok(100), dec_ok(9999999990LL), dec_ok(1), dec_ok(100), dec_ok(9999999990LL), dec_ok(((__int128_t{542101085700651130LL} << 64) | __int128_t{0xc2cf343ef0000000ULL})), dec_ok(((__int128_t{5421010857006511307LL} << 64) | __int128_t{0x9c180a7560000000ULL}))}},
    {"decimal -0.999999999", {enc_decimal4(-999999999, 9), enc_decimal8(-999999999LL, 9), enc_decimal16(-999999999, 9)}, false,
     {dec_ok(-1), dec_ovf(), dec_ok(-10), dec_ok(-100), dec_ok(-1), dec_ok(-100), dec_ok(-999999999), dec_ok(-1), dec_ok(-100000), dec_ok(-1), dec_ok(-100), dec_ok(-999999999000000000LL), dec_ok(-1), dec_ok(-10000), dec_ok(-100), dec_ok(-9999999990LL), dec_ok(-1), dec_ok(-100), dec_ok(-9999999990LL), dec_ok((-((__int128_t{542101085700651130LL} << 64) | __int128_t{0xc2cf343ef0000000ULL}))), dec_ok((-((__int128_t{5421010857006511307LL} << 64) | __int128_t{0x9c180a7560000000ULL})))}},
    {"decimal 9.99999999", {enc_decimal4(999999999, 8), enc_decimal8(999999999LL, 8), enc_decimal16(999999999, 8)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(1000), dec_ok(10), dec_ok(1000), dec_ovf(), dec_ok(10), dec_ok(1000000), dec_ok(10), dec_ok(1000), dec_ovf(), dec_ok(10), dec_ok(100000), dec_ok(1000), dec_ok(99999999900LL), dec_ok(10), dec_ok(1000), dec_ok(99999999900LL), dec_ok(((__int128_t{5421010857006511307LL} << 64) | __int128_t{0x9c180a7560000000ULL})), dec_ovf()}},
    {"decimal 1000000000", {enc_decimal8(1000000000LL, 0), enc_decimal16(1000000000, 0)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(1000000000), dec_ovf(), dec_ok(1000000000), dec_ok(100000000000LL), dec_ovf(), dec_ok(1000000000), dec_ok(10000000000000LL), dec_ok(100000000000LL), dec_ok(((__int128_t{0LL} << 64) | __int128_t{0x8ac7230489e80000ULL})), dec_ok(1000000000), dec_ok(100000000000LL), dec_ok(((__int128_t{0LL} << 64) | __int128_t{0x8ac7230489e80000ULL})), dec_ovf(), dec_ovf()}},
    {"decimal -1000000000", {enc_decimal8(-1000000000LL, 0), enc_decimal16(-1000000000, 0)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(-1000000000), dec_ovf(), dec_ok(-1000000000), dec_ok(-100000000000LL), dec_ovf(), dec_ok(-1000000000), dec_ok(-10000000000000LL), dec_ok(-100000000000LL), dec_ok((-((__int128_t{0LL} << 64) | __int128_t{0x8ac7230489e80000ULL}))), dec_ok(-1000000000), dec_ok(-100000000000LL), dec_ok((-((__int128_t{0LL} << 64) | __int128_t{0x8ac7230489e80000ULL}))), dec_ovf(), dec_ovf()}},
    {"decimal 999999999999999999", {enc_decimal8(999999999999999999LL, 0), enc_decimal16(999999999999999999LL, 0)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(999999999999999999LL), dec_ovf(), dec_ovf(), dec_ok(999999999999999999LL), dec_ovf(), dec_ok(((__int128_t{5LL} << 64) | __int128_t{0x6bc75e2d630fff9cULL})), dec_ok(((__int128_t{542101086LL} << 64) | __int128_t{0x3e25025ebbf41c00ULL})), dec_ok(999999999999999999LL), dec_ok(((__int128_t{5LL} << 64) | __int128_t{0x6bc75e2d630fff9cULL})), dec_ok(((__int128_t{542101086LL} << 64) | __int128_t{0x3e25025ebbf41c00ULL})), dec_ovf(), dec_ovf()}},
    {"decimal -999999999999999999", {enc_decimal8(-999999999999999999LL, 0), enc_decimal16(-999999999999999999LL, 0)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(-999999999999999999LL), dec_ovf(), dec_ovf(), dec_ok(-999999999999999999LL), dec_ovf(), dec_ok((-((__int128_t{5LL} << 64) | __int128_t{0x6bc75e2d630fff9cULL}))), dec_ok((-((__int128_t{542101086LL} << 64) | __int128_t{0x3e25025ebbf41c00ULL}))), dec_ok(-999999999999999999LL), dec_ok((-((__int128_t{5LL} << 64) | __int128_t{0x6bc75e2d630fff9cULL}))), dec_ok((-((__int128_t{542101086LL} << 64) | __int128_t{0x3e25025ebbf41c00ULL}))), dec_ovf(), dec_ovf()}},
    {"decimal 0.999999999999999999", {enc_decimal8(999999999999999999LL, 18), enc_decimal16(999999999999999999LL, 18)}, false,
     {dec_ok(1), dec_ovf(), dec_ok(10), dec_ok(100), dec_ok(1), dec_ok(100), dec_ovf(), dec_ok(1), dec_ok(100000), dec_ok(1), dec_ok(100), dec_ok(999999999999999999LL), dec_ok(1), dec_ok(10000), dec_ok(100), dec_ok(10000000000LL), dec_ok(1), dec_ok(100), dec_ok(10000000000LL), dec_ok(((__int128_t{542101086242752216LL} << 64) | __int128_t{0x762d139b76180000ULL})), dec_ok(((__int128_t{5421010862427522164LL} << 64) | __int128_t{0x9dc2c4129cf00000ULL}))}},
    {"decimal -0.999999999999999999", {enc_decimal8(-999999999999999999LL, 18), enc_decimal16(-999999999999999999LL, 18)}, false,
     {dec_ok(-1), dec_ovf(), dec_ok(-10), dec_ok(-100), dec_ok(-1), dec_ok(-100), dec_ovf(), dec_ok(-1), dec_ok(-100000), dec_ok(-1), dec_ok(-100), dec_ok(-999999999999999999LL), dec_ok(-1), dec_ok(-10000), dec_ok(-100), dec_ok(-10000000000LL), dec_ok(-1), dec_ok(-100), dec_ok(-10000000000LL), dec_ok((-((__int128_t{542101086242752216LL} << 64) | __int128_t{0x762d139b76180000ULL}))), dec_ok((-((__int128_t{5421010862427522164LL} << 64) | __int128_t{0x9dc2c4129cf00000ULL})))}},
    {"decimal 9999999999999999.99", {enc_decimal8(999999999999999999LL, 2), enc_decimal16(999999999999999999LL, 2)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(10000000000000000LL), dec_ok(999999999999999999LL), dec_ovf(), dec_ok(10000000000000000LL), dec_ovf(), dec_ok(999999999999999999LL), dec_ok(((__int128_t{5421010LL} << 64) | __int128_t{0xdcc80cd2de0a1f00ULL})), dec_ok(10000000000000000LL), dec_ok(999999999999999999LL), dec_ok(((__int128_t{5421010LL} << 64) | __int128_t{0xdcc80cd2de0a1f00ULL})), dec_ovf(), dec_ovf()}},
    {"decimal -9999999999999999.99", {enc_decimal8(-999999999999999999LL, 2), enc_decimal16(-999999999999999999LL, 2)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(-10000000000000000LL), dec_ok(-999999999999999999LL), dec_ovf(), dec_ok(-10000000000000000LL), dec_ovf(), dec_ok(-999999999999999999LL), dec_ok((-((__int128_t{5421010LL} << 64) | __int128_t{0xdcc80cd2de0a1f00ULL}))), dec_ok(-10000000000000000LL), dec_ok(-999999999999999999LL), dec_ok((-((__int128_t{5421010LL} << 64) | __int128_t{0xdcc80cd2de0a1f00ULL}))), dec_ovf(), dec_ovf()}},
    {"decimal 9999999999999999.995", {enc_decimal16(((__int128_t{0LL} << 64) | __int128_t{0x8ac7230489e7fffbULL}), 3)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(10000000000000000LL), dec_ovf(), dec_ovf(), dec_ok(10000000000000000LL), dec_ovf(), dec_ok(1000000000000000000LL), dec_ok(((__int128_t{5421010LL} << 64) | __int128_t{0xdcc80cd2e1050f80ULL})), dec_ok(10000000000000000LL), dec_ok(1000000000000000000LL), dec_ok(((__int128_t{5421010LL} << 64) | __int128_t{0xdcc80cd2e1050f80ULL})), dec_ovf(), dec_ovf()}},
    {"decimal 10000000000000000.00", {enc_decimal16(1000000000000000000LL, 2)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(10000000000000000LL), dec_ovf(), dec_ovf(), dec_ok(10000000000000000LL), dec_ovf(), dec_ok(1000000000000000000LL), dec_ok(((__int128_t{5421010LL} << 64) | __int128_t{0xdcc80cd2e4000000ULL})), dec_ok(10000000000000000LL), dec_ok(1000000000000000000LL), dec_ok(((__int128_t{5421010LL} << 64) | __int128_t{0xdcc80cd2e4000000ULL})), dec_ovf(), dec_ovf()}},
    {"decimal 999999999999999999.5", {enc_decimal16(((__int128_t{0LL} << 64) | __int128_t{0x8ac7230489e7fffbULL}), 1)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(1000000000000000000LL), dec_ovf(), dec_ok(((__int128_t{5LL} << 64) | __int128_t{0x6bc75e2d630fffceULL})), dec_ok(((__int128_t{542101086LL} << 64) | __int128_t{0x3e25025fe5fa0e00ULL})), dec_ok(1000000000000000000LL), dec_ok(((__int128_t{5LL} << 64) | __int128_t{0x6bc75e2d630fffceULL})), dec_ok(((__int128_t{542101086LL} << 64) | __int128_t{0x3e25025fe5fa0e00ULL})), dec_ovf(), dec_ovf()}},
    {"decimal -999999999999999999.5", {enc_decimal16((-((__int128_t{0LL} << 64) | __int128_t{0x8ac7230489e7fffbULL})), 1)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(-1000000000000000000LL), dec_ovf(), dec_ok((-((__int128_t{5LL} << 64) | __int128_t{0x6bc75e2d630fffceULL}))), dec_ok((-((__int128_t{542101086LL} << 64) | __int128_t{0x3e25025fe5fa0e00ULL}))), dec_ok(-1000000000000000000LL), dec_ok((-((__int128_t{5LL} << 64) | __int128_t{0x6bc75e2d630fffceULL}))), dec_ok((-((__int128_t{542101086LL} << 64) | __int128_t{0x3e25025fe5fa0e00ULL}))), dec_ovf(), dec_ovf()}},
    {"decimal 999999999999999999.4", {enc_decimal16(((__int128_t{0LL} << 64) | __int128_t{0x8ac7230489e7fffaULL}), 1)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(999999999999999999LL), dec_ovf(), dec_ovf(), dec_ok(999999999999999999LL), dec_ovf(), dec_ok(((__int128_t{5LL} << 64) | __int128_t{0x6bc75e2d630fffc4ULL})), dec_ok(((__int128_t{542101086LL} << 64) | __int128_t{0x3e25025faa5f4400ULL})), dec_ok(999999999999999999LL), dec_ok(((__int128_t{5LL} << 64) | __int128_t{0x6bc75e2d630fffc4ULL})), dec_ok(((__int128_t{542101086LL} << 64) | __int128_t{0x3e25025faa5f4400ULL})), dec_ovf(), dec_ovf()}},
    {"decimal 0.9999999999999999995", {enc_decimal16(((__int128_t{0LL} << 64) | __int128_t{0x8ac7230489e7fffbULL}), 19)}, false,
     {dec_ok(1), dec_ovf(), dec_ok(10), dec_ok(100), dec_ok(1), dec_ok(100), dec_ovf(), dec_ok(1), dec_ok(100000), dec_ok(1), dec_ok(100), dec_ovf(), dec_ok(1), dec_ok(10000), dec_ok(100), dec_ok(10000000000LL), dec_ok(1), dec_ok(100), dec_ok(10000000000LL), dec_ok(((__int128_t{542101086242752216LL} << 64) | __int128_t{0xbb90a51dbb0c0000ULL})), dec_ok(((__int128_t{5421010862427522167LL} << 64) | __int128_t{0x53a673294e780000ULL}))}},
    {"decimal 999999999999999999.49999", {enc_decimal16(((__int128_t{5421LL} << 64) | __int128_t{0x2c7e14af67f3cafULL}), 5)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(999999999999999999LL), dec_ovf(), dec_ovf(), dec_ok(999999999999999999LL), dec_ovf(), dec_ok(((__int128_t{5LL} << 64) | __int128_t{0x6bc75e2d630fffceULL})), dec_ok(((__int128_t{542101086LL} << 64) | __int128_t{0x3e25025fe5f88760ULL})), dec_ok(999999999999999999LL), dec_ok(((__int128_t{5LL} << 64) | __int128_t{0x6bc75e2d630fffceULL})), dec_ok(((__int128_t{542101086LL} << 64) | __int128_t{0x3e25025fe5f88760ULL})), dec_ovf(), dec_ovf()}},
    {"decimal 1000000000000000000", {enc_decimal16(1000000000000000000LL, 0)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(1000000000000000000LL), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(1000000000000000000LL), dec_ok(((__int128_t{5LL} << 64) | __int128_t{0x6bc75e2d63100000ULL})), dec_ok(((__int128_t{542101086LL} << 64) | __int128_t{0x3e25026110000000ULL})), dec_ovf(), dec_ovf()}},
    {"decimal 9223372036854775807", {enc_decimal16(9223372036854775807LL, 0)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(9223372036854775807LL), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(9223372036854775807LL), dec_ok(((__int128_t{49LL} << 64) | __int128_t{0xffffffffffffff9cULL})), dec_ok(((__int128_t{4999999999LL} << 64) | __int128_t{0xfffffffdabf41c00ULL})), dec_ovf(), dec_ovf()}},
    {"decimal 9223372036854775808", {enc_decimal16(((__int128_t{0LL} << 64) | __int128_t{0x8000000000000000ULL}), 0)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(((__int128_t{0LL} << 64) | __int128_t{0x8000000000000000ULL})), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(((__int128_t{0LL} << 64) | __int128_t{0x8000000000000000ULL})), dec_ok(((__int128_t{50LL} << 64) | __int128_t{0x0ULL})), dec_ok(((__int128_t{5000000000LL} << 64) | __int128_t{0x0ULL})), dec_ovf(), dec_ovf()}},
    {"decimal -9223372036854775808", {enc_decimal16(__int128_t{std::numeric_limits<int64_t>::min()}, 0)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(__int128_t{std::numeric_limits<int64_t>::min()}), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(__int128_t{std::numeric_limits<int64_t>::min()}), dec_ok((-((__int128_t{50LL} << 64) | __int128_t{0x0ULL}))), dec_ok((-((__int128_t{5000000000LL} << 64) | __int128_t{0x0ULL}))), dec_ovf(), dec_ovf()}},
    {"decimal -9223372036854775809", {enc_decimal16((-((__int128_t{0LL} << 64) | __int128_t{0x8000000000000001ULL})), 0)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok((-((__int128_t{0LL} << 64) | __int128_t{0x8000000000000001ULL}))), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok((-((__int128_t{0LL} << 64) | __int128_t{0x8000000000000001ULL}))), dec_ok((-((__int128_t{50LL} << 64) | __int128_t{0x64ULL}))), dec_ok((-((__int128_t{5000000000LL} << 64) | __int128_t{0x2540be400ULL}))), dec_ovf(), dec_ovf()}},
    {"decimal 0.6000000000000000001", {enc_decimal16(6000000000000000001LL, 19)}, false,
     {dec_ok(1), dec_ok(6), dec_ok(6), dec_ok(60), dec_ok(1), dec_ok(60), dec_ok(600000000), dec_ok(1), dec_ok(60000), dec_ok(1), dec_ok(60), dec_ok(600000000000000000LL), dec_ok(1), dec_ok(6000), dec_ok(60), dec_ok(6000000000LL), dec_ok(1), dec_ok(60), dec_ok(6000000000LL), dec_ok(((__int128_t{325260651745651330LL} << 64) | __int128_t{0x41a67113a7640000ULL})), dec_ok(((__int128_t{3252606517456513302LL} << 64) | __int128_t{0x90806ac489e80000ULL}))}},
    {"decimal -0.6000000000000000001", {enc_decimal16(-6000000000000000001LL, 19)}, false,
     {dec_ok(-1), dec_ok(-6), dec_ok(-6), dec_ok(-60), dec_ok(-1), dec_ok(-60), dec_ok(-600000000), dec_ok(-1), dec_ok(-60000), dec_ok(-1), dec_ok(-60), dec_ok(-600000000000000000LL), dec_ok(-1), dec_ok(-6000), dec_ok(-60), dec_ok(-6000000000LL), dec_ok(-1), dec_ok(-60), dec_ok(-6000000000LL), dec_ok((-((__int128_t{325260651745651330LL} << 64) | __int128_t{0x41a67113a7640000ULL}))), dec_ok((-((__int128_t{3252606517456513302LL} << 64) | __int128_t{0x90806ac489e80000ULL})))}},
    {"decimal 0.4000000000000000001", {enc_decimal16(4000000000000000001LL, 19)}, false,
     {dec_ok(0), dec_ok(4), dec_ok(4), dec_ok(40), dec_ok(0), dec_ok(40), dec_ok(400000000), dec_ok(0), dec_ok(40000), dec_ok(0), dec_ok(40), dec_ok(400000000000000000LL), dec_ok(0), dec_ok(4000), dec_ok(40), dec_ok(4000000000LL), dec_ok(0), dec_ok(40), dec_ok(4000000000LL), dec_ok(((__int128_t{216840434497100886LL} << 64) | __int128_t{0xdb0f32f3a7640000ULL})), dec_ok(((__int128_t{2168404344971008868LL} << 64) | __int128_t{0x8e97fd8489e80000ULL}))}},
    {"decimal 0.5000000000000000000001", {enc_decimal16(((__int128_t{271LL} << 64) | __int128_t{0xcf064dd59200001ULL}), 22)}, false,
     {dec_ok(1), dec_ok(5), dec_ok(5), dec_ok(50), dec_ok(1), dec_ok(50), dec_ok(500000000), dec_ok(1), dec_ok(50000), dec_ok(1), dec_ok(50), dec_ok(500000000000000000LL), dec_ok(1), dec_ok(5000), dec_ok(50), dec_ok(5000000000LL), dec_ok(1), dec_ok(50), dec_ok(5000000000LL), dec_ok(((__int128_t{271050543121376108LL} << 64) | __int128_t{0x807da8cea4c68000ULL})), dec_ok(((__int128_t{2710505431213761085LL} << 64) | __int128_t{0x4e898126fc10000ULL}))}},
    {"decimal 0.0000000000000000000005", {enc_decimal16(5, 22)}, false,
     {dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(5000000000000000LL), dec_ok(50000000000000000LL)}},
    {"decimal 99999999999999999999999999999999999999", {enc_decimal16(((__int128_t{5421010862427522170LL} << 64) | __int128_t{0x98a223fffffffffULL}), 0)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(((__int128_t{5421010862427522170LL} << 64) | __int128_t{0x98a223fffffffffULL})), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf()}},
    {"decimal -99999999999999999999999999999999999999", {enc_decimal16((-((__int128_t{5421010862427522170LL} << 64) | __int128_t{0x98a223fffffffffULL})), 0)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok((-((__int128_t{5421010862427522170LL} << 64) | __int128_t{0x98a223fffffffffULL}))), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf()}},
    {"decimal 0.99999999999999999999999999999999999999", {enc_decimal16(((__int128_t{5421010862427522170LL} << 64) | __int128_t{0x98a223fffffffffULL}), 38)}, false,
     {dec_ok(1), dec_ovf(), dec_ok(10), dec_ok(100), dec_ok(1), dec_ok(100), dec_ovf(), dec_ok(1), dec_ok(100000), dec_ok(1), dec_ok(100), dec_ovf(), dec_ok(1), dec_ok(10000), dec_ok(100), dec_ok(10000000000LL), dec_ok(1), dec_ok(100), dec_ok(10000000000LL), dec_ok(((__int128_t{542101086242752217LL} << 64) | __int128_t{0xf436a000000000ULL})), dec_ok(((__int128_t{5421010862427522170LL} << 64) | __int128_t{0x98a223fffffffffULL}))}},
    {"decimal -0.99999999999999999999999999999999999999", {enc_decimal16((-((__int128_t{5421010862427522170LL} << 64) | __int128_t{0x98a223fffffffffULL})), 38)}, false,
     {dec_ok(-1), dec_ovf(), dec_ok(-10), dec_ok(-100), dec_ok(-1), dec_ok(-100), dec_ovf(), dec_ok(-1), dec_ok(-100000), dec_ok(-1), dec_ok(-100), dec_ovf(), dec_ok(-1), dec_ok(-10000), dec_ok(-100), dec_ok(-10000000000LL), dec_ok(-1), dec_ok(-100), dec_ok(-10000000000LL), dec_ok((-((__int128_t{542101086242752217LL} << 64) | __int128_t{0xf436a000000000ULL}))), dec_ok((-((__int128_t{5421010862427522170LL} << 64) | __int128_t{0x98a223fffffffffULL})))}},
    {"decimal 9.9999999999999999999999999999999999999", {enc_decimal16(((__int128_t{5421010862427522170LL} << 64) | __int128_t{0x98a223fffffffffULL}), 37)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(1000), dec_ok(10), dec_ok(1000), dec_ovf(), dec_ok(10), dec_ok(1000000), dec_ok(10), dec_ok(1000), dec_ovf(), dec_ok(10), dec_ok(100000), dec_ok(1000), dec_ok(100000000000LL), dec_ok(10), dec_ok(1000), dec_ok(100000000000LL), dec_ok(((__int128_t{5421010862427522170LL} << 64) | __int128_t{0x98a223fffffffffULL})), dec_ovf()}},
    {"decimal -9.9999999999999999999999999999999999999", {enc_decimal16((-((__int128_t{5421010862427522170LL} << 64) | __int128_t{0x98a223fffffffffULL})), 37)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(-1000), dec_ok(-10), dec_ok(-1000), dec_ovf(), dec_ok(-10), dec_ok(-1000000), dec_ok(-10), dec_ok(-1000), dec_ovf(), dec_ok(-10), dec_ok(-100000), dec_ok(-1000), dec_ok(-100000000000LL), dec_ok(-10), dec_ok(-1000), dec_ok(-100000000000LL), dec_ok((-((__int128_t{5421010862427522170LL} << 64) | __int128_t{0x98a223fffffffffULL}))), dec_ovf()}},
    {"decimal 0.00000000000000000000000000000000000001", {enc_decimal16(1, 38)}, false,
     {dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(1)}},
    {"decimal -0.00000000000000000000000000000000000001", {enc_decimal16(-1, 38)}, false,
     {dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(-1)}},
    {"decimal 0.00000000000000000000000000000000000005", {enc_decimal16(5, 38)}, false,
     {dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(1), dec_ok(5)}},
    {"decimal -0.00000000000000000000000000000000000005", {enc_decimal16(-5, 38)}, false,
     {dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(-1), dec_ok(-5)}},
    {"decimal 0.00000000000000000000000000000000000015", {enc_decimal16(15, 38)}, false,
     {dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(2), dec_ok(15)}},
    {"decimal -0.00000000000000000000000000000000000015", {enc_decimal16(-15, 38)}, false,
     {dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(-2), dec_ok(-15)}},
    {"decimal 0.00000000000000000000000000000000000045", {enc_decimal16(45, 38)}, false,
     {dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(5), dec_ok(45)}},
    {"decimal 10000000000000000000000000000000000000", {enc_decimal16(((__int128_t{542101086242752217LL} << 64) | __int128_t{0xf436a000000000ULL}), 0)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(((__int128_t{542101086242752217LL} << 64) | __int128_t{0xf436a000000000ULL})), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf()}},
    {"decimal -10000000000000000000000000000000000000", {enc_decimal16((-((__int128_t{542101086242752217LL} << 64) | __int128_t{0xf436a000000000ULL})), 0)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok((-((__int128_t{542101086242752217LL} << 64) | __int128_t{0xf436a000000000ULL}))), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf()}},
    {"decimal 9999999999999999999999999999999999999.5", {enc_decimal16(((__int128_t{5421010862427522170LL} << 64) | __int128_t{0x98a223ffffffffbULL}), 1)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(((__int128_t{542101086242752217LL} << 64) | __int128_t{0xf436a000000000ULL})), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf()}},
    {"decimal -9999999999999999999999999999999999999.5", {enc_decimal16((-((__int128_t{5421010862427522170LL} << 64) | __int128_t{0x98a223ffffffffbULL})), 1)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok((-((__int128_t{542101086242752217LL} << 64) | __int128_t{0xf436a000000000ULL}))), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf()}},
    {"decimal 9999999999999999999999999999999999999.4", {enc_decimal16(((__int128_t{5421010862427522170LL} << 64) | __int128_t{0x98a223ffffffffaULL}), 1)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(((__int128_t{542101086242752217LL} << 64) | __int128_t{0xf4369fffffffffULL})), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf()}},
    {"decimal 9999999999999999999999999999.9999999995", {enc_decimal16(((__int128_t{5421010862427522170LL} << 64) | __int128_t{0x98a223ffffffffbULL}), 10)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(((__int128_t{542101086LL} << 64) | __int128_t{0x3e25026110000000ULL})), dec_ok(((__int128_t{54210108624LL} << 64) | __int128_t{0x4674edea40000000ULL})), dec_ok(((__int128_t{5421010862427522170LL} << 64) | __int128_t{0x98a223ffffffffbULL})), dec_ovf(), dec_ovf()}},
    {"decimal 12345678901234567890.123456789012345678", {enc_decimal16(((__int128_t{669260594276348691LL} << 64) | __int128_t{0xc4499050de38f34eULL}), 18)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(((__int128_t{0LL} << 64) | __int128_t{0xab54a98ceb1f0ad2ULL})), dec_ok(((__int128_t{66LL} << 64) | __int128_t{0xed123b0bd8203a14ULL})), dec_ok(((__int128_t{6692605942LL} << 64) | __int128_t{0xc373e0ee4e3f0ad2ULL})), dec_ovf(), dec_ovf()}},
    {"decimal -12345678901234567890.123456789012345678", {enc_decimal16((-((__int128_t{669260594276348691LL} << 64) | __int128_t{0xc4499050de38f34eULL})), 18)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok((-((__int128_t{0LL} << 64) | __int128_t{0xab54a98ceb1f0ad2ULL}))), dec_ok((-((__int128_t{66LL} << 64) | __int128_t{0xed123b0bd8203a14ULL}))), dec_ok((-((__int128_t{6692605942LL} << 64) | __int128_t{0xc373e0ee4e3f0ad2ULL}))), dec_ovf(), dec_ovf()}},
    {"decimal 1234567890123456789012345678.9012345678", {enc_decimal16(((__int128_t{669260594276348691LL} << 64) | __int128_t{0xc4499050de38f34eULL}), 10)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(((__int128_t{66926059LL} << 64) | __int128_t{0x6d797a91be38f34fULL})), dec_ok(((__int128_t{6692605942LL} << 64) | __int128_t{0xc373e0ee4e3f0ad2ULL})), dec_ok(((__int128_t{669260594276348691LL} << 64) | __int128_t{0xc4499050de38f34eULL})), dec_ovf(), dec_ovf()}},
    {"decimal 0.12345678901234567890123456789012345678", {enc_decimal16(((__int128_t{669260594276348691LL} << 64) | __int128_t{0xc4499050de38f34eULL}), 38)}, false,
     {dec_ok(0), dec_ok(1), dec_ok(1), dec_ok(12), dec_ok(0), dec_ok(12), dec_ok(123456789), dec_ok(0), dec_ok(12346), dec_ok(0), dec_ok(12), dec_ok(123456789012345679LL), dec_ok(0), dec_ok(1235), dec_ok(12), dec_ok(1234567890), dec_ok(0), dec_ok(12), dec_ok(1234567890), dec_ok(((__int128_t{66926059427634869LL} << 64) | __int128_t{0x2d3a8e6e7c9f4b88ULL})), dec_ok(((__int128_t{669260594276348691LL} << 64) | __int128_t{0xc4499050de38f34eULL}))}},
    {"decimal 99999999999999999999.995", {enc_decimal16(((__int128_t{5421LL} << 64) | __int128_t{0x2c7e14af67ffffbULL}), 3)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(((__int128_t{5LL} << 64) | __int128_t{0x6bc75e2d63100000ULL})), dec_ok(((__int128_t{542LL} << 64) | __int128_t{0x19e0c9bab2400000ULL})), dec_ok(((__int128_t{54210108624LL} << 64) | __int128_t{0x4674edea3d050f80ULL})), dec_ovf(), dec_ovf()}},
    {"decimal 99999999999999999999.994", {enc_decimal16(((__int128_t{5421LL} << 64) | __int128_t{0x2c7e14af67ffffaULL}), 3)}, false,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(((__int128_t{5LL} << 64) | __int128_t{0x6bc75e2d63100000ULL})), dec_ok(((__int128_t{542LL} << 64) | __int128_t{0x19e0c9bab23fffffULL})), dec_ok(((__int128_t{54210108624LL} << 64) | __int128_t{0x4674edea3c6c7900ULL})), dec_ovf(), dec_ovf()}},
    {"decimal 1.00000000000000000000000000000000000", {enc_decimal16(((__int128_t{5421010862427522LL} << 64) | __int128_t{0x2b878fe800000000ULL}), 35)}, false,
     {dec_ok(1), dec_ovf(), dec_ok(10), dec_ok(100), dec_ok(1), dec_ok(100), dec_ovf(), dec_ok(1), dec_ok(100000), dec_ok(1), dec_ok(100), dec_ovf(), dec_ok(1), dec_ok(10000), dec_ok(100), dec_ok(10000000000LL), dec_ok(1), dec_ok(100), dec_ok(10000000000LL), dec_ok(((__int128_t{542101086242752217LL} << 64) | __int128_t{0xf436a000000000ULL})), dec_ovf()}},
    {"decimal 0.0000000005", {enc_decimal8(5LL, 10), enc_decimal16(5, 10)}, false,
     {dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(1), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(500000000), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(5), dec_ok(0), dec_ok(0), dec_ok(5), dec_ok(((__int128_t{271050543LL} << 64) | __int128_t{0x1f12813088000000ULL})), dec_ok(((__int128_t{2710505431LL} << 64) | __int128_t{0x36b90be550000000ULL}))}},
    {"decimal 0.000000005", {enc_decimal4(5, 9), enc_decimal8(5LL, 9), enc_decimal16(5, 9)}, false,
     {dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(5), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(5000000000LL), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(50), dec_ok(0), dec_ok(0), dec_ok(50), dec_ok(((__int128_t{2710505431LL} << 64) | __int128_t{0x36b90be550000000ULL})), dec_ok(((__int128_t{27105054312LL} << 64) | __int128_t{0x233a76f520000000ULL}))}},
    {"decimal -0.000000005", {enc_decimal4(-5, 9), enc_decimal8(-5LL, 9), enc_decimal16(-5, 9)}, false,
     {dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(-5), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(-5000000000LL), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(-50), dec_ok(0), dec_ok(0), dec_ok(-50), dec_ok((-((__int128_t{2710505431LL} << 64) | __int128_t{0x36b90be550000000ULL}))), dec_ok((-((__int128_t{27105054312LL} << 64) | __int128_t{0x233a76f520000000ULL})))}},
    {"long 0", {enc_int8(0), enc_int64(0LL)}, true,
     {dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0)}, src_long},
    {"long 1", {enc_int8(1), enc_int64(1LL)}, true,
     {dec_ok(1), dec_ovf(), dec_ok(10), dec_ok(100), dec_ok(1), dec_ok(100), dec_ovf(), dec_ok(1), dec_ok(100000), dec_ok(1), dec_ok(100), dec_ovf(), dec_ok(1), dec_ok(10000), dec_ok(100), dec_ok(10000000000LL), dec_ok(1), dec_ok(100), dec_ok(10000000000LL), dec_ok(((__int128_t{542101086242752217LL} << 64) | __int128_t{0xf436a000000000ULL})), dec_ovf()}, src_long},
    {"long -1", {enc_int8(-1), enc_int64(-1LL)}, true,
     {dec_ok(-1), dec_ovf(), dec_ok(-10), dec_ok(-100), dec_ok(-1), dec_ok(-100), dec_ovf(), dec_ok(-1), dec_ok(-100000), dec_ok(-1), dec_ok(-100), dec_ovf(), dec_ok(-1), dec_ok(-10000), dec_ok(-100), dec_ok(-10000000000LL), dec_ok(-1), dec_ok(-100), dec_ok(-10000000000LL), dec_ok((-((__int128_t{542101086242752217LL} << 64) | __int128_t{0xf436a000000000ULL}))), dec_ovf()}, src_long},
    {"long 5", {enc_int8(5), enc_int64(5LL)}, true,
     {dec_ok(5), dec_ovf(), dec_ok(50), dec_ok(500), dec_ok(5), dec_ok(500), dec_ovf(), dec_ok(5), dec_ok(500000), dec_ok(5), dec_ok(500), dec_ovf(), dec_ok(5), dec_ok(50000), dec_ok(500), dec_ok(50000000000LL), dec_ok(5), dec_ok(500), dec_ok(50000000000LL), dec_ok(((__int128_t{2710505431213761085LL} << 64) | __int128_t{0x4c5112000000000ULL})), dec_ovf()}, src_long},
    {"long 9", {enc_int8(9), enc_int64(9LL)}, true,
     {dec_ok(9), dec_ovf(), dec_ok(90), dec_ok(900), dec_ok(9), dec_ok(900), dec_ovf(), dec_ok(9), dec_ok(900000), dec_ok(9), dec_ok(900), dec_ovf(), dec_ok(9), dec_ok(90000), dec_ok(900), dec_ok(90000000000LL), dec_ok(9), dec_ok(900), dec_ok(90000000000LL), dec_ok(((__int128_t{4878909776184769953LL} << 64) | __int128_t{0x895eba000000000ULL})), dec_ovf()}, src_long},
    {"long 10", {enc_int8(10), enc_int64(10LL)}, true,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(1000), dec_ok(10), dec_ok(1000), dec_ovf(), dec_ok(10), dec_ok(1000000), dec_ok(10), dec_ok(1000), dec_ovf(), dec_ok(10), dec_ok(100000), dec_ok(1000), dec_ok(100000000000LL), dec_ok(10), dec_ok(1000), dec_ok(100000000000LL), dec_ovf(), dec_ovf()}, src_long},
    {"long -10", {enc_int8(-10), enc_int64(-10LL)}, true,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(-1000), dec_ok(-10), dec_ok(-1000), dec_ovf(), dec_ok(-10), dec_ok(-1000000), dec_ok(-10), dec_ok(-1000), dec_ovf(), dec_ok(-10), dec_ok(-100000), dec_ok(-1000), dec_ok(-100000000000LL), dec_ok(-10), dec_ok(-1000), dec_ok(-100000000000LL), dec_ovf(), dec_ovf()}, src_long},
    {"long 99", {enc_int8(99), enc_int64(99LL)}, true,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(9900), dec_ok(99), dec_ok(9900), dec_ovf(), dec_ok(99), dec_ok(9900000), dec_ok(99), dec_ok(9900), dec_ovf(), dec_ok(99), dec_ok(990000), dec_ok(9900), dec_ok(990000000000LL), dec_ok(99), dec_ok(9900), dec_ok(990000000000LL), dec_ovf(), dec_ovf()}, src_long},
    {"long 100", {enc_int8(100), enc_int64(100LL)}, true,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(10000), dec_ok(100), dec_ok(10000), dec_ovf(), dec_ok(100), dec_ok(10000000), dec_ok(100), dec_ok(10000), dec_ovf(), dec_ok(100), dec_ok(1000000), dec_ok(10000), dec_ok(1000000000000LL), dec_ok(100), dec_ok(10000), dec_ok(1000000000000LL), dec_ovf(), dec_ovf()}, src_long},
    {"long 127", {enc_int8(127), enc_int64(127LL)}, true,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(12700), dec_ok(127), dec_ok(12700), dec_ovf(), dec_ok(127), dec_ok(12700000), dec_ok(127), dec_ok(12700), dec_ovf(), dec_ok(127), dec_ok(1270000), dec_ok(12700), dec_ok(1270000000000LL), dec_ok(127), dec_ok(12700), dec_ok(1270000000000LL), dec_ovf(), dec_ovf()}, src_long},
    {"long -128", {enc_int8(-128), enc_int64(-128LL)}, true,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(-12800), dec_ok(-128), dec_ok(-12800), dec_ovf(), dec_ok(-128), dec_ok(-12800000), dec_ok(-128), dec_ok(-12800), dec_ovf(), dec_ok(-128), dec_ok(-1280000), dec_ok(-12800), dec_ok(-1280000000000LL), dec_ok(-128), dec_ok(-12800), dec_ok(-1280000000000LL), dec_ovf(), dec_ovf()}, src_long},
    {"long 999999999", {enc_int32(999999999), enc_int64(999999999LL)}, true,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(999999999), dec_ovf(), dec_ovf(), dec_ok(999999999), dec_ovf(), dec_ok(999999999), dec_ok(99999999900LL), dec_ovf(), dec_ok(999999999), dec_ok(9999999990000LL), dec_ok(99999999900LL), dec_ok(((__int128_t{0LL} << 64) | __int128_t{0x8ac7230235dc1c00ULL})), dec_ok(999999999), dec_ok(99999999900LL), dec_ok(((__int128_t{0LL} << 64) | __int128_t{0x8ac7230235dc1c00ULL})), dec_ovf(), dec_ovf()}, src_long},
    {"long 1000000000", {enc_int32(1000000000), enc_int64(1000000000LL)}, true,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(1000000000), dec_ovf(), dec_ok(1000000000), dec_ok(100000000000LL), dec_ovf(), dec_ok(1000000000), dec_ok(10000000000000LL), dec_ok(100000000000LL), dec_ok(((__int128_t{0LL} << 64) | __int128_t{0x8ac7230489e80000ULL})), dec_ok(1000000000), dec_ok(100000000000LL), dec_ok(((__int128_t{0LL} << 64) | __int128_t{0x8ac7230489e80000ULL})), dec_ovf(), dec_ovf()}, src_long},
    {"long -1000000000", {enc_int32(-1000000000), enc_int64(-1000000000LL)}, true,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(-1000000000), dec_ovf(), dec_ok(-1000000000), dec_ok(-100000000000LL), dec_ovf(), dec_ok(-1000000000), dec_ok(-10000000000000LL), dec_ok(-100000000000LL), dec_ok((-((__int128_t{0LL} << 64) | __int128_t{0x8ac7230489e80000ULL}))), dec_ok(-1000000000), dec_ok(-100000000000LL), dec_ok((-((__int128_t{0LL} << 64) | __int128_t{0x8ac7230489e80000ULL}))), dec_ovf(), dec_ovf()}, src_long},
    {"long 2147483647", {enc_int32(2147483647), enc_int64(2147483647LL)}, true,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(2147483647), dec_ovf(), dec_ok(2147483647), dec_ok(214748364700LL), dec_ovf(), dec_ok(2147483647), dec_ok(21474836470000LL), dec_ok(214748364700LL), dec_ok(((__int128_t{1LL} << 64) | __int128_t{0x2a05f1fdabf41c00ULL})), dec_ok(2147483647), dec_ok(214748364700LL), dec_ok(((__int128_t{1LL} << 64) | __int128_t{0x2a05f1fdabf41c00ULL})), dec_ovf(), dec_ovf()}, src_long},
    {"long -2147483648", {enc_int32(-2147483648), enc_int64(-2147483648LL)}, true,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(-2147483648), dec_ovf(), dec_ok(-2147483648), dec_ok(-214748364800LL), dec_ovf(), dec_ok(-2147483648), dec_ok(-21474836480000LL), dec_ok(-214748364800LL), dec_ok((-((__int128_t{1LL} << 64) | __int128_t{0x2a05f20000000000ULL}))), dec_ok(-2147483648), dec_ok(-214748364800LL), dec_ok((-((__int128_t{1LL} << 64) | __int128_t{0x2a05f20000000000ULL}))), dec_ovf(), dec_ovf()}, src_long},
    {"long 999999999999999999", {enc_int64(999999999999999999LL)}, true,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(999999999999999999LL), dec_ovf(), dec_ovf(), dec_ok(999999999999999999LL), dec_ovf(), dec_ok(((__int128_t{5LL} << 64) | __int128_t{0x6bc75e2d630fff9cULL})), dec_ok(((__int128_t{542101086LL} << 64) | __int128_t{0x3e25025ebbf41c00ULL})), dec_ok(999999999999999999LL), dec_ok(((__int128_t{5LL} << 64) | __int128_t{0x6bc75e2d630fff9cULL})), dec_ok(((__int128_t{542101086LL} << 64) | __int128_t{0x3e25025ebbf41c00ULL})), dec_ovf(), dec_ovf()}, src_long},
    {"long 1000000000000000000", {enc_int64(1000000000000000000LL)}, true,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(1000000000000000000LL), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(1000000000000000000LL), dec_ok(((__int128_t{5LL} << 64) | __int128_t{0x6bc75e2d63100000ULL})), dec_ok(((__int128_t{542101086LL} << 64) | __int128_t{0x3e25026110000000ULL})), dec_ovf(), dec_ovf()}, src_long},
    {"long -1000000000000000000", {enc_int64(-1000000000000000000LL)}, true,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(-1000000000000000000LL), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(-1000000000000000000LL), dec_ok((-((__int128_t{5LL} << 64) | __int128_t{0x6bc75e2d63100000ULL}))), dec_ok((-((__int128_t{542101086LL} << 64) | __int128_t{0x3e25026110000000ULL}))), dec_ovf(), dec_ovf()}, src_long},
    {"long 9223372036854775807", {enc_int64(9223372036854775807LL)}, true,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(9223372036854775807LL), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(9223372036854775807LL), dec_ok(((__int128_t{49LL} << 64) | __int128_t{0xffffffffffffff9cULL})), dec_ok(((__int128_t{4999999999LL} << 64) | __int128_t{0xfffffffdabf41c00ULL})), dec_ovf(), dec_ovf()}, src_long},
    {"long -9223372036854775808", {enc_int64(std::numeric_limits<int64_t>::min())}, true,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(__int128_t{std::numeric_limits<int64_t>::min()}), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(__int128_t{std::numeric_limits<int64_t>::min()}), dec_ok((-((__int128_t{50LL} << 64) | __int128_t{0x0ULL}))), dec_ok((-((__int128_t{5000000000LL} << 64) | __int128_t{0x0ULL}))), dec_ovf(), dec_ovf()}, src_long},
    {"long -9223372036854775807", {enc_int64(-9223372036854775807LL)}, true,
     {dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(-9223372036854775807LL), dec_ovf(), dec_ovf(), dec_ovf(), dec_ok(-9223372036854775807LL), dec_ok((-((__int128_t{49LL} << 64) | __int128_t{0xffffffffffffff9cULL}))), dec_ok((-((__int128_t{4999999999LL} << 64) | __int128_t{0xfffffffdabf41c00ULL}))), dec_ovf(), dec_ovf()}, src_long},
    {"boolean true", {enc_bool(true)}, true,
     {dec_ok(1), dec_ovf(), dec_ok(10), dec_ok(100), dec_ok(1), dec_ok(100), dec_ovf(), dec_ok(1), dec_ok(100000), dec_ok(1), dec_ok(100), dec_ovf(), dec_ok(1), dec_ok(10000), dec_ok(100), dec_ok(10000000000LL), dec_ok(1), dec_ok(100), dec_ok(10000000000LL), dec_ok(((__int128_t{542101086242752217LL} << 64) | __int128_t{0xf436a000000000ULL})), dec_ovf()}, src_boolean},
    {"boolean false", {enc_bool(false)}, true,
     {dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0), dec_ok(0)}, src_boolean},
  };
  // clang-format on

  expect_spark_decimal_cases(cases, spark_decimal_targets);
}

TEST_F(SparkDecimalTest, OtherStoredTypesAndMalformedValues)
{
  using pt            = variant_primitive_type;
  using lt            = expns::variant_logical_type;
  auto const mismatch = [](lt type) {
    return std::pair{std::vector<decimal_cell>{dec_status(op_status::TYPE_MISMATCH)},
                     static_cast<uint8_t>(type)};
  };
  auto const malformed = std::vector<decimal_cell>{dec_status(op_status::MALFORMED_VARIANT)};
  auto const nines38   = [] {
    __int128_t v = 0;
    for (int i = 0; i < 38; ++i) {
      v = v * 10 + 9;
    }
    return v;
  }();
  constexpr auto int128_min = static_cast<__int128_t>(static_cast<unsigned __int128>(1) << 127);
  std::vector<uint8_t> const short_decimal4{make_variant_primitive(pt::DECIMAL4), 2, 0x01, 0x02};
  std::vector<uint8_t> const short_decimal16{make_variant_primitive(pt::DECIMAL16), 0, 1, 2, 3};
  std::vector<uint8_t> const short_long{make_variant_primitive(pt::INT64), 1, 2, 3};
  std::vector<uint8_t> const short_int8{make_variant_primitive(pt::INT8)};
  std::vector<uint8_t> const short_double{make_variant_primitive(pt::FLOAT64), 0, 0};
  auto const [double_cells, double_source] = mismatch(lt::DOUBLE_VALUE);
  auto const [float_cells, float_source]   = mismatch(lt::FLOAT_VALUE);
  auto const [string_cells, string_source] = mismatch(lt::STRING);
  auto const other = [&](std::string label, std::vector<std::vector<uint8_t>> encodings, lt type) {
    auto [cells, source] = mismatch(type);
    return decimal_case{std::move(label), std::move(encodings), false, cells, source};
  };
  std::vector<decimal_case> const cases{
    // Decimals Spark rejects when it reads them (VariantUtil.checkDecimal), and truncated ones
    {"decimal4 of 10 digits",
     {enc_decimal4(1'000'000'000, 0), enc_decimal4(-1'000'000'000, 3)},
     false,
     malformed},
    {"decimal4 of scale 10", {enc_decimal4(1, 10), enc_decimal4(0, 10)}, false, malformed},
    {"decimal8 of 19 digits",
     {enc_decimal8(1'000'000'000'000'000'000LL, 0),
      enc_decimal8(std::numeric_limits<int64_t>::min(), 2)},
     false,
     malformed},
    {"decimal8 of scale 19", {enc_decimal8(5, 19)}, false, malformed},
    {"decimal16 of 39 digits",
     {enc_decimal16(nines38 + 1, 0), enc_decimal16(-nines38 - 1, 38), enc_decimal16(int128_min, 0)},
     false,
     malformed},
    {"decimal16 of scale 39", {enc_decimal16(1, 39), enc_decimal16(0, 255)}, false, malformed},
    {"truncated decimal", {short_decimal4, short_decimal16}, false, malformed},
    // Values longer than their slot, which the walk already finds malformed
    {"truncated integer", {short_long, short_int8}, false, malformed},
    // Types that are not converted to decimals natively
    {"double",
     {enc_float64(1.5), enc_float64(-0.0), enc_float64(1e300)},
     false,
     double_cells,
     double_source},
    {"truncated double", {short_double}, false, malformed},
    {"float", {enc_float32(2.5f)}, false, float_cells, float_source},
    {"string",
     {enc_short_string("1.5"), enc_long_string("12345678901234567890")},
     false,
     string_cells,
     string_source},
    other("date", {enc_fixed(pt::DATE, 19000, 4)}, lt::DATE),
    other("timestamp", {enc_fixed(pt::TIMESTAMP_MICROS, 1, 8)}, lt::TIMESTAMP),
    other("timestamp_ntz", {enc_fixed(pt::TIMESTAMP_NTZ_MICROS, 1, 8)}, lt::TIMESTAMP_NTZ),
    other("time", {enc_fixed(pt::TIME_NTZ_MICROS, 1, 8)}, lt::TIME_NTZ),
    other("binary", {enc_binary(3)}, lt::BINARY),
    other("uuid", {enc_uuid()}, lt::UUID),
    other("object", {enc_object({{5, enc_decimal4(1, 0)}})}, lt::OBJECT),
    other("array", {enc_array({enc_decimal4(1, 0)})}, lt::ARRAY),
    {"unknown type id", {enc_primitive(25)}, false, malformed},
    {"variant null", {enc_null()}, false, {dec_status(op_status::VARIANT_NULL)}},
    // Decimals at the edge of what their width holds are read
    {"decimal4 extremes",
     {enc_decimal4(999'999'999, 9)},
     false,
     {dec_ok(1),
      dec_ovf(),
      dec_ok(10),
      dec_ok(100),
      dec_ok(1),
      dec_ok(100),
      dec_ok(999'999'999),
      dec_ok(1),
      dec_ok(100'000),
      dec_ok(1)}},
    {"decimal16 extremes",
     {enc_decimal16(-nines38, 38)},
     false,
     {dec_ok(-1),
      dec_ovf(),
      dec_ok(-10),
      dec_ok(-100),
      dec_ok(-1),
      dec_ok(-100),
      dec_ovf(),
      dec_ok(-1),
      dec_ok(-100'000),
      dec_ok(-1)}},
  };
  // The cells of the last two cases follow these targets
  expect_spark_decimal_cases(
    cases, {{1, 0}, {1, 1}, {2, 1}, {3, 2}, {9, 0}, {9, 2}, {9, 9}, {10, 0}, {10, 5}, {38, 0}});
}

namespace {

/**
 * @brief Host reference of Spark's `try_variant_get(v, '$', 'decimal(p, s)')` for a value the
 * native code converts, written apart from the device code: the digits are rounded half up from a
 * quotient and its remainder, and the result's digits are counted. Returns nullopt for a value
 * that keeps the status of the plain decimal decode.
 */
std::optional<std::pair<uint8_t, __int128_t>> reference_spark_decimal(
  std::vector<uint8_t> const& val, int precision, int scale, bool flagged)
{
  using kind = ref_source::kind;
  if (val.empty() || (val[0] & 3) != 0) { return std::nullopt; }
  int const type_id     = val[0] >> 2;
  bool const is_decimal = type_id >= 8 && type_id <= 10;
  bool const is_integer = type_id >= 3 && type_id <= 6;
  auto const src        = parse_ref_source(val);
  __int128_t unscaled   = 0;
  int source_scale      = 0;
  if (src.type == kind::MALFORMED) {
    if (is_decimal || (flagged && is_integer)) { return std::pair{REF_MALFORMED, __int128_t{0}}; }
    return std::nullopt;
  }
  if (src.type == kind::DECIMAL) {
    unscaled     = src.unscaled;
    source_scale = src.scale;
  } else if (flagged && src.type == kind::LONG) {
    unscaled = src.long_value;
  } else if (flagged && src.type == kind::BOOLEAN) {
    unscaled = src.boolean ? 1 : 0;
  } else {
    return std::nullopt;
  }
  auto const pow10 = [](int e) {
    unsigned __int128 v = 1;
    for (int i = 0; i < e; ++i) {
      v *= 10;
    }
    return v;
  };
  auto const mag = u128_magnitude(unscaled);
  unsigned __int128 result{};
  if (scale >= source_scale) {
    if (mag != 0 &&
        static_cast<int>(u128_digits(mag).size()) + (scale - source_scale) > precision) {
      return std::pair{REF_OVERFLOW, __int128_t{0}};
    }
    result = mag * pow10(scale - source_scale);
  } else {
    auto const divisor = pow10(source_scale - scale);
    result             = mag / divisor;
    if (2 * (mag % divisor) >= divisor) { ++result; }
    if (result != 0 && static_cast<int>(u128_digits(result).size()) > precision) {
      return std::pair{REF_OVERFLOW, __int128_t{0}};
    }
  }
  auto const value = static_cast<__int128_t>(result);
  return std::pair{REF_OK, unscaled < 0 ? -value : value};
}

struct spark_decimal_path {
  std::string path;
  int precision;
  int scale;
  bool flagged;
  bool wide;  // a DECIMAL128 output whatever the precision
};

/**
 * @brief Checks every Spark decimal path against the host reference: a row the walk does not
 * locate keeps the walk's status, a value the reference converts is its result, and every other
 * row has the status of the same path decoded without the Spark precision (the `cast_variant`
 * decimal decode). Rows still TYPE_MISMATCH carry their stored type. Also checks that an all-zero
 * precision list decodes as no list, and that the call without statuses gives the same columns.
 */
void expect_spark_decimal_matches_reference(cudf::column_view const& variant,
                                            std::vector<spark_decimal_path> const& specs)
{
  auto const stream = cudf::test::get_default_stream();
  std::vector<std::string_view> paths;
  std::vector<cudf::data_type> types;
  std::vector<bool> flags;
  std::vector<int32_t> precisions;
  for (auto const& s : specs) {
    paths.push_back(s.path);
    types.push_back(spark_decimal_type(s.precision, s.scale, s.wide));
    flags.push_back(s.flagged);
    precisions.push_back(s.precision);
  }
  std::vector<std::unique_ptr<cudf::column>> walk_statuses;
  std::vector<cudf::mutable_column_view> walk_views;
  for (std::size_t i = 0; i < paths.size(); ++i) {
    walk_statuses.push_back(cudf::make_numeric_column(cudf::data_type{cudf::type_id::UINT8},
                                                      variant.size(),
                                                      cudf::mask_state::UNALLOCATED,
                                                      stream));
    walk_views.push_back(walk_statuses.back()->mutable_view());
  }
  auto const raw = expns::get_variant_fields(variant, paths, walk_views, stream);

  expns::extract_variant_fields_options options;
  options.return_statuses = true;
  auto const plain = expns::extract_typed_variant_fields(variant, paths, types, options, stream);
  options.spark_decimal_precisions = std::vector<int32_t>(paths.size(), 0);
  auto const zeros = expns::extract_typed_variant_fields(variant, paths, types, options, stream);
  options.spark_decimal_precisions = precisions;
  options.spark_try_cast           = flags;
  options.return_source_types      = true;
  auto const got = expns::extract_typed_variant_fields(variant, paths, types, options, stream);
  options.return_statuses     = false;
  options.return_source_types = false;
  auto const bare = expns::extract_typed_variant_fields(variant, paths, types, options, stream);

  cudf::size_type total_converted = 0;
  for (std::size_t i = 0; i < specs.size(); ++i) {
    auto const& spec = specs[i];
    SCOPED_TRACE("path " + std::to_string(i) + ": " + spec.path + " as decimal(" +
                 std::to_string(spec.precision) + ", " + std::to_string(spec.scale) + ") in " +
                 cudf::type_to_name(types[i]) + (spec.flagged ? " (try)" : ""));
    auto const index  = static_cast<cudf::size_type>(i);
    auto const column = got.columns->get_column(index).view();
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(plain.columns->get_column(index),
                                   zeros.columns->get_column(index));
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*plain.statuses[i], *zeros.statuses[i]);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(bare.columns->get_column(index), column);
    EXPECT_EQ(bare.status_counts[i], got.status_counts[i]);

    auto const raw_list    = cudf::lists_column_view{raw->get_column(index).view()};
    auto const raw_offsets = cudf::test::to_host<cudf::size_type>(raw_list.offsets()).first;
    auto const raw_bytes   = cudf::test::to_host<uint8_t>(raw_list.child()).first;
    auto const walk        = cudf::test::to_host<uint8_t>(*walk_statuses[i]).first;
    auto const statuses    = cudf::test::to_host<uint8_t>(*got.statuses[i]).first;
    auto const plain_st    = cudf::test::to_host<uint8_t>(*plain.statuses[i]).first;
    auto const sources     = cudf::test::to_host<uint8_t>(*got.source_types[i]).first;
    auto const logical     = cudf::test::to_host<uint8_t>(
                           *expns::get_variant_type_id(raw->get_column(index).view(), stream))
                           .first;
    auto const values = decimal_unscaled(column);
    auto const mask =
      column.nullable() ? cudf::test::bitmask_to_host(column) : std::vector<cudf::bitmask_type>{};
    std::vector<cudf::size_type> mismatch_counts(expns::num_variant_logical_types, 0);
    cudf::size_type converted = 0;
    for (std::size_t row = 0; row < statuses.size(); ++row) {
      bool const is_valid = mask.empty() || cudf::bit_is_set(mask.data(), row);
      EXPECT_EQ(is_valid, statuses[row] == REF_OK) << "row " << row;
      std::optional<std::pair<uint8_t, __int128_t>> expected;
      if (walk[row] == REF_OK) {
        std::vector<uint8_t> const val(raw_bytes.begin() + raw_offsets[row],
                                       raw_bytes.begin() + raw_offsets[row + 1]);
        expected = reference_spark_decimal(val, spec.precision, spec.scale, spec.flagged);
      }
      if (expected.has_value()) {
        ++converted;
        EXPECT_EQ(int{statuses[row]}, int{expected->first}) << "row " << row;
        if (statuses[row] == REF_OK && expected->first == REF_OK) {
          EXPECT_EQ(i128_text(values[row]), i128_text(expected->second)) << "row " << row;
        }
      } else {
        EXPECT_EQ(int{statuses[row]}, int{plain_st[row]}) << "row " << row;
      }
      if (statuses[row] == REF_MISMATCH) {
        EXPECT_EQ(int{sources[row]}, int{logical[row]}) << "row " << row;
        ++mismatch_counts[logical[row]];
      } else {
        EXPECT_EQ(int{sources[row]}, int{expns::variant_no_source_type}) << "row " << row;
      }
    }
    EXPECT_EQ(std::vector<cudf::size_type>(got.source_type_counts[i].begin(),
                                           got.source_type_counts[i].end()),
              mismatch_counts);
    total_converted += converted;
  }
  EXPECT_GT(total_converted, 0);
}

// Random decimals weighted to what the Spark decimal decode decides: values whose dropped digits
// are exactly half (or just below or above) at random positions, values at and around a power of
// ten, at every width they fit (and one digit or scale past), plus every value of
// `random_try_cast_values`
std::vector<std::vector<uint8_t>> random_spark_decimal_values(std::size_t count, uint64_t seed)
{
  std::mt19937_64 gen{seed};
  auto const pow10 = [](int e) {
    __int128_t v = 1;
    for (int i = 0; i < e; ++i) {
      v *= 10;
    }
    return v;
  };
  auto const others = random_try_cast_values(count, seed + 1);
  // The narrowest width that holds the digits and scale, or a random wider one
  auto const encode = [&](__int128_t u, int scale) {
    int const digits = static_cast<int>(u128_digits(u128_magnitude(u)).size());
    int width        = digits <= 9 && scale <= 9 ? 0 : (digits <= 18 && scale <= 18 ? 1 : 2);
    if (width < 2 && gen() % 3 == 0) { width += 1 + static_cast<int>(gen() % (2 - width)); }
    if (width == 0) { return enc_decimal4(static_cast<int32_t>(u), static_cast<uint8_t>(scale)); }
    if (width == 1) { return enc_decimal8(static_cast<int64_t>(u), static_cast<uint8_t>(scale)); }
    return enc_decimal16(u, static_cast<uint8_t>(scale));
  };
  std::vector<std::vector<uint8_t>> out;
  for (std::size_t i = 0; i < count; ++i) {
    switch (gen() % 4) {
      case 0: {
        // A prefix, then a dropped part of `drop` digits that is half, or half +- 1
        int const scale   = 1 + static_cast<int>(gen() % 38);
        int const drop    = 1 + static_cast<int>(gen() % static_cast<uint64_t>(scale));
        int const max_pre = 38 - drop;
        int const pre     = static_cast<int>(gen() % static_cast<uint64_t>(max_pre + 1));
        __int128_t prefix = 0;
        for (int d = 0; d < pre; ++d) {
          prefix = prefix * 10 + static_cast<int>(gen() % 10);
        }
        auto const half = 5 * pow10(drop - 1);
        auto const off  = drop > 1 ? static_cast<__int128_t>(static_cast<int>(gen() % 3) - 1) : 0;
        __int128_t u    = prefix * pow10(drop) + half + off;
        if (gen() % 2 == 0) { u = -u; }
        out.push_back(encode(u, scale));
        break;
      }
      case 1: {
        // 10^k - 1, 10^k, 10^k - half a unit of a lower digit, ...
        int const k     = 1 + static_cast<int>(gen() % 38);
        int const scale = static_cast<int>(gen() % 39);
        __int128_t u    = pow10(k);
        switch (gen() % 4) {
          case 0: u -= 1; break;
          case 1: break;
          case 2: u -= 5 * pow10(static_cast<int>(gen() % static_cast<uint64_t>(k))); break;
          default: u -= pow10(static_cast<int>(gen() % static_cast<uint64_t>(k))) / 2 + 1;
        }
        if (u128_digits(u128_magnitude(u)).size() > 38) { u -= 1; }
        if (gen() % 2 == 0) { u = -u; }
        out.push_back(encode(u, scale));
        break;
      }
      default: out.push_back(others[i]);
    }
  }
  return out;
}

// Targets for the random tests: every precision boundary, scale 0 and scale = precision, and a
// few in between
std::vector<std::pair<int, int>> const random_decimal_targets{{1, 0},
                                                              {1, 1},
                                                              {3, 3},
                                                              {5, 2},
                                                              {9, 0},
                                                              {9, 4},
                                                              {9, 9},
                                                              {12, 6},
                                                              {18, 0},
                                                              {18, 9},
                                                              {18, 18},
                                                              {19, 0},
                                                              {25, 7},
                                                              {38, 0},
                                                              {38, 19},
                                                              {38, 38}};

}  // namespace

TEST_F(SparkDecimalTest, RandomValuesMatchReference)
{
  auto const values = random_spark_decimal_values(20'000, 20261129);
  auto const meta   = build_metadata(fused_keys, /*sorted=*/true);
  std::vector<std::vector<uint8_t>> val_rows;
  std::vector<bool> valid;
  for (std::size_t i = 0; i < values.size(); ++i) {
    val_rows.push_back(
      enc_object({{0, values[i]}, {3, enc_object({{5, values[(i * 7) % values.size()]}})}}));
    valid.push_back(i % 97 != 0);
  }
  auto const col = wrap_multi_row_variant(
    std::vector<std::vector<uint8_t>>(val_rows.size(), meta), val_rows, valid);
  std::vector<spark_decimal_path> specs;
  for (auto const& [p, s] : random_decimal_targets) {
    specs.push_back({"a", p, s, true, false});
    specs.push_back({"$.o.x", p, s, true, false});
    specs.push_back({"a", p, s, false, false});
    specs.push_back({"a", p, s, true, true});
  }
  expect_spark_decimal_matches_reference(col, specs);
  auto const sliced = cudf::slice(col, {1'111, 17'777}).front();
  expect_spark_decimal_matches_reference(sliced, specs);
}

TEST_F(SparkDecimalTest, MixedPathsMatchReference)
{
  // The fused tests' input: every path as several decimal targets, flagged or not, among paths of
  // other types (the plain decode and the TRY cast of other targets in the same call)
  auto const col = make_fused_input(4'001);
  std::vector<spark_decimal_path> specs;
  for (auto const& path : fused_paths) {
    for (auto const& [p, s] : std::vector<std::pair<int, int>>{{9, 2}, {18, 0}, {38, 10}}) {
      specs.push_back({path, p, s, true, false});
      specs.push_back({path, p, s, false, false});
    }
  }
  expect_spark_decimal_matches_reference(col, specs);

  // Decimal paths mixed with string, integer and plain decimal paths in one call
  std::vector<std::string_view> const paths{"a", "b", "s", "a", "b", "a"};
  std::vector<cudf::data_type> const types{spark_decimal_type(10, 2),
                                           cudf::data_type{cudf::type_id::STRING},
                                           cudf::data_type{cudf::type_id::INT64},
                                           cudf::data_type{cudf::type_id::DECIMAL64, -2},
                                           spark_decimal_type(38, 38),
                                           cudf::data_type{cudf::type_id::INT32}};
  auto const stream = cudf::test::get_default_stream();
  expns::extract_variant_fields_options options;
  options.return_statuses          = true;
  options.spark_try_cast           = {true, true, true, false, false, false};
  options.spark_decimal_precisions = {10, 0, 0, 0, 38, 0};
  auto const got = expns::extract_typed_variant_fields(col, paths, types, options, stream);
  for (std::size_t i = 0; i < paths.size(); ++i) {
    SCOPED_TRACE(i);
    std::vector<std::string_view> const one{paths[i]};
    std::vector<cudf::data_type> const one_type{types[i]};
    expns::extract_variant_fields_options alone;
    alone.return_statuses          = true;
    alone.spark_try_cast           = {options.spark_try_cast[i]};
    alone.spark_decimal_precisions = {options.spark_decimal_precisions[i]};
    auto const single = expns::extract_typed_variant_fields(col, one, one_type, alone, stream);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(single.columns->get_column(0),
                                   got.columns->get_column(static_cast<cudf::size_type>(i)));
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*single.statuses[0], *got.statuses[i]);
  }
}

TEST_F(SparkDecimalTest, RejectsInvalidPrecisions)
{
  auto const stream = cudf::test::get_default_stream();
  auto const col    = make_xyz_three_row_variant();
  std::vector<std::string_view> const paths{"x", "y"};
  auto const extract = [&](std::vector<cudf::data_type> const& types,
                           std::vector<int32_t> precisions,
                           std::vector<bool> flags = {}) {
    expns::extract_variant_fields_options options;
    options.spark_decimal_precisions = std::move(precisions);
    options.spark_try_cast           = std::move(flags);
    return expns::extract_typed_variant_fields(col, paths, types, options, stream);
  };
  auto const int64 = cudf::data_type{cudf::type_id::INT64};
  auto const d32   = [](int s) { return cudf::data_type{cudf::type_id::DECIMAL32, s}; };
  auto const d64   = [](int s) { return cudf::data_type{cudf::type_id::DECIMAL64, s}; };
  auto const d128  = [](int s) { return cudf::data_type{cudf::type_id::DECIMAL128, s}; };
  // Not one per path
  EXPECT_THROW(static_cast<void>(extract({int64, d64(-2)}, {10})), std::invalid_argument);
  // A precision for a type that is not a decimal
  EXPECT_THROW(static_cast<void>(extract({int64, d64(-2)}, {10, 10})), std::invalid_argument);
  EXPECT_THROW(
    static_cast<void>(extract({cudf::data_type{cudf::type_id::STRING}, d64(-2)}, {1, 0})),
    std::invalid_argument);
  // More digits than the type holds, a negative precision, a negative Spark scale, a scale above
  // the precision
  EXPECT_THROW(static_cast<void>(extract({d32(0), d64(-2)}, {10, 0})), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(extract({d64(0), d64(-2)}, {19, 0})), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(extract({d128(0), d64(-2)}, {39, 0})), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(extract({d128(0), d64(-2)}, {-1, 0})), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(extract({d64(1), d64(-2)}, {10, 0})), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(extract({d64(-11), d64(-2)}, {10, 0})), std::invalid_argument);
  // A TRY cast flag for a decimal path needs a precision
  EXPECT_THROW(static_cast<void>(extract({d64(-2), d64(-2)}, {}, {true, false})),
               std::invalid_argument);
  EXPECT_THROW(static_cast<void>(extract({d64(-2), d64(-2)}, {0, 10}, {true, false})),
               std::invalid_argument);
  // Valid: the narrowest and widest types, scale 0 and scale = precision, with and without flags
  EXPECT_NO_THROW(static_cast<void>(extract({d32(0), d32(-9)}, {1, 9})));
  EXPECT_NO_THROW(static_cast<void>(extract({d64(-18), d128(-38)}, {18, 38}, {true, true})));
  EXPECT_NO_THROW(static_cast<void>(extract({d128(0), int64}, {1, 0}, {false, true})));
}
