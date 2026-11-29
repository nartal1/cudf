/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "io/utilities/block_utils.cuh"
#include "variant_java17_float_format.cuh"
#include "variant_path.hpp"

#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/detail/null_mask.hpp>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/offsets_iterator_factory.cuh>
#include <cudf/detail/sizes_to_offsets_iterator.cuh>
#include <cudf/detail/utilities/batched_memcpy.hpp>
#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/detail/utilities/grid_1d.cuh>
#include <cudf/detail/utilities/integer_utils.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/io/experimental/variant.hpp>
#include <cudf/io/experimental/variant_spec.hpp>
#include <cudf/lists/lists_column_device_view.cuh>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/detail/strings_children.cuh>
#include <cudf/strings/string_view.cuh>
#include <cudf/structs/structs_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cooperative_groups.h>
#include <cub/block/block_reduce.cuh>
#include <cuda/atomic>
#include <cuda/bit>
#include <cuda/buffer>
#include <cuda/cmath>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/numeric>
#include <cuda/std/array>
#include <cuda/std/bit>
#include <cuda/std/concepts>
#include <cuda/std/cstring>
#include <cuda/std/limits>
#include <cuda/std/optional>
#include <cuda/std/type_traits>
#include <cuda/std/utility>
#include <cuda/stream>
#include <thrust/scan.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <string_view>
#include <system_error>
#include <vector>

namespace cudf {
namespace io::parquet::experimental {
namespace {

constexpr int variant_version_v1 = 1;

// Bytes consumed by the leading metadata byte common to every Variant value.
constexpr size_type variant_header_bytes = 1;

// Low 2 bits of a value's metadata byte: the basic type.
using basic_type = variant_basic_type;

// For a primitive value, the value_header is the physical type id of the payload.
using primitive_type = variant_primitive_type;

// The status of a VARIANT operation.
using op_status = variant_operation_status;

__device__ cuda::std::optional<uint64_t> read_uint64(device_span<uint8_t const> data,
                                                     size_type pos,
                                                     int width)
{
  if (cuda::std::cmp_greater(pos + width, data.size())) { return cuda::std::nullopt; }
  uint64_t v = 0;
  cuda::std::memcpy(&v, data.data() + pos, width);
  return v;
}

__device__ cuda::std::optional<size_type> narrow_cast(cuda::std::optional<uint64_t> value)
{
  if (!value.has_value() ||
      cuda::std::cmp_greater(value.value(), cuda::std::numeric_limits<size_type>::max())) {
    return cuda::std::nullopt;
  }
  return static_cast<size_type>(value.value());
}

__device__ basic_type decode_basic_type(uint8_t value_metadata)
{
  return static_cast<basic_type>(value_metadata & 0x03);
}

__device__ uint8_t variant_value_header(uint8_t value_metadata)
{
  return (value_metadata >> 2) & 0x3F;
}

struct object_array_header {
  int field_offset_size;  // bytes per field_offset entry
  int field_id_size;      // bytes per field_id (0 for arrays)
  int num_elements_size;  // bytes holding num_elements
};

/**
 * @brief Decode the size fields packed into an object/array value header.
 *
 * For object and array values, the 6-bit value header (bits 2..7 of the value metadata byte)
 * encodes the widths used by the rest of the value. The layout differs between the two:
 *
 *   object value_header bits:  | is_large (1) | field_id_size-1 (2) | field_offset_size-1 (2) |
 *   array  value_header bits:  |          is_large (1)             | field_offset_size-1 (2) |
 *
 * where each `*_size-1` field stores (width in bytes - 1), so the decoded width is the field + 1
 * (1..4 bytes), and `is_large` selects the width of the `num_elements` field: 4 bytes if set,
 * else 1 byte. Arrays have no field ids, so `field_id_size` is 0.
 *
 * @param value_header The 6-bit value header (see variant_value_header)
 * @param is_object True for object values, false for array values
 * @return The decoded byte widths
 */
__device__ object_array_header decode_object_array_header(uint8_t value_header, bool is_object)
{
  auto const large_bit = is_object ? 4 : 2;
  bool const is_large  = (value_header >> large_bit) & 0x01;

  return {.field_offset_size = (value_header & 0x03) + 1,
          .field_id_size     = is_object ? ((value_header >> 2) & 0x03) + 1 : 0,
          .num_elements_size = is_large ? 4 : 1};
}

/**
 * @brief Compute the total encoded byte length of a single VARIANT value.
 *
 * Every value starts with a 1-byte value metadata header (`basic_type` in bits 0..1, `value_header`
 * in bits 2..7); the bytes that follow depend on the basic type:
 *
 *   - primitive (0): header + a fixed payload keyed by the primitive type id. Binary/long_string
 *     carry a 4-byte little-endian length prefix followed by that many payload bytes.
 *   - short_string (1): header + `value_header` payload bytes (the header is the string length).
 *   - object/array (2/3): header + num_elements + field-id list + field-offset list + values; the
 *     total values-region size is read from the trailing field_offset (the "sentinel" at index
 *     num_elements). See decode_object_array_header / locate_object_field for the sub-layout.
 *
 * @param enc The encoded value bytes (must begin at the value metadata byte)
 * @return The total length in bytes of the value, or nullopt if `enc` is empty/malformed or the
 *         type id is unrecognized
 */
__device__ cuda::std::optional<uint64_t> variant_value_length(device_span<uint8_t const> enc)
{
  if (enc.size() < 1) { return cuda::std::nullopt; }
  auto const value_metadata = enc[0];
  auto const btype          = decode_basic_type(value_metadata);
  auto const value_header   = variant_value_header(value_metadata);

  if (btype == basic_type::PRIMITIVE) {
    uint64_t payload = 0;
    switch (static_cast<primitive_type>(value_header)) {
      case primitive_type::NULLVAL:
      case primitive_type::BOOLEAN_TRUE:
      case primitive_type::BOOLEAN_FALSE: break;  // no payload
      case primitive_type::INT8: payload = 1; break;
      case primitive_type::INT16: payload = 2; break;
      case primitive_type::INT32:
      case primitive_type::DATE:
      case primitive_type::FLOAT32: payload = 4; break;
      case primitive_type::INT64:
      case primitive_type::FLOAT64:
      case primitive_type::TIMESTAMP_MICROS:
      case primitive_type::TIMESTAMP_NTZ_MICROS:
      case primitive_type::TIME_NTZ_MICROS:
      case primitive_type::TIMESTAMP_NANOS:
      case primitive_type::TIMESTAMP_NTZ_NANOS: payload = 8; break;
      case primitive_type::DECIMAL4: payload = 1 + 4; break;    // scale + int32
      case primitive_type::DECIMAL8: payload = 1 + 8; break;    // scale + int64
      case primitive_type::DECIMAL16: payload = 1 + 16; break;  // scale + int128
      case primitive_type::UUID: payload = 16; break;
      case primitive_type::BINARY:
      case primitive_type::LONG_STRING: {
        constexpr int length_prefix_bytes = 4;
        auto const len = read_uint64(enc, variant_header_bytes, length_prefix_bytes);
        if (!len.has_value()) { return cuda::std::nullopt; }
        payload = length_prefix_bytes + len.value();
        break;
      }
      default: return cuda::std::nullopt;
    }
    return variant_header_bytes + payload;
  }

  if (btype == basic_type::SHORT_STRING) {
    // The value header is the payload length, following the header byte.
    return variant_header_bytes + static_cast<uint64_t>(value_header);
  }

  // Object / array: the encoded size is the header bytes (metadata byte, element count, optional
  // field-id list, and offset list)
  bool const is_object = btype == basic_type::OBJECT;
  auto const [offset_size, id_size, num_elements_size] =
    decode_object_array_header(value_header, is_object);

  auto const num_elements = read_uint64(enc, variant_header_bytes, num_elements_size);
  if (!num_elements.has_value()) { return cuda::std::nullopt; }
  auto const n = num_elements.value();

  auto const offsets_start = variant_header_bytes + num_elements_size + n * id_size;
  auto const values_base   = offsets_start + (n + 1) * offset_size;
  // Sentinel offset (entry n) holds the total size of the values region.
  auto const sentinel_pos = narrow_cast(offsets_start + n * offset_size);
  if (!sentinel_pos.has_value()) { return cuda::std::nullopt; }
  auto const sentinel = read_uint64(enc, sentinel_pos.value(), offset_size);
  if (!sentinel.has_value()) { return cuda::std::nullopt; }
  return values_base + sentinel.value();
}

// Parsed offset table of a metadata dictionary blob, produced once per row by
// `parse_metadata_dictionary` and reused for every `key_for_id` lookup along a row's path (a
// path may step through several objects, each needing id-to-name resolution against the same
// dictionary) instead of re-parsing and re-validating `meta` on every step.
struct metadata_dictionary {
  size_type offset_size;
  size_type offsets_start;
  size_type strings_base;
  size_type strings_declared;
  size_type num_entries;
};

/**
 * @brief Parse and validate a metadata dictionary blob's offset table.
 *
 * @param meta The metadata blob for this row
 * @return The parsed offset table, or a failure status if `meta` is malformed
 */
__device__ cuda::std::pair<metadata_dictionary, op_status> parse_metadata_dictionary(
  device_span<uint8_t const> meta)
{
  auto const meta_len = static_cast<size_type>(meta.size());
  if (meta_len < 1) { return {{}, op_status::MALFORMED_VARIANT}; }
  auto const meta_header = meta[0];
  if ((meta_header & 0x0F) != variant_version_v1) { return {{}, op_status::MALFORMED_VARIANT}; }
  auto const meta_offset_size = ((meta_header >> 6) & 0x03) + 1;

  size_type meta_pos          = 1;
  auto const num_meta_entries = narrow_cast(read_uint64(meta, meta_pos, meta_offset_size));
  if (!num_meta_entries.has_value()) { return {{}, op_status::MALFORMED_VARIANT}; }
  meta_pos += meta_offset_size;

  auto const meta_offsets_start = meta_pos;
  auto const meta_offsets_bytes =
    (static_cast<uint64_t>(num_meta_entries.value()) + 1) * meta_offset_size;
  if (cuda::std::cmp_greater(meta_offsets_bytes, meta_len - meta_offsets_start)) {
    return {{}, op_status::MALFORMED_VARIANT};
  }
  auto const meta_strings_base   = meta_offsets_start + static_cast<size_type>(meta_offsets_bytes);
  auto const meta_strings_extent = meta_len - meta_strings_base;

  // Parquet VARIANT spec requires offsets[0] == 0; any other value is malformed.
  auto const first_off = read_uint64(meta, meta_offsets_start, meta_offset_size);
  if (!first_off.has_value() || first_off.value() != 0) {
    return {{}, op_status::MALFORMED_VARIANT};
  }

  // Read the terminal offset offsets[num_entries] up front: it is the authoritative size of the
  // string-data region, so every individual entry's end offset must be bounded by it below, not
  // just by the physical buffer remainder (`meta_strings_extent`) -- the same distinction the
  // object value's own sentinel/values_region check makes for field values.
  auto const terminal_off_pos =
    meta_offsets_start + static_cast<size_type>(num_meta_entries.value()) * meta_offset_size;
  auto const terminal_off = read_uint64(meta, terminal_off_pos, meta_offset_size);
  if (!terminal_off.has_value() ||
      cuda::std::cmp_greater(terminal_off.value(), meta_strings_extent)) {
    return {{}, op_status::MALFORMED_VARIANT};
  }

  return {metadata_dictionary{.offset_size      = meta_offset_size,
                              .offsets_start    = meta_offsets_start,
                              .strings_base     = meta_strings_base,
                              .strings_declared = static_cast<size_type>(terminal_off.value()),
                              .num_entries      = num_meta_entries.value()},
          op_status::SUCCESS};
}

// Little-endian unsigned integer of 1 to 4 bytes at `p`, which the caller has bounds checked
__device__ inline uint32_t read_le_u32(uint8_t const* p, int width)
{
  uint32_t v = p[0];
  if (width > 1) { v |= static_cast<uint32_t>(p[1]) << 8; }
  if (width > 2) { v |= static_cast<uint32_t>(p[2]) << 16; }
  if (width > 3) { v |= static_cast<uint32_t>(p[3]) << 24; }
  return v;
}

// A dictionary key: its first byte within the metadata blob and its size
struct dictionary_key {
  size_type start;
  size_type size;
};

// O(1) key lookup by id: two offset reads into the metadata table. `field_id` comes from untrusted
// object data, so it is checked against the dictionary size, as Spark's `getMetadataKey` does; the
// offset table itself was bounds checked by `parse_metadata_dictionary`. Fails also where the key
// would leave the declared string region, which is stricter than Spark's physical bound
__device__ cuda::std::optional<dictionary_key> key_for_id(metadata_dictionary const& dict,
                                                          uint8_t const* meta,
                                                          uint32_t field_id)
{
  if (field_id >= static_cast<uint32_t>(dict.num_entries)) { return cuda::std::nullopt; }
  auto const* entry =
    meta + dict.offsets_start + static_cast<size_type>(field_id) * dict.offset_size;
  auto const s = read_le_u32(entry, dict.offset_size);
  auto const e = read_le_u32(entry + dict.offset_size, dict.offset_size);
  if (e < s || e > static_cast<uint32_t>(dict.strings_declared)) { return cuda::std::nullopt; }
  return dictionary_key{dict.strings_base + static_cast<size_type>(s),
                        static_cast<size_type>(e - s)};
}

// Spark compares a requested key with a dictionary key as Java strings: `getMetadataKey` decodes
// the key's bytes with Java's UTF-8 decoder, which replaces every invalid sequence with U+FFFD, and
// `String.equals` / `String.compareTo` then compare UTF-16 code units. The helpers below give the
// same answers from the bytes, and say so when an invalid key could make them differ.

// The comparison cannot be decided from the bytes without Java's replacement decoding
constexpr int undecidable_compare = cuda::std::numeric_limits<int>::min();

// Whether `s` is well-formed UTF-8 (Unicode Table 3-7), which Java's decoder leaves unchanged
__device__ bool is_valid_utf8(uint8_t const* s, size_type len)
{
  for (size_type i = 0; i < len;) {
    auto const c = s[i];
    if (c < 0x80) {
      ++i;
      continue;
    }
    int extra  = 0;
    uint8_t lo = 0x80;
    uint8_t hi = 0xBF;
    if (c >= 0xC2 && c <= 0xDF) {
      extra = 1;
    } else if (c >= 0xE0 && c <= 0xEF) {
      extra = 2;
      if (c == 0xE0) { lo = 0xA0; }
      if (c == 0xED) { hi = 0x9F; }
    } else if (c >= 0xF0 && c <= 0xF4) {
      extra = 3;
      if (c == 0xF0) { lo = 0x90; }
      if (c == 0xF4) { hi = 0x8F; }
    } else {
      return false;
    }
    if (len - i <= extra || s[i + 1] < lo || s[i + 1] > hi) { return false; }
    for (int k = 2; k <= extra; ++k) {
      if ((s[i + k] & 0xC0) != 0x80) { return false; }
    }
    i += extra + 1;
  }
  return true;
}

/**
 * @brief Compare dictionary key bytes `a` with a requested key `k` as Java compares
 * `new String(a, UTF_8)` with `k`: by UTF-16 code units.
 *
 * `k` must be valid UTF-8. Where both are valid, UTF-16 order is UTF-8 byte order except that
 * characters above U+FFFF (lead bytes F0..F4, surrogate pairs in UTF-16) sort below U+E000..U+FFFF
 * (lead bytes EE, EF). Invalid bytes in `a` only matter where both strings have a non-ASCII
 * character at the first difference, or where `a` stops or differs inside one of `k`'s characters.
 *
 * @return Negative, zero or positive as `a` sorts before, equal to or after `k`, or
 *         `undecidable_compare` if `a` is invalid where that matters
 */
__device__ int compare_as_java(uint8_t const* a, size_type a_len, uint8_t const* k, size_type k_len)
{
  auto const n = cuda::std::min(a_len, k_len);
  size_type i  = 0;
  while (i < n && a[i] == k[i]) {
    ++i;
  }
  if (i == n) {
    if (a_len == k_len) { return 0; }
    if (a_len > k_len) { return 1; }
    // `a` is a proper prefix of `k`, unless it stops inside a character, which makes it invalid
    return (k[a_len] & 0xC0) == 0x80 ? undecidable_compare : -1;
  }
  auto const x = a[i];
  auto const y = k[i];
  // Where `y` starts a character of `k`, the common prefix is whole characters in both, so an ASCII
  // byte on either side decides: whatever `a` decodes to from a non-ASCII byte is above U+007F
  bool const at_boundary = (y & 0xC0) != 0x80;
  if (at_boundary && (x < 0x80 || y < 0x80)) { return x < y ? -1 : 1; }
  if (!is_valid_utf8(a, a_len)) { return undecidable_compare; }
  auto const utf16_order = [](uint8_t b) { return (b == 0xEE || b == 0xEF) ? b + 0x10 : int{b}; };
  return utf16_order(x) < utf16_order(y) ? -1 : 1;
}

// The key is valid UTF-8. Otherwise no decoded dictionary key equals it (Java's decoder never
// produces a lone surrogate), and its order relative to them is not decided by the bytes
constexpr uint32_t key_flag_valid_utf8 = 1;
// The key contains U+FFFD, so an invalid dictionary key may decode to it
constexpr uint32_t key_flag_has_replacement = 2;

// The first (up to) four bytes of `p`, little endian and zero padded
__device__ uint32_t byte_prefix(uint8_t const* p, size_type size)
{
  uint32_t v = 0;
  for (int i = 0; i < 4 && i < size; ++i) {
    v |= static_cast<uint32_t>(p[i]) << (8 * i);
  }
  return v;
}

// A requested object key, as the walk compares it with dictionary keys
struct lookup_key {
  uint8_t const* data;
  size_type size;
  uint32_t prefix;  // `byte_prefix` of the key
  uint32_t flags;   // `key_flag_*` bits
};

// `String.equals` of a dictionary key and `key`: 1 if equal, 0 if not, `undecidable_compare` if
// that depends on how Java replaces invalid bytes. `prefix` is the dictionary key's `byte_prefix`
__device__ int equals_as_java(uint8_t const* name,
                              size_type name_size,
                              uint32_t prefix,
                              lookup_key const& key)
{
  if (!(key.flags & key_flag_valid_utf8)) { return 0; }
  if (key.flags & key_flag_has_replacement) {
    auto const cmp = compare_as_java(name, name_size, key.data, key.size);
    return cmp == undecidable_compare ? cmp : int{cmp == 0};
  }
  // Byte equality is exact here: a valid dictionary key decodes to itself, and an invalid one to a
  // string containing U+FFFD, which the key does not contain
  if (name_size != key.size || prefix != key.prefix) { return 0; }
  for (size_type i = 4; i < name_size; ++i) {
    if (name[i] != key.data[i]) { return 0; }
  }
  return 1;
}

/**
 * @brief Field layout of an object value.
 *
 * Object value layout, following the 1-byte value metadata header (basic_type=object in the low 2
 * bits; value_header in the high 6 bits, see decode_object_array_header):
 *
 *   bytes 1..:     num_elements   (num_elements_size bytes) = number of fields N
 *   next N*field_id_size bytes:        field_ids[0..N-1]
 *   next (N+1)*field_offset_size bytes: field_offsets[0..N] (relative to values_base)
 *   remaining bytes (values_base..):   the concatenated field values
 *
 * The values may be in any order, so `field_offsets` are not necessarily monotonic and a field's
 * length is taken from its own header. The trailing offset `field_offsets[N]` is the total size of
 * the values region.
 */
struct object_layout {
  size_type num_fields;
  int id_size;
  int offset_size;
  size_type ids_start;
  size_type offsets_start;
  size_type values_base;
  size_type values_region;  // Size of the values region, from the trailing offset
};

/**
 * @brief Parse the header of an object value (`val[0]` must be an object's value metadata).
 *
 * Fails with MALFORMED_VARIANT if the field id or offset lists overrun `val` or the declared values
 * region does, and with MISSING_PATH for an object of no fields, in which no key is found.
 */
__device__ cuda::std::pair<object_layout, op_status> parse_object_layout(
  device_span<uint8_t const> val)
{
  auto const val_len = static_cast<size_type>(val.size());
  auto const [offset_size, id_size, num_elements_size] =
    decode_object_array_header(variant_value_header(val[0]), true);

  size_type pos         = 1;
  auto const num_fields = narrow_cast(read_uint64(val, pos, num_elements_size));
  if (!num_fields.has_value()) { return {{}, op_status::MALFORMED_VARIANT}; }
  if (num_fields.value() == 0) { return {{}, op_status::MISSING_PATH}; }
  pos += num_elements_size;

  auto const ids_start = pos;
  auto const ids_bytes = static_cast<uint64_t>(num_fields.value()) * id_size;
  if (ids_bytes > static_cast<uint64_t>(val_len - ids_start)) {
    return {{}, op_status::MALFORMED_VARIANT};
  }

  auto const offsets_start = ids_start + static_cast<size_type>(ids_bytes);
  auto const offsets_bytes = (static_cast<uint64_t>(num_fields.value()) + 1) * offset_size;
  if (offsets_bytes > static_cast<uint64_t>(val_len - offsets_start)) {
    return {{}, op_status::MALFORMED_VARIANT};
  }

  auto const values_base   = offsets_start + static_cast<size_type>(offsets_bytes);
  auto const values_extent = val_len - values_base;

  // The trailing offset, not the physical remainder, bounds the values region, so that a field
  // reaching past it is malformed even when bytes follow
  auto const sentinel_raw =
    read_uint64(val, offsets_start + num_fields.value() * offset_size, offset_size);
  if (!sentinel_raw.has_value() || sentinel_raw.value() > static_cast<uint64_t>(values_extent)) {
    return {{}, op_status::MALFORMED_VARIANT};
  }
  return {object_layout{.num_fields    = num_fields.value(),
                        .id_size       = id_size,
                        .offset_size   = offset_size,
                        .ids_start     = ids_start,
                        .offsets_start = offsets_start,
                        .values_base   = values_base,
                        .values_region = static_cast<size_type>(sentinel_raw.value())},
          op_status::SUCCESS};
}

// The dictionary key of field `slot`, or nullopt where Spark's `getMetadataKey` fails (see
// `key_for_id`). The field id list was bounds checked by `parse_object_layout`
__device__ cuda::std::optional<dictionary_key> field_key(object_layout const& layout,
                                                         device_span<uint8_t const> val,
                                                         metadata_dictionary const& dict,
                                                         uint8_t const* meta,
                                                         size_type slot)
{
  auto const id =
    read_le_u32(val.data() + layout.ids_start + slot * layout.id_size, layout.id_size);
  return key_for_id(dict, meta, id);
}

// Spark searches the fields of an object of at least this many fields by binary search, and of a
// smaller one by a linear scan (`Variant.getFieldByKey`'s BINARY_SEARCH_THRESHOLD)
constexpr size_type binary_search_min_fields = 32;

/**
 * @brief Spark's binary search for `key` over an object of at least `binary_search_min_fields`
 * fields.
 *
 * The probes are Spark's (`mid = (low + high) >>> 1` over the inclusive range), so a probe that
 * meets an out-of-range field id fails exactly where Spark's does, and among unsorted or duplicate
 * keys the same slot is found.
 *
 * @return The matching slot, or -1 with MISSING_PATH or MALFORMED_VARIANT
 */
__device__ cuda::std::pair<size_type, op_status> binary_search_field(
  object_layout const& layout,
  device_span<uint8_t const> val,
  metadata_dictionary const& dict,
  uint8_t const* meta,
  lookup_key const& key)
{
  // Every probe of a key that is not valid UTF-8 is undecided, and there is at least one probe
  if (!(key.flags & key_flag_valid_utf8)) { return {-1, op_status::MALFORMED_VARIANT}; }
  int32_t low  = 0;
  int32_t high = layout.num_fields - 1;
  while (low <= high) {
    auto const mid  = static_cast<int32_t>((static_cast<uint32_t>(low) + high) >> 1);
    auto const name = field_key(layout, val, dict, meta, mid);
    if (!name.has_value()) { return {-1, op_status::MALFORMED_VARIANT}; }
    auto const cmp = compare_as_java(meta + name->start, name->size, key.data, key.size);
    if (cmp == undecidable_compare) { return {-1, op_status::MALFORMED_VARIANT}; }
    if (cmp < 0) {
      low = mid + 1;
    } else if (cmp > 0) {
      high = mid - 1;
    } else {
      return {mid, op_status::SUCCESS};
    }
  }
  return {-1, op_status::MISSING_PATH};
}

/**
 * @brief The value of field `slot`, once its key has matched.
 *
 * @return The field's encoded bytes, or an empty span with MALFORMED_VARIANT if its offset or its
 *         encoded length leaves the object's values region
 */
__device__ cuda::std::pair<device_span<uint8_t const>, op_status> object_field_value(
  object_layout const& layout, device_span<uint8_t const> val, size_type slot)
{
  // The offset list was bounds checked by `parse_object_layout`
  auto const offset =
    read_le_u32(val.data() + layout.offsets_start + slot * layout.offset_size, layout.offset_size);
  if (offset > static_cast<uint32_t>(layout.values_region)) {
    return {{}, op_status::MALFORMED_VARIANT};
  }
  auto const start     = layout.values_base + static_cast<size_type>(offset);
  auto const value_len = variant_value_length(val.subspan(start));
  if (!value_len.has_value() ||
      offset + value_len.value() > static_cast<uint64_t>(layout.values_region)) {
    return {{}, op_status::MALFORMED_VARIANT};
  }
  return {val.subspan(start, value_len.value()), op_status::SUCCESS};
}

// Parse an array value header and return the sub-span of the element at `index` (0-based) within
// `val`. Returns an empty span if `val` is not an array (`basic_type != array`), if `index` is out
// of bounds, or if the encoded data is truncated.
//
// Array layout per the Variant spec:
//   byte 0: header (basic_type=array in low 2 bits; value_header in high 6 bits)
//     value_header bits: (offset_size - 1) in bits 0-1, is_large in bit 2, bits 3-5 unused
//   num_elements: 1 byte if !is_large else 4 bytes (little-endian)
//   offsets:      (num_elements + 1) entries, each `offset_size` bytes, relative to the end of
//                 offsets
//   values:       concatenated element blobs
//
// Array element offsets are monotonically increasing, so the element length is taken directly from
// the offset delta (o1 - o0) rather than from the element's own header.
__device__ cuda::std::pair<device_span<uint8_t const>, op_status> locate_array_element(
  device_span<uint8_t const> value, size_type index)
{
  if (index < 0) { return {{}, op_status::MISSING_PATH}; }

  auto const value_size = static_cast<size_type>(value.size());
  if (value_size < 1) { return {{}, op_status::MALFORMED_VARIANT}; }
  uint8_t const value_metadata = value[0];
  if (decode_basic_type(value_metadata) != basic_type::ARRAY) {
    return {{}, op_status::MISSING_PATH};
  }

  int const value_header = variant_value_header(value_metadata);
  [[maybe_unused]] auto const [offset_size, _, num_elements_size] =
    decode_object_array_header(value_header, false);

  size_type position            = 1;
  auto const num_elements_value = narrow_cast(read_uint64(value, position, num_elements_size));
  if (!num_elements_value.has_value()) { return {{}, op_status::MALFORMED_VARIANT}; }
  auto const num_elements = num_elements_value.value();
  if (index >= num_elements) { return {{}, op_status::MISSING_PATH}; }
  position += num_elements_size;

  size_type const offsets_start = position;

  // Computed in 64-bit because (num_elements + 1) * offset_size can exceed the signed `size_type`
  // range (which would be UB); the check below then rejects any array that overruns the value blob.
  auto const offsets_bytes = (static_cast<uint64_t>(num_elements) + 1) * offset_size;
  if (cuda::std::cmp_greater(offsets_bytes, value_size - offsets_start)) {
    return {{}, op_status::MALFORMED_VARIANT};
  }
  size_type const values_base = offsets_start + static_cast<size_type>(offsets_bytes);
  auto const values_extent    = value_size - values_base;
  // Read the terminal offset offsets[num_elements]; it is the spec-declared bound on the
  // values region and must be used instead of the physical extent so that an element whose
  // offset escapes the declared boundary is caught as malformed even when physical bytes
  // are present beyond it.
  auto const terminal_off_pos = offsets_start + static_cast<uint64_t>(num_elements) * offset_size;
  auto const terminal_off     = read_uint64(value, terminal_off_pos, offset_size);
  if (!terminal_off.has_value() || cuda::std::cmp_greater(*terminal_off, values_extent)) {
    return {{}, op_status::MALFORMED_VARIANT};
  }
  // The spec requires offsets[0] == 0; a nonzero first offset silently skips leading
  // value bytes and can return a plausible result from a malformed array.
  auto const first_off = read_uint64(value, offsets_start, offset_size);
  if (!first_off.has_value() || *first_off != 0) { return {{}, op_status::MALFORMED_VARIANT}; }

  auto const start_offset_pos = offsets_start + static_cast<uint64_t>(index) * offset_size;
  auto const end_offset_pos   = offsets_start + (static_cast<uint64_t>(index) + 1) * offset_size;
  if (cuda::std::cmp_greater(end_offset_pos + offset_size, value_size)) {
    return {{}, op_status::MALFORMED_VARIANT};
  }
  auto const start_offset = read_uint64(value, start_offset_pos, offset_size);
  auto const end_offset   = read_uint64(value, end_offset_pos, offset_size);
  if (!start_offset.has_value() || !end_offset.has_value()) {
    return {{}, op_status::MALFORMED_VARIANT};
  }
  auto const element_start = *start_offset;
  auto const element_end   = *end_offset;
  if (element_end < element_start || cuda::std::cmp_greater(element_end, *terminal_off)) {
    return {{}, op_status::MALFORMED_VARIANT};
  }
  return {value.subspan(values_base + element_start, element_end - element_start),
          op_status::SUCCESS};
}

__device__ bool is_variant_null(device_span<uint8_t const> enc)
{
  if (enc.empty()) { return false; }
  auto const vm = enc[0];
  return decode_basic_type(vm) == basic_type::PRIMITIVE &&
         variant_value_header(vm) == static_cast<uint8_t>(primitive_type::NULLVAL);
}

// Whether `enc` is a primitive whose type ID has its bit set in `unknown_type_mask`. Type IDs are
// 6 bits, so every ID, recognized or not, has a bit in the 64-bit mask
__device__ bool is_masked_primitive(device_span<uint8_t const> enc, uint64_t unknown_type_mask)
{
  if (unknown_type_mask == 0 || enc.empty() || decode_basic_type(enc[0]) != basic_type::PRIMITIVE) {
    return false;
  }
  return ((unknown_type_mask >> variant_value_header(enc[0])) & 1) != 0;
}

// The fixed-width signed integers a VARIANT value can be cast to: INT{8,16,32,64}.  Matches the
// exact width types (not e.g. __int128) since those are the only variant primitive int headers.
template <typename T>
concept variant_int = cuda::std::signed_integral<T> && !cuda::std::same_as<T, __int128_t>;

// The microsecond/nanosecond timestamps a VARIANT value can be decoded into.
template <typename T>
concept variant_timestamp =
  cuda::std::same_as<T, cudf::timestamp_us> || cuda::std::same_as<T, cudf::timestamp_ns>;

// The fixed-width primitive types (signed integers, floats, timestamps) a VARIANT value can be
// decoded into.
template <typename T>
concept variant_fixed_width =
  variant_int<T> || cuda::std::floating_point<T> || variant_timestamp<T>;

// The output types a VARIANT value can be cast to: the fixed-width signed integers, floats,
// timestamps, decimals, bool, and strings.
template <typename T>
concept variant_castable = variant_fixed_width<T> || cudf::concepts::fixed_point<T> ||
                           cudf::concepts::boolean<T> || cudf::concepts::string_view<T>;

// Whether a VARIANT primitive type header encodes `T`.
template <variant_fixed_width T>
__device__ constexpr bool matches_primitive_type(primitive_type ptype)
{
  if constexpr (cuda::std::is_same_v<T, int8_t>) {
    return ptype == primitive_type::INT8;
  } else if constexpr (cuda::std::is_same_v<T, int16_t>) {
    return ptype == primitive_type::INT16;
  } else if constexpr (cuda::std::is_same_v<T, int32_t>) {
    return ptype == primitive_type::INT32;
  } else if constexpr (cuda::std::is_same_v<T, int64_t>) {
    return ptype == primitive_type::INT64;
  } else if constexpr (cuda::std::is_same_v<T, float>) {
    return ptype == primitive_type::FLOAT32;
  } else if constexpr (cuda::std::is_same_v<T, double>) {
    return ptype == primitive_type::FLOAT64;
  }
  // cuDF timestamps carry no timezone, so a timestamp target also accepts the matching NTZ
  // encoding; Spark's TIMESTAMP and TIMESTAMP_NTZ both map to TIMESTAMP_MICROSECONDS.
  else if constexpr (cuda::std::is_same_v<T, cudf::timestamp_us>) {
    return ptype == primitive_type::TIMESTAMP_MICROS ||
           ptype == primitive_type::TIMESTAMP_NTZ_MICROS;
  } else {
    static_assert(cuda::std::is_same_v<T, cudf::timestamp_ns>,
                  "T is not a supported variant primitive type");
    return ptype == primitive_type::TIMESTAMP_NANOS || ptype == primitive_type::TIMESTAMP_NTZ_NANOS;
  }
}

/**
 * @brief Decode a single VARIANT value blob into a fixed-width primitive of type `T`.
 *
 * Requires `basic_type == primitive` and a value header accepted by `matches_primitive_type<T>`.
 */
template <typename T>
__device__ inline cuda::std::optional<T> decode_primitive(device_span<uint8_t const> enc)
{
  if (cuda::std::cmp_less(enc.size(), 1 + sizeof(T))) { return cuda::std::nullopt; }

  uint8_t const value_metadata = enc[0];
  if (decode_basic_type(value_metadata) != basic_type::PRIMITIVE ||
      !matches_primitive_type<T>(
        static_cast<primitive_type>(variant_value_header(value_metadata)))) {
    return cuda::std::nullopt;
  }
  return cudf::io::unaligned_load<T>(enc.data() + 1);
}

/**
 * @brief Decode a single VARIANT value blob into a bool.
 *
 * Boolean values carry no payload: the distinction between true and false is encoded entirely in
 * the primitive type header (`boolean_true` vs `boolean_false`).
 */
__device__ inline cuda::std::optional<bool> decode_bool(device_span<uint8_t const> enc)
{
  if (enc.empty()) { return cuda::std::nullopt; }
  uint8_t const value_metadata = enc[0];
  if (decode_basic_type(value_metadata) != basic_type::PRIMITIVE) { return cuda::std::nullopt; }
  auto const value_header = variant_value_header(value_metadata);
  if (value_header == static_cast<uint8_t>(primitive_type::BOOLEAN_TRUE)) { return true; }
  if (value_header == static_cast<uint8_t>(primitive_type::BOOLEAN_FALSE)) { return false; }
  return cuda::std::nullopt;
}

__device__ cuda::std::optional<device_span<uint8_t const>> decode_string(
  device_span<uint8_t const> enc)
{
  auto const len = enc.size();
  if (len < 1) { return cuda::std::nullopt; }
  uint8_t const value_metadata = enc[0];
  auto const btype             = decode_basic_type(value_metadata);
  auto const value_header      = variant_value_header(value_metadata);

  if (btype == basic_type::SHORT_STRING) {
    // Short string: value_header = length
    std::size_t const str_len = value_header;
    if (1 + str_len > len) { return cuda::std::nullopt; }
    return enc.subspan(1, str_len);
  }
  if (btype == basic_type::PRIMITIVE &&
      value_header == static_cast<uint8_t>(primitive_type::LONG_STRING)) {
    // Long string: 1-byte header + 4-byte LE length + char bytes
    constexpr std::size_t long_string_prefix_bytes = 1 + sizeof(uint32_t);
    if (len < long_string_prefix_bytes) { return cuda::std::nullopt; }
    auto const str_len = cudf::io::unaligned_load<uint32_t>(enc.data() + 1);
    // Encoded length claims more char bytes than the buffer holds: truncated/malformed blob
    if (long_string_prefix_bytes + str_len > len) { return cuda::std::nullopt; }
    return enc.subspan(long_string_prefix_bytes, str_len);
  }
  return cuda::std::nullopt;
}

__device__ device_span<uint8_t const> list_row_span(cudf::lists_column_device_view const& col,
                                                    size_type row)
{
  auto const begin = col.offset_at(row);
  auto const end   = col.offset_at(row + 1);
  return {col.child().data<uint8_t>() + begin, static_cast<std::size_t>(end - begin)};
}

__device__ cuda::std::pair<device_span<uint8_t const>, device_span<uint8_t const>>
metadata_and_value_at(cudf::lists_column_device_view const& metadata,
                      cudf::lists_column_device_view const& values,
                      size_type row)
{
  return {list_row_span(metadata, row), list_row_span(values, row)};
}

constexpr int block_size = 256;

// Returns true for every primitive_type ID that variant_value_length maps to a known payload
// size in its `basic_type::PRIMITIVE` switch, i.e. every ID other than its `default` case.
__device__ bool is_recognized_primitive_type(primitive_type ptype)
{
  switch (ptype) {
    case primitive_type::NULLVAL:
    case primitive_type::BOOLEAN_TRUE:
    case primitive_type::BOOLEAN_FALSE:
    case primitive_type::INT8:
    case primitive_type::INT16:
    case primitive_type::INT32:
    case primitive_type::INT64:
    case primitive_type::FLOAT64:
    case primitive_type::DECIMAL4:
    case primitive_type::DECIMAL8:
    case primitive_type::DECIMAL16:
    case primitive_type::DATE:
    case primitive_type::TIMESTAMP_MICROS:
    case primitive_type::TIMESTAMP_NTZ_MICROS:
    case primitive_type::FLOAT32:
    case primitive_type::BINARY:
    case primitive_type::LONG_STRING:
    case primitive_type::TIME_NTZ_MICROS:
    case primitive_type::TIMESTAMP_NANOS:
    case primitive_type::TIMESTAMP_NTZ_NANOS:
    case primitive_type::UUID: return true;
    default: return false;
  }
}

/**
 * @brief Status helper for fixed-width primitive targets: classifies why `decode_primitive<T>`
 * failed to decode `val`, per `variant_operation_status` semantics.
 */
template <variant_fixed_width T>
__device__ op_status cast_status_for_primitive(device_span<uint8_t const> val)
{
  if (val.empty()) { return op_status::MALFORMED_VARIANT; }
  if (is_variant_null(val)) { return op_status::VARIANT_NULL; }
  if (decode_primitive<T>(val).has_value()) { return op_status::SUCCESS; }
  if (decode_basic_type(val[0]) != basic_type::PRIMITIVE) { return op_status::TYPE_MISMATCH; }
  auto const ptype = static_cast<primitive_type>(variant_value_header(val[0]));
  if (matches_primitive_type<T>(ptype)) { return op_status::MALFORMED_VARIANT; }
  return is_recognized_primitive_type(ptype) ? op_status::TYPE_MISMATCH
                                             : op_status::MALFORMED_VARIANT;
}

__device__ constexpr bool is_integer_primitive_type(primitive_type ptype)
{
  return ptype == primitive_type::INT8 || ptype == primitive_type::INT16 ||
         ptype == primitive_type::INT32 || ptype == primitive_type::INT64;
}

/**
 * @brief Decode a VARIANT integer of any encoded width, sign-extended to 64 bits.
 *
 * @return The value, or nullopt when `enc` is not a complete `INT8`, `INT16`, `INT32` or `INT64`
 */
__device__ cuda::std::optional<int64_t> decode_any_width_integer(device_span<uint8_t const> enc)
{
  if (enc.empty() || decode_basic_type(enc[0]) != basic_type::PRIMITIVE) {
    return cuda::std::nullopt;
  }
  auto const widen = [](auto const& value) -> cuda::std::optional<int64_t> {
    if (!value.has_value()) { return cuda::std::nullopt; }
    return static_cast<int64_t>(*value);
  };
  switch (static_cast<primitive_type>(variant_value_header(enc[0]))) {
    case primitive_type::INT8: return widen(decode_primitive<int8_t>(enc));
    case primitive_type::INT16: return widen(decode_primitive<int16_t>(enc));
    case primitive_type::INT32: return widen(decode_primitive<int32_t>(enc));
    case primitive_type::INT64: return decode_primitive<int64_t>(enc);
    default: return cuda::std::nullopt;
  }
}

/**
 * @brief Status helper for `decode_any_width_integer`: classifies why it failed to decode `val`,
 * the same way `cast_status_for_primitive` does for one width.
 */
__device__ op_status cast_status_for_any_width_integer(device_span<uint8_t const> val)
{
  if (val.empty()) { return op_status::MALFORMED_VARIANT; }
  if (is_variant_null(val)) { return op_status::VARIANT_NULL; }
  if (decode_basic_type(val[0]) != basic_type::PRIMITIVE) { return op_status::TYPE_MISMATCH; }
  auto const ptype = static_cast<primitive_type>(variant_value_header(val[0]));
  // An integer header whose payload is truncated
  if (is_integer_primitive_type(ptype)) { return op_status::MALFORMED_VARIANT; }
  return is_recognized_primitive_type(ptype) ? op_status::TYPE_MISMATCH
                                             : op_status::MALFORMED_VARIANT;
}

// The spec allows a scale in [0, 38] for every decimal width.
constexpr int variant_decimal_max_scale = 38;

// The largest power of ten each representation holds; no value fits past it.
constexpr int max_int128_pow10 = cuda::std::numeric_limits<__int128_t>::digits10;
constexpr int max_int64_pow10  = cuda::std::numeric_limits<int64_t>::digits10;
constexpr int max_int32_pow10  = cuda::std::numeric_limits<int32_t>::digits10;

// Multiply `value` by 10^exp, or return nullopt if the result does not fit in `__int128_t`.
__device__ cuda::std::optional<__int128_t> constexpr multiply_pow10(__int128_t value, int64_t exp)
{
  // Zero is representable at every scale, while any other value overflows past 10^38.
  if (value == 0) { return 0; }
  if (exp > max_int128_pow10) { return cuda::std::nullopt; }

  constexpr __int128_t max_over_10 = cuda::std::numeric_limits<__int128_t>::max() / 10;
  constexpr __int128_t min_over_10 = cuda::std::numeric_limits<__int128_t>::min() / 10;
  for (int64_t i = 0; i < exp; ++i) {
    if (value > max_over_10 || value < min_over_10) { return cuda::std::nullopt; }
    value *= 10;
  }
  return value;
}

// Divide `value` by 10^exp, truncating toward zero.
__device__ __int128_t constexpr divide_pow10(__int128_t value, int64_t exp)
{
  using numeric::detail::ipow;

  // Any `__int128_t` is smaller than 10^39, so a larger divisor truncates it away
  if (exp > max_int128_pow10) { return 0; }
  auto const exponent = static_cast<int32_t>(exp);

  // 128-bit division is a slow software sequence; use the 64-bit one when both operands fit.
  constexpr __int128_t i64_max = cuda::std::numeric_limits<int64_t>::max();
  constexpr __int128_t i64_min = cuda::std::numeric_limits<int64_t>::min();
  if (exponent <= max_int64_pow10 && value <= i64_max && value >= i64_min) {
    return static_cast<int64_t>(value) / ipow<int64_t, numeric::Radix::BASE_10>(exponent);
  }
  return value / ipow<__int128_t, numeric::Radix::BASE_10>(exponent);
}

__device__ int constexpr variant_decimal_unscaled_width(primitive_type ptype)
{
  switch (ptype) {
    case primitive_type::DECIMAL4: return 4;
    case primitive_type::DECIMAL8: return 8;
    case primitive_type::DECIMAL16: return 16;
    default: return 0;
  }
}

/**
 * @brief Decode a single VARIANT decimal value blob into the representation of a cuDF fixed-point
 * type, rescaled to `desired_scale`.
 *
 * Encoded as the value metadata byte, a one-byte scale (fractional digit count), then the
 * little-endian two's-complement unscaled integer. Any of the three widths decodes into any `Rep`
 * whose range fits the rescaled value; digits below `desired_scale` truncate toward zero.
 *
 * @return The rescaled representation, valid only when the returned status is `SUCCESS`
 */
template <typename Rep>
__device__ cuda::std::pair<Rep, op_status> decode_decimal(device_span<uint8_t const> enc,
                                                          int desired_scale)
{
  auto const fail = [](op_status status) { return cuda::std::pair<Rep, op_status>{Rep{}, status}; };

  if (enc.empty()) { return fail(op_status::MALFORMED_VARIANT); }
  if (is_variant_null(enc)) { return fail(op_status::VARIANT_NULL); }
  if (decode_basic_type(enc[0]) != basic_type::PRIMITIVE) { return fail(op_status::TYPE_MISMATCH); }

  auto const ptype = static_cast<primitive_type>(variant_value_header(enc[0]));
  auto const width = variant_decimal_unscaled_width(ptype);
  if (width == 0) {
    return fail(is_recognized_primitive_type(ptype) ? op_status::TYPE_MISMATCH
                                                    : op_status::MALFORMED_VARIANT);
  }

  constexpr size_type scale_bytes = 1;
  if (cuda::std::cmp_less(enc.size(), variant_header_bytes + scale_bytes + width)) {
    return fail(op_status::MALFORMED_VARIANT);
  }
  int const encoded_scale = enc[variant_header_bytes];
  if (encoded_scale > variant_decimal_max_scale) { return fail(op_status::MALFORMED_VARIANT); }

  auto const* unscaled_data = enc.data() + variant_header_bytes + scale_bytes;
  auto const unscaled       = [&]() -> __int128_t {
    switch (width) {
      case 4: return cudf::io::unaligned_load<int32_t>(unscaled_data);
      case 8: return cudf::io::unaligned_load<int64_t>(unscaled_data);
      case 16: return cudf::io::unaligned_load<__int128_t>(unscaled_data);
      default: return 0;  // should be unreachable
    }
  }();

  // The encoded value is `unscaled * 10^-encoded_scale`; the output is `rep * 10^desired_scale`.
  auto const shift = -static_cast<int64_t>(encoded_scale) - desired_scale;
  __int128_t rescaled{};
  if (shift >= 0) {
    auto const scaled = multiply_pow10(unscaled, shift);
    if (!scaled.has_value()) { return fail(op_status::OVERFLOW); }
    rescaled = scaled.value();
  } else {
    rescaled = divide_pow10(unscaled, -shift);
  }

  if constexpr (!cuda::std::is_same_v<Rep, __int128_t>) {
    if (rescaled < static_cast<__int128_t>(cuda::std::numeric_limits<Rep>::min()) ||
        rescaled > static_cast<__int128_t>(cuda::std::numeric_limits<Rep>::max())) {
      return fail(op_status::OVERFLOW);
    }
  }
  return {static_cast<Rep>(rescaled), op_status::SUCCESS};
}

/**
 * @brief Decides whether a row should be decoded, shared by every cast path.
 *
 * A skipped row has its null bit cleared and its status recorded here. Zeroing its output element
 * is left to the caller, since the element type is not known here.
 *
 * @return True when the row's value blob should be decoded
 */
__device__ bool should_decode_row(size_type row, bitmask_type* d_null_mask, op_status* d_status)
{
  auto const is_valid = cudf::bit_is_set(d_null_mask, row);

  if (d_status == nullptr) { return is_valid; }

  if (d_status[row] != op_status::SUCCESS) {
    if (is_valid) { cudf::clear_bit(d_null_mask, row); }
    return false;
  }
  // Status column is always non-nullable, so ROW_NULL is what reports the cleared null bit.
  if (!is_valid) {
    d_status[row] = op_status::ROW_NULL;
    return false;
  }
  return true;
}

/**
 * @brief Where one trie slot's value was found within a row's value blob.
 *
 * An unresolved slot has size `invalid_slot_size`, and the slots below it report its `status`.
 */
constexpr size_type invalid_slot_size = -1;

struct slot_result {
  size_type src_offset;
  size_type size;
  op_status status;

  [[nodiscard]] __device__ bool is_valid() const { return size != invalid_slot_size; }
};

__device__ slot_result make_slot_result(device_span<uint8_t const> field,
                                        uint8_t const* val_base,
                                        op_status status)
{
  if (field.empty()) { return {0, invalid_slot_size, status}; }
  return {
    static_cast<size_type>(field.data() - val_base), static_cast<size_type>(field.size()), status};
}

// The span a slot located, or an empty span if it did not resolve
__device__ device_span<uint8_t const> slot_span(device_span<uint8_t const> val,
                                                slot_result const& result)
{
  if (!result.is_valid()) { return {}; }
  return val.subspan(result.src_offset, result.size);
}

// Temporary memory CUB's batched copy reserves per (path, row) pair
constexpr std::size_t copy_temp_bytes_per_pair = 24;
// Pairs per batched copy call, to cap its temporary memory
constexpr std::size_t max_pairs_per_copy = std::size_t{96} * 1024 * 1024 / copy_temp_bytes_per_pair;

// Index of `row` of path `path` in the per-path outputs, which are stored one path after another
CUDF_HOST_DEVICE constexpr int64_t flat_index(size_type path, size_type row, size_type num_rows)
{
  return static_cast<int64_t>(path) * num_rows + row;
}

// Spark's `Variant` constructor, which every `variant_get` runs on its input first, rejects these
// sizes with VARIANT_CONSTRUCTOR_SIZE_LIMIT
constexpr std::size_t spark_variant_size_limit = std::size_t{1} << 24;

// Whether a row passes the checks Spark's `Variant` constructor makes before any path step:
// non-empty metadata of version 1, and neither blob over the size limit
__device__ bool passes_variant_constructor_checks(device_span<uint8_t const> meta,
                                                  device_span<uint8_t const> val)
{
  return !meta.empty() && (meta[0] & 0x0F) == variant_version_v1 &&
         meta.size() <= spark_variant_size_limit && val.size() <= spark_variant_size_limit;
}

// One step of the path tree as the walk reads it: from a parent value to one of its children
struct trie_edge {
  size_type key_offset;  // Key bytes in `device_trie::key_chars` (key edges)
  size_type key_size;
  uint32_t key_prefix;    // `byte_prefix` of the key
  uint32_t key_flags;     // `key_flag_*` bits
  size_type array_index;  // Element index (index edges)
  size_type child;        // Parent index of the edge's node, or -1 if nothing continues past it
  size_type paths_begin;  // The input paths that end here: `path_indices[paths_begin, paths_end)`
  size_type paths_end;
};

// A value with children: its edges are `[edges_begin, edges_end)`, the key edges first
struct trie_parent {
  size_type edges_begin;
  size_type key_edges_end;
  size_type edges_end;
};

// The path tree as the walk reads it, once uploaded
struct device_trie {
  device_span<trie_parent const> parents;
  device_span<trie_edge const> edges;
  device_span<size_type const> path_indices;
  uint8_t const* key_chars;
};

/**
 * @brief Threads that walk one row together, from the most key children of any parent in the path
 * tree and the average size of a row's metadata, which grows with the keys its objects use.
 *
 * A row's serial work (its headers, its dictionary, the checks before each step) runs on every
 * lane of a group, so one thread per row wastes no lanes; but it keeps the most rows in flight, and
 * once their dictionaries and field lists no longer fit in L1 a wider group, which keeps fewer rows
 * in flight and splits a row's slots and key children among its lanes, is faster. Measured on an
 * RTX A5000 over 1 to 64 paths and 47k to 524k rows: one thread is fastest on Spark-written rows of
 * about 20 keys at up to 16 paths, four threads on rows of 30 to 60 keys and on Random User events,
 * eight from about 16 key children of objects that large or 24 of any object.
 */
int locate_group_size(size_type max_key_edges, double metadata_bytes_per_row)
{
  if (metadata_bytes_per_row <= 96 && max_key_edges <= 16) { return 1; }
  if (metadata_bytes_per_row <= 192 && max_key_edges <= 2) { return 2; }
  if (max_key_edges >= 24 || (max_key_edges >= 16 && metadata_bytes_per_row > 192)) { return 8; }
  return 4;
}

// Key edges a linear scan compares with each slot in one pass
constexpr size_type linear_scan_keys = 32;

// `ballot` over a walk group, for which a single thread is its own group
template <int group_size, typename Group>
__device__ uint32_t group_ballot(Group const& group, bool predicate)
{
  if constexpr (group_size == 1) {
    return predicate ? 1u : 0u;
  } else {
    return group.ballot(predicate);
  }
}

// Located values of the walk's parents are kept per group in shared memory up to this size per
// block, else in global scratch
constexpr std::size_t max_shared_scratch_bytes = std::size_t{16} * 1024;

// Global scratch is per group, so its grid is capped to keep the allocation independent of the row
// count, and its total is capped because the number of parents is bounded only by the paths
constexpr std::size_t max_global_scratch_bytes = std::size_t{32} * 1024 * 1024;

/**
 * @brief Resolves a whole tree of VARIANT paths in each row, recording each path's result.
 *
 * Each row is walked by one group of `group_size` threads (see `locate_group_size`). The tree's
 * parents are visited in breadth-first order, so each is located before it is visited, and all
 * children of a parent are resolved in one pass over it:
 *
 * - Object keys follow Spark's `Variant.getFieldByKey`. Below `binary_search_min_fields` fields
 *   the field slots are scanned in order and the first match wins, so that an out-of-range field id
 *   in any slot scanned before the match (or in any slot when the key is absent) is malformed, as
 *   Spark's `getMetadataKey` throws there; the lanes resolve `group_size` slots' keys at a time and
 *   compare them with every child key still looking. From that size on each child runs Spark's
 *   binary search on its own lane. Keys compare as Java strings (`compare_as_java`).
 * - Array indices, on the child's lane.
 *
 * A child of a parent that did not resolve reports the parent's status; a child of a primitive
 * whose type ID is in `unknown_type_mask` reports UNKNOWN_TYPE. A row that fails Spark's `Variant`
 * constructor checks is malformed on every path.
 *
 * Path `p`'s size and source offset for each row go to `d_sizes[p * num_rows + row]` and
 * `d_src_offsets`; null and unresolved rows get size 0 and are cleared in `d_null_masks[p]` when
 * masks are given. `d_statuses`, when not empty, receives each path's per-row status.
 *
 * @tparam group_size Threads that walk one row
 * @tparam min_blocks Resident blocks per SM the walk is compiled for, which bounds its registers
 * @tparam SharedScratch Keep the located parents in shared memory rather than `d_scratch`
 */
template <int group_size, int min_blocks, bool SharedScratch>
CUDF_KERNEL __launch_bounds__(block_size, min_blocks) void locate_variant_paths_kernel(
  cudf::lists_column_device_view metadata,
  cudf::lists_column_device_view values,
  device_trie trie,
  bitmask_type const* d_row_valid,
  size_type num_paths,
  device_span<size_type> d_sizes,
  device_span<size_type> d_src_offsets,
  device_span<bitmask_type* const> d_null_masks,  // empty when the caller rebuilds validity
  device_span<op_status* const> d_statuses,       // empty when no status was requested
  slot_result* d_scratch,
  uint64_t unknown_type_mask)
{
  static_assert(cudf::detail::warp_size % group_size == 0);
  constexpr int groups_per_block = block_size / group_size;

  auto const group =
    cooperative_groups::tiled_partition<group_size>(cooperative_groups::this_thread_block());
  auto const lane           = static_cast<int>(group.thread_rank());
  auto const group_in_block = static_cast<int>(threadIdx.x) / group_size;
  auto const first_group =
    static_cast<thread_index_type>(blockIdx.x) * groups_per_block + group_in_block;
  auto const num_groups  = static_cast<thread_index_type>(gridDim.x) * groups_per_block;
  auto const num_rows    = values.size();
  auto const num_parents = static_cast<size_type>(trie.parents.size());
  // The root is the whole value and needs no scratch
  auto const scratch_per_group = static_cast<thread_index_type>(num_parents - 1);

  extern __shared__ slot_result shared_scratch[];
  slot_result* const located = SharedScratch ? shared_scratch + group_in_block * scratch_per_group
                                             : d_scratch + first_group * scratch_per_group;

  for (auto row_idx = first_group; row_idx < num_rows; row_idx += num_groups) {
    auto const row = static_cast<size_type>(row_idx);

    auto const write_output = [&](size_type path, slot_result const& result) {
      auto const out = flat_index(path, row, num_rows);
      if (!d_statuses.empty()) { d_statuses[path][row] = result.status; }
      if (result.is_valid()) {
        d_sizes[out]       = result.size;
        d_src_offsets[out] = result.src_offset;
      } else {
        d_sizes[out]       = 0;
        d_src_offsets[out] = 0;
        if (!d_null_masks.empty()) { cudf::clear_bit(d_null_masks[path], row); }
      }
    };

    bool const row_valid = d_row_valid == nullptr || cudf::bit_is_set(d_row_valid, row);
    auto const row_data  = metadata_and_value_at(metadata, values, row);
    auto const meta      = row_data.first;
    auto const val       = row_data.second;
    if (!row_valid || !passes_variant_constructor_checks(meta, val)) {
      slot_result const failed{
        0, invalid_slot_size, row_valid ? op_status::MALFORMED_VARIANT : op_status::ROW_NULL};
      for (auto path = lane; path < num_paths; path += group_size) {
        write_output(path, failed);
      }
      continue;
    }

    // Records the result of one edge: the outputs of the paths ending there, and the located value
    // of a parent for its own visit. Run by the edge's lane
    auto const emit = [&](trie_edge const& edge, slot_result const& result) {
      for (auto i = edge.paths_begin; i < edge.paths_end; ++i) {
        write_output(trie.path_indices[i], result);
      }
      if (edge.child > 0) { located[edge.child - 1] = result; }
    };
    auto const emit_span = [&](trie_edge const& edge, device_span<uint8_t const> span) {
      // A zero-length value is not decodable, and a VARIANT null keeps its bytes
      if (span.empty()) {
        emit(edge, {0, invalid_slot_size, op_status::MALFORMED_VARIANT});
      } else {
        emit(
          edge,
          make_slot_result(span,
                           val.data(),
                           is_variant_null(span) ? op_status::VARIANT_NULL : op_status::SUCCESS));
      }
    };
    auto const fail_edges = [&](size_type begin, size_type end, op_status status) {
      for (auto e = begin + lane; e < end; e += group_size) {
        emit(trie.edges[e], {0, invalid_slot_size, status});
      }
    };

    // The dictionary is parsed once per row, on the first object that needs it
    cuda::std::optional<cuda::std::pair<metadata_dictionary, op_status>> dict;

    for (size_type p = 0; p < num_parents; ++p) {
      auto const parent_node = trie.parents[p];
      auto const parent      = p == 0
                                 ? slot_result{0, static_cast<size_type>(val.size()), op_status::SUCCESS}
                                 : located[p - 1];
      auto const parent_val  = slot_span(val, parent);
      auto const key_begin   = parent_node.edges_begin;
      auto const key_end     = parent_node.key_edges_end;
      auto const edges_end   = parent_node.edges_end;

      if (parent_val.empty()) {
        // A parent that did not resolve passes on its reason; an empty value blob is malformed
        fail_edges(key_begin,
                   edges_end,
                   p == 0 || parent.is_valid() ? op_status::MALFORMED_VARIANT : parent.status);
      } else if (is_masked_primitive(parent_val, unknown_type_mask)) {
        fail_edges(key_begin, edges_end, op_status::UNKNOWN_TYPE);
      } else if (decode_basic_type(parent_val[0]) == basic_type::ARRAY) {
        fail_edges(key_begin, key_end, op_status::MISSING_PATH);
        for (auto e = key_end + lane; e < edges_end; e += group_size) {
          auto const edge       = trie.edges[e];
          auto const [span, st] = locate_array_element(parent_val, edge.array_index);
          if (st == op_status::SUCCESS) {
            emit_span(edge, span);
          } else {
            emit(edge, {0, invalid_slot_size, st});
          }
        }
      } else if (decode_basic_type(parent_val[0]) != basic_type::OBJECT) {
        fail_edges(key_begin, edges_end, op_status::MISSING_PATH);
      } else {
        fail_edges(key_end, edges_end, op_status::MISSING_PATH);
        auto const [layout, layout_status] = parse_object_layout(parent_val);
        if (layout_status == op_status::SUCCESS && key_begin < key_end && !dict.has_value()) {
          dict = parse_metadata_dictionary(meta);
        }
        auto const status = layout_status != op_status::SUCCESS ? layout_status
                            : key_begin < key_end               ? dict->second
                                                                : op_status::SUCCESS;
        if (key_begin == key_end) {
          // No key children
        } else if (status != op_status::SUCCESS) {
          fail_edges(key_begin, key_end, status);
        } else if (layout.num_fields >= binary_search_min_fields) {
          for (auto e = key_begin + lane; e < key_end; e += group_size) {
            auto const edge = trie.edges[e];
            lookup_key const key{
              trie.key_chars + edge.key_offset, edge.key_size, edge.key_prefix, edge.key_flags};
            auto const [slot, st] =
              binary_search_field(layout, parent_val, dict->first, meta.data(), key);
            if (st != op_status::SUCCESS) {
              emit(edge, {0, invalid_slot_size, st});
              continue;
            }
            auto const [span, value_st] = object_field_value(layout, parent_val, slot);
            if (value_st == op_status::SUCCESS) {
              emit_span(edge, span);
            } else {
              emit(edge, {0, invalid_slot_size, value_st});
            }
          }
        } else {
          // Linear scan, in slot order. The group takes `group_size` slots at a time, each lane
          // resolving one slot's dictionary key, and compares them with every key edge still
          // looking (up to `linear_scan_keys` at a time). A key's first matching slot is its field;
          // a slot whose key Spark cannot read stops every key still looking there, and one that
          // cannot be compared with a key stops that key. The scan ends when no key is looking, so
          // slots past the last match are not read, as Spark does not read them either
          size_type my_edge  = -1;
          size_type my_slot  = -1;
          op_status my_state = op_status::MISSING_PATH;
          int queued         = 0;
          // Finishes the queued key edges, one per lane
          auto const finish = [&] {
            if (my_edge >= 0) {
              auto const& mine = trie.edges[my_edge];
              if (my_state != op_status::SUCCESS) {
                emit(mine, {0, invalid_slot_size, my_state});
              } else {
                auto const [span, value_st] = object_field_value(layout, parent_val, my_slot);
                if (value_st == op_status::SUCCESS) {
                  emit_span(mine, span);
                } else {
                  emit(mine, {0, invalid_slot_size, value_st});
                }
              }
              my_edge = -1;
            }
            queued = 0;
          };
          // Queues a key edge whose outcome is known on the next free lane
          auto const queue = [&](size_type e, size_type slot, op_status st) {
            if (lane == queued) {
              my_edge  = e;
              my_slot  = slot;
              my_state = st;
            }
            if (++queued == group_size) { finish(); }
          };
          for (auto batch = key_begin; batch < key_end; batch += linear_scan_keys) {
            auto const batch_keys = cuda::std::min(key_end - batch, size_type{linear_scan_keys});
            uint32_t looking =
              batch_keys == linear_scan_keys ? ~uint32_t{0} : (uint32_t{1} << batch_keys) - 1;
            for (size_type base = 0; base < layout.num_fields && looking != 0; base += group_size) {
              auto const slot     = base + lane;
              bool slot_named     = false;
              bool slot_bad       = false;
              size_type name_off  = 0;
              size_type name_size = 0;
              // The key's first bytes are read once a key of its size needs them
              bool has_prefix   = false;
              uint32_t name_pre = 0;
              if (slot < layout.num_fields) {
                auto const name = field_key(layout, parent_val, dict->first, meta.data(), slot);
                if (name.has_value()) {
                  slot_named = true;
                  name_off   = name->start;
                  name_size  = name->size;
                } else {
                  slot_bad = true;
                }
              }
              auto const bad = group_ballot<group_size>(group, slot_bad);
              for (auto rest = looking; rest != 0; rest &= rest - 1) {
                auto const j    = __ffs(rest) - 1;
                auto const edge = trie.edges[batch + j];
                lookup_key const key{
                  trie.key_chars + edge.key_offset, edge.key_size, edge.key_prefix, edge.key_flags};
                // Unless the key may equal an invalid dictionary key, equal keys have equal sizes
                int eq = 0;
                if (slot_named &&
                    (name_size == key.size || (key.flags & key_flag_has_replacement) != 0)) {
                  if (!has_prefix) {
                    name_pre   = byte_prefix(meta.data() + name_off, name_size);
                    has_prefix = true;
                  }
                  eq = equals_as_java(meta.data() + name_off, name_size, name_pre, key);
                }
                auto const matches = group_ballot<group_size>(group, eq == 1);
                auto const stops = bad | group_ballot<group_size>(group, eq == undecidable_compare);
                if (matches != 0 || stops != 0) {
                  auto const first_match = matches != 0 ? __ffs(matches) : 33;
                  auto const first_stop  = stops != 0 ? __ffs(stops) : 33;
                  if (first_stop < first_match) {
                    queue(batch + j, -1, op_status::MALFORMED_VARIANT);
                  } else {
                    queue(batch + j, base + first_match - 1, op_status::SUCCESS);
                  }
                  looking &= ~(uint32_t{1} << j);
                }
              }
            }
            for (auto rest = looking; rest != 0; rest &= rest - 1) {
              queue(batch + __ffs(rest) - 1, -1, op_status::MISSING_PATH);
            }
          }
          if (queued > 0) { finish(); }
        }
      }
      // The located children are read by other lanes when their own turn comes
      if constexpr (group_size > 1) { group.sync(); }
    }
  }
}

/**
 * @brief Adds the number of valid rows in each of `d_null_masks` to `d_valid_counts`.
 *
 * Each mask's words are spread over `blocks_per_path` consecutive blocks, so that a few long masks
 * still fill the GPU. The counts must start at zero, since every block adds its share to them.
 */
CUDF_KERNEL __launch_bounds__(block_size) void count_valid_rows_kernel(
  device_span<bitmask_type* const> d_null_masks,
  size_type num_rows,
  size_type words_per_path,
  size_type blocks_per_path,
  device_span<int64_t> d_valid_counts)
{
  auto constexpr bits_per_word = static_cast<size_type>(cudf::detail::size_in_bits<bitmask_type>());
  auto const block             = static_cast<size_type>(blockIdx.x);
  auto const path              = block / blocks_per_path;
  auto const* mask             = d_null_masks[path];
  size_type num_valid          = 0;
  for (auto word_idx = (block % blocks_per_path) * block_size + static_cast<size_type>(threadIdx.x);
       word_idx < words_per_path;
       word_idx += blocks_per_path * block_size) {
    auto word = mask[word_idx];
    // `create_null_mask(ALL_VALID)` sets the whole last word, including the bits past the last row,
    // so those have to come off before they are counted as valid rows
    auto const rows_in_word = num_rows - word_idx * bits_per_word;
    if (rows_in_word < bits_per_word) { word &= cuda::bitmask<bitmask_type>(0, rows_in_word); }
    num_valid += cuda::std::popcount(word);
  }

  using block_reduce = cub::BlockReduce<size_type, block_size>;
  __shared__ typename block_reduce::TempStorage temp_storage;
  auto const block_valid = block_reduce(temp_storage).Sum(num_valid);
  if (threadIdx.x == 0) {
    cuda::atomic_ref<int64_t, cuda::thread_scope_device>{d_valid_counts[path]}.fetch_add(
      block_valid, cuda::memory_order_relaxed);
  }
}

// Counts the valid rows of every mask in one launch
void count_valid_rows(device_span<bitmask_type* const> d_null_masks,
                      size_type num_rows,
                      device_span<int64_t> d_valid_counts,
                      cuda::stream_ref stream)
{
  constexpr size_type words_per_thread = 8;
  auto const words_per_path            = static_cast<size_type>(num_bitmask_words(num_rows));
  auto const blocks_per_path =
    cuda::ceil_div(words_per_path, static_cast<size_type>(block_size) * words_per_thread);
  auto const num_paths = static_cast<size_type>(d_null_masks.size());
  count_valid_rows_kernel<<<num_paths * blocks_per_path, block_size, 0, stream.get()>>>(
    d_null_masks, num_rows, words_per_path, blocks_per_path, d_valid_counts);
  CUDF_CUDA_TRY(cudaGetLastError());
}

/**
 * @brief Per-row kernel: decode each VARIANT value blob into a fixed-width primitive of type `T`.
 *
 * Writes the decoded value to `d_output[row]` for non-null rows whose blob is a variant primitive
 * whose physical type id matches `T` exactly (e.g. an int16 value does not decode into an int32
 * output, and a float32 value does not decode into a float64 output; there is no widening). Rows
 * that are null, or whose value is not an exact-width match for `T`, are marked null in
 * `d_null_mask` with an output of 0.
 */
// `d_status`, when present, is an in-out buffer: it is read as incoming status from a prior
// `get_variant_field` call (rows already marked non-success are propagated without decoding), then
// overwritten in place with the final per-row status. Callers with no real incoming status must
// pre-fill every row with `op_status::SUCCESS` before calling.
template <typename T>
CUDF_KERNEL __launch_bounds__(block_size) void cast_variant_primitive_kernel(
  cudf::lists_column_device_view values,
  device_span<T> d_output,
  bitmask_type* d_null_mask,
  op_status* d_status)  // nullptr when no status was requested
{
  auto const num_rows = static_cast<size_type>(d_output.size());
  auto const tid      = cudf::detail::grid_1d::global_thread_id<block_size>();
  auto const stride   = cudf::detail::grid_1d::grid_stride<block_size>();

  for (auto row = tid; row < num_rows; row += stride) {
    if (!should_decode_row(row, d_null_mask, d_status)) {
      d_output[row] = T{};
      continue;
    }

    auto const val     = list_row_span(values, row);
    auto const decoded = decode_primitive<T>(val);
    if (decoded.has_value()) {
      d_output[row] = *decoded;
      if (d_status != nullptr) { d_status[row] = op_status::SUCCESS; }
    } else {
      d_output[row] = T{};
      cudf::clear_bit(d_null_mask, row);
      if (d_status != nullptr) { d_status[row] = cast_status_for_primitive<T>(val); }
    }
  }
}

/**
 * @brief Per-row kernel: decode each VARIANT integer of any encoded width into `T`. A value that
 * does not fit `T` gives a null row with `OVERFLOW`. Same null and status protocol as
 * `cast_variant_primitive_kernel`.
 */
template <variant_int T>
CUDF_KERNEL __launch_bounds__(block_size) void cast_variant_any_width_integer_kernel(
  cudf::lists_column_device_view values,
  device_span<T> d_output,
  bitmask_type* d_null_mask,
  op_status* d_status)  // nullptr when no status was requested
{
  auto const num_rows = static_cast<size_type>(d_output.size());
  auto const tid      = cudf::detail::grid_1d::global_thread_id<block_size>();
  auto const stride   = cudf::detail::grid_1d::grid_stride<block_size>();

  for (auto row = tid; row < num_rows; row += stride) {
    if (!should_decode_row(row, d_null_mask, d_status)) {
      d_output[row] = T{};
      continue;
    }

    auto const val     = list_row_span(values, row);
    auto const decoded = decode_any_width_integer(val);
    if (decoded.has_value() && cuda::std::in_range<T>(*decoded)) {
      d_output[row] = static_cast<T>(*decoded);
      if (d_status != nullptr) { d_status[row] = op_status::SUCCESS; }
    } else {
      d_output[row] = T{};
      cudf::clear_bit(d_null_mask, row);
      if (d_status != nullptr) {
        d_status[row] =
          decoded.has_value() ? op_status::OVERFLOW : cast_status_for_any_width_integer(val);
      }
    }
  }
}

constexpr int num_variant_statuses = num_variant_operation_statuses;

// Each thread of `count_variant_statuses_kernel` counts this many rows on average, so that most
// of the counting happens in registers rather than in the block reductions
constexpr int status_rows_per_thread = 16;

/**
 * @brief Count the rows holding each status. Each thread counts its rows in registers, each block
 * sums its threads' counts, and one thread per block adds them to `d_counts`. A value that is not a
 * status is not counted, which the caller detects from the total.
 */
CUDF_KERNEL __launch_bounds__(block_size) void count_variant_statuses_kernel(
  device_span<uint8_t const> d_status, size_type* d_counts)
{
  using block_reduce = cub::BlockReduce<size_type, block_size>;
  __shared__ typename block_reduce::TempStorage temp_storage;

  auto const num_rows = static_cast<cudf::thread_index_type>(d_status.size());
  auto const tid      = cudf::detail::grid_1d::global_thread_id<block_size>();
  auto const stride   = cudf::detail::grid_1d::grid_stride<block_size>();

  cuda::std::array<size_type, num_variant_statuses> counts{};
  for (auto row = tid; row < num_rows; row += stride) {
    auto const status = d_status[row];
#pragma unroll
    for (int s = 0; s < num_variant_statuses; ++s) {
      counts[s] += (status == s);
    }
  }

#pragma unroll
  for (int s = 0; s < num_variant_statuses; ++s) {
    auto const block_count = block_reduce(temp_storage).Sum(counts[s]);
    if (threadIdx.x == 0 && block_count != 0) {
      cuda::atomic_ref<size_type, cuda::thread_scope_device>{d_counts[s]}.fetch_add(
        block_count, cuda::std::memory_order_relaxed);
    }
    // The reduction storage is reused for the next status
    __syncthreads();
  }
}

/**
 * @brief Per-row kernel: decode each VARIANT decimal value blob into a fixed-point representation
 * of type `Rep`, rescaled to `desired_scale`. Same null and status protocol as
 * `cast_variant_primitive_kernel`.
 */
template <typename Rep>
CUDF_KERNEL __launch_bounds__(block_size) void cast_variant_decimal_kernel(
  cudf::lists_column_device_view values,
  device_span<Rep> d_output,
  int desired_scale,
  bitmask_type* d_null_mask,
  op_status* d_status)  // nullptr when no status was requested
{
  auto const num_rows = static_cast<size_type>(d_output.size());
  auto const tid      = cudf::detail::grid_1d::global_thread_id<block_size>();
  auto const stride   = cudf::detail::grid_1d::grid_stride<block_size>();

  for (auto row = tid; row < num_rows; row += stride) {
    if (!should_decode_row(row, d_null_mask, d_status)) {
      d_output[row] = Rep{};
      continue;
    }

    auto const [value, status] = decode_decimal<Rep>(list_row_span(values, row), desired_scale);
    if (status == op_status::SUCCESS) {
      d_output[row] = value;
    } else {
      d_output[row] = Rep{};
      cudf::clear_bit(d_null_mask, row);
    }
    if (d_status != nullptr) { d_status[row] = status; }
  }
}

__device__ op_status cast_status_for_bool(device_span<uint8_t const> val)
{
  if (val.empty()) { return op_status::MALFORMED_VARIANT; }
  if (is_variant_null(val)) { return op_status::VARIANT_NULL; }
  if (decode_bool(val).has_value()) { return op_status::SUCCESS; }
  if (decode_basic_type(val[0]) != basic_type::PRIMITIVE) { return op_status::TYPE_MISMATCH; }
  // Boolean values carry no payload, so a BOOLEAN_TRUE/FALSE header can never be truncated;
  // decode_bool would have succeeded above.  Any remaining primitive ID is a type mismatch when
  // recognised, or malformed when not.
  auto const ptype = static_cast<primitive_type>(variant_value_header(val[0]));
  return is_recognized_primitive_type(ptype) ? op_status::TYPE_MISMATCH
                                             : op_status::MALFORMED_VARIANT;
}

__device__ op_status cast_status_for_string(device_span<uint8_t const> val)
{
  if (val.empty()) { return op_status::MALFORMED_VARIANT; }
  if (is_variant_null(val)) { return op_status::VARIANT_NULL; }
  if (decode_string(val).has_value()) { return op_status::SUCCESS; }
  auto const btype = decode_basic_type(val[0]);
  if (btype == basic_type::SHORT_STRING) { return op_status::MALFORMED_VARIANT; }
  if (btype == basic_type::PRIMITIVE) {
    auto const ptype = static_cast<primitive_type>(variant_value_header(val[0]));
    // LONG_STRING is a recognized string type whose payload was truncated.
    if (ptype == primitive_type::LONG_STRING) { return op_status::MALFORMED_VARIANT; }
    return is_recognized_primitive_type(ptype) ? op_status::TYPE_MISMATCH
                                               : op_status::MALFORMED_VARIANT;
  }
  // OBJECT, ARRAY, or other non-primitive basic types: well-formed, just not a string.
  return op_status::TYPE_MISMATCH;
}

/**
 * @brief Strings-children functor: decode each VARIANT value blob into a string.
 *
 * Used with `make_strings_children`, so it runs in two passes. On the sizing pass (`d_chars ==
 * nullptr`) it writes each decoded string's length to `d_sizes[row]`; on the write pass it copies
 * the decoded bytes to `d_chars` at `d_offsets[row]`. Rows that are null, or whose value does not
 * decode to a string, are marked null in `d_null_mask` with size 0.
 */
struct cast_variant_string_fn {
  cudf::lists_column_device_view d_values;
  bitmask_type* d_null_mask;
  size_type* d_sizes;
  char* d_chars;
  cudf::detail::input_offsetalator d_offsets;
  // In-out status tracking (optional: d_status non-null to enable; status is always non-nullable).
  // Read as incoming status from a prior `get_variant_field` call, then overwritten in place with
  // the final status on the sizing pass.
  op_status* d_status{nullptr};

  __device__ void operator()(size_type row)
  {
    // Status is only written on the sizing pass (d_chars == nullptr). On the writing pass the
    // null mask may already be cleared from the sizing pass, so we must not re-inspect it to
    // write status (that would misidentify a decode-failed row as a SQL-null row).
    bool const is_sizing_pass = (d_chars == nullptr);

    if (d_status) {
      // Status column is always non-nullable; row_null replaces the null bit.
      auto const s = d_status[row];
      if (s != op_status::SUCCESS) {
        if (is_sizing_pass) { d_sizes[row] = 0; }
        if (cudf::bit_is_set(d_null_mask, row)) { cudf::clear_bit(d_null_mask, row); }
        return;
      }
      if (!cudf::bit_is_set(d_null_mask, row)) {
        if (is_sizing_pass) {
          d_sizes[row]  = 0;
          d_status[row] = op_status::ROW_NULL;
        }
        return;
      }
    } else {
      if (!cudf::bit_is_set(d_null_mask, row)) {
        if (is_sizing_pass) { d_sizes[row] = 0; }
        return;
      }
    }

    auto const val = list_row_span(d_values, row);

    auto const str = decode_string(val);
    if (!str) {
      if (is_sizing_pass) { d_sizes[row] = 0; }
      cudf::clear_bit(d_null_mask, row);
      if (is_sizing_pass && d_status) { d_status[row] = cast_status_for_string(val); }
      return;
    }

    if (is_sizing_pass) {
      d_sizes[row] = str->size();
    } else {
      cuda::std::memcpy(d_chars + d_offsets[row], str->data(), str->size());
    }
    if (is_sizing_pass && d_status) { d_status[row] = op_status::SUCCESS; }
  }
};

void validate_variant_child(column_view const& child)
{
  CUDF_EXPECTS(child.type().id() == type_id::LIST,
               "VARIANT metadata/value column must be a list",
               std::invalid_argument);
  CUDF_EXPECTS(lists_column_view{child}.child().type().id() == type_id::UINT8,
               "VARIANT metadata/value column must be list<uint8>",
               std::invalid_argument);
}

// Statuses are written one per row of the input, in place, so the buffer has to line up with it.
// `input_name` names the column the row count must match, for the error message
void validate_status_column(std::optional<mutable_column_view> const& status,
                            size_type num_rows,
                            std::string_view input_name)
{
  if (!status.has_value()) { return; }
  CUDF_EXPECTS(!status->nullable(),
               "status column must not be nullable; use row_null for SQL-null rows",
               std::invalid_argument);
  CUDF_EXPECTS(
    status->type().id() == type_id::UINT8, "status column must be UINT8", std::invalid_argument);
  CUDF_EXPECTS(status->size() == num_rows,
               "status column must have the same number of rows as " + std::string{input_name},
               std::invalid_argument);
}

// The output types a VARIANT value can be decoded into, i.e. those `cast_variant` dispatches on
void validate_cast_type(data_type desired_type)
{
  switch (desired_type.id()) {
    case type_id::INT8:
    case type_id::INT16:
    case type_id::INT32:
    case type_id::INT64:
    case type_id::FLOAT32:
    case type_id::FLOAT64:
    case type_id::TIMESTAMP_MICROSECONDS:
    case type_id::TIMESTAMP_NANOSECONDS:
    case type_id::BOOL8:
    case type_id::STRING:
    case type_id::DECIMAL32:
    case type_id::DECIMAL64:
    case type_id::DECIMAL128: break;
    default:
      CUDF_FAIL("unsupported type for variant cast: " + cudf::type_to_name(desired_type),
                std::invalid_argument);
  }
}

// Copies the located value of every (path, row) pair, `Index` being wide enough to count them all.
// With `SkipFormatted`, a pair whose source offset is negative, a string that the fused decode
// formatted, is not copied
template <typename Index, bool SkipFormatted = false>
void copy_located_values(cudf::lists_column_device_view const& values,
                         device_span<size_type const> d_src_offsets,
                         device_span<size_type* const> d_offsets,
                         device_span<uint8_t* const> d_out,
                         size_type num_rows,
                         cuda::stream_ref stream,
                         cudf::memory_resources mr)
{
  auto const rows     = cuda::fast_mod_div<Index>{num_rows};
  auto const src_iter = cuda::make_transform_iterator(
    cuda::counting_iterator<Index>{0},
    cuda::proclaim_return_type<uint8_t const*>(
      [values, d_src = d_src_offsets.data(), rows] __device__(Index i) -> uint8_t const* {
        return values.child().template data<uint8_t>() +
               values.offset_at(static_cast<size_type>(i % rows)) + d_src[i];
      }));
  auto const dst_iter = cuda::make_transform_iterator(
    cuda::counting_iterator<Index>{0},
    cuda::proclaim_return_type<uint8_t*>(
      [d_off = d_offsets.data(), d_dst = d_out.data(), rows] __device__(Index i) -> uint8_t* {
        auto const path = i / rows;
        return d_dst[path] + d_off[path][i - path * static_cast<Index>(rows)];
      }));
  auto const size_iter = cuda::make_transform_iterator(
    cuda::counting_iterator<Index>{0},
    cuda::proclaim_return_type<size_type>(
      [d_off = d_offsets.data(), d_src = d_src_offsets.data(), rows] __device__(Index i) {
        if constexpr (SkipFormatted) {
          if (d_src[i] < 0) { return size_type{0}; }
        }
        auto const path    = i / rows;
        auto const* offset = d_off[path] + (i - path * static_cast<Index>(rows));
        return offset[1] - offset[0];
      }));
  // The copy reserves temporary memory for every pair it is given, so pairs are copied in chunks
  auto const num_pairs = d_src_offsets.size();
  for (std::size_t first = 0; first < num_pairs; first += max_pairs_per_copy) {
    auto const count = std::min(max_pairs_per_copy, num_pairs - first);
    auto const shift = static_cast<Index>(first);
    cudf::detail::batched_memcpy_async(
      src_iter + shift, dst_iter + shift, size_iter + shift, count, stream, mr);
  }
}

struct cast_variant_fn {
  cudf::lists_column_device_view values;
  size_type num_rows;
  data_type desired_type;
  bitmask_type* d_null_mask;
  cuda::device_buffer<cudf::bitmask_type> null_mask{
    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED)};
  cuda::stream_ref stream;
  cudf::memory_resources mr;
  // In-out status tracking; null when no status was requested.
  op_status* d_status{nullptr};

  template <variant_fixed_width T>
  std::unique_ptr<column> operator()()
  {
    rmm::device_buffer data{num_rows * sizeof(T), stream, mr.get_output_mr()};
    auto const grid = cudf::detail::grid_1d{num_rows, block_size};
    auto const d_out =
      device_span<T>{static_cast<T*>(data.data()), static_cast<std::size_t>(num_rows)};
    cast_variant_primitive_kernel<T>
      <<<grid.num_blocks, block_size, 0, stream.get()>>>(values, d_out, d_null_mask, d_status);
    CUDF_CUDA_TRY(cudaGetLastError());

    auto const null_count =
      num_rows - cudf::detail::count_set_bits(d_null_mask, 0, num_rows, stream);
    return std::make_unique<column>(desired_type,
                                    num_rows,
                                    std::move(data),
                                    null_count > 0
                                      ? std::move(null_mask)
                                      : cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED),
                                    null_count);
  }

  template <cudf::concepts::fixed_point T>
  std::unique_ptr<column> operator()()
  {
    using Rep = typename T::rep;
    rmm::device_buffer data{num_rows * sizeof(Rep), stream, mr.get_output_mr()};
    auto const grid = cudf::detail::grid_1d{num_rows, block_size};
    auto const d_out =
      device_span<Rep>{static_cast<Rep*>(data.data()), static_cast<std::size_t>(num_rows)};
    cast_variant_decimal_kernel<Rep><<<grid.num_blocks, block_size, 0, stream.get()>>>(
      values, d_out, desired_type.scale(), d_null_mask, d_status);
    CUDF_CUDA_TRY(cudaGetLastError());

    auto const null_count =
      num_rows - cudf::detail::count_set_bits(d_null_mask, 0, num_rows, stream);
    return std::make_unique<column>(desired_type,
                                    num_rows,
                                    std::move(data),
                                    null_count > 0
                                      ? std::move(null_mask)
                                      : cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED),
                                    null_count);
  }

  template <cudf::concepts::boolean T>
  std::unique_ptr<column> operator()()
  {
    rmm::device_buffer data{num_rows * sizeof(bool), stream, mr.get_output_mr()};

    auto* dp_s = d_status;

    thrust::for_each(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                     cuda::counting_iterator<size_type>(0),
                     cuda::counting_iterator<size_type>(num_rows),
                     [vals  = this->values,
                      d_out = static_cast<bool*>(data.data()),
                      dnm   = this->d_null_mask,
                      dp_s] __device__(size_type row) {
                       if (!should_decode_row(row, dnm, dp_s)) {
                         d_out[row] = false;
                         return;
                       }
                       // The row's null bit is still set here, so a failure can clear it unguarded.
                       auto const fail = [&](op_status s) {
                         d_out[row] = false;
                         cudf::clear_bit(dnm, row);
                         if (dp_s) { dp_s[row] = s; }
                       };
                       auto const val     = list_row_span(vals, row);
                       auto const decoded = decode_bool(val);
                       if (!decoded) { return fail(cast_status_for_bool(val)); }
                       d_out[row] = *decoded;
                       if (dp_s) { dp_s[row] = op_status::SUCCESS; }
                     });

    auto const null_count =
      num_rows - cudf::detail::count_set_bits(d_null_mask, 0, num_rows, stream);
    return std::make_unique<column>(desired_type,
                                    num_rows,
                                    std::move(data),
                                    null_count > 0
                                      ? std::move(null_mask)
                                      : cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED),
                                    null_count);
  }

  template <cudf::concepts::string_view T>
  std::unique_ptr<column> operator()()
  {
    cast_variant_string_fn fn{values, d_null_mask, nullptr, nullptr, {}, d_status};
    auto [offsets_column, chars] =
      cudf::strings::detail::make_strings_children(fn, num_rows, stream, mr);

    auto const null_count =
      num_rows - cudf::detail::count_set_bits(d_null_mask, 0, num_rows, stream);
    return make_strings_column(num_rows,
                               std::move(offsets_column),
                               chars.release(),
                               null_count,
                               null_count > 0
                                 ? std::move(null_mask)
                                 : cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  }

  template <typename T>
  std::unique_ptr<column> operator()()
    requires(not variant_castable<T>)
  {
    CUDF_FAIL("unsupported type for variant cast", std::invalid_argument);
  }
};

/**
 * @brief Classifies only the first (value_metadata) byte of enc; does not validate the remaining
 * payload. A recognized header returns its logical type even when the payload is truncated. Returns
 * nullopt for an empty blob or an unrecognized primitive type ID.
 */
__device__ cuda::std::optional<variant_logical_type> logical_type_of(device_span<uint8_t const> enc)
{
  if (enc.empty()) { return cuda::std::nullopt; }
  auto const value_metadata = enc[0];
  auto const btype          = decode_basic_type(value_metadata);

  if (btype == basic_type::SHORT_STRING) { return variant_logical_type::STRING; }
  if (btype == basic_type::OBJECT) { return variant_logical_type::OBJECT; }
  if (btype == basic_type::ARRAY) { return variant_logical_type::ARRAY; }

  switch (static_cast<primitive_type>(variant_value_header(value_metadata))) {
    case primitive_type::NULLVAL: return variant_logical_type::NULL_VALUE;
    case primitive_type::BOOLEAN_TRUE:
    case primitive_type::BOOLEAN_FALSE: return variant_logical_type::BOOLEAN;
    case primitive_type::INT8:
    case primitive_type::INT16:
    case primitive_type::INT32:
    case primitive_type::INT64: return variant_logical_type::LONG_VALUE;
    case primitive_type::FLOAT64: return variant_logical_type::DOUBLE_VALUE;
    case primitive_type::DECIMAL4:
    case primitive_type::DECIMAL8:
    case primitive_type::DECIMAL16: return variant_logical_type::DECIMAL;
    case primitive_type::DATE: return variant_logical_type::DATE;
    case primitive_type::TIMESTAMP_MICROS:
    case primitive_type::TIMESTAMP_NANOS: return variant_logical_type::TIMESTAMP;
    case primitive_type::TIMESTAMP_NTZ_MICROS:
    case primitive_type::TIMESTAMP_NTZ_NANOS: return variant_logical_type::TIMESTAMP_NTZ;
    case primitive_type::FLOAT32: return variant_logical_type::FLOAT_VALUE;
    case primitive_type::BINARY: return variant_logical_type::BINARY;
    case primitive_type::LONG_STRING: return variant_logical_type::STRING;
    case primitive_type::TIME_NTZ_MICROS: return variant_logical_type::TIME_NTZ;
    case primitive_type::UUID: return variant_logical_type::UUID;
    default: return cuda::std::nullopt;
  }
}

// Host arrays packed back to back, each aligned for its type, so that they reach the device with a
// single pinned allocation and copy; every pinned allocation synchronizes the stream
class staging_buffer {
 public:
  template <typename T>
  struct slice {
    std::size_t offset;
    std::size_t count;
  };

  // `host` must stay alive until `upload` returns
  template <typename T>
  slice<T> add(std::vector<T> const& host)
  {
    auto const offset = cudf::detail::round_up_safe(size_, alignof(T));
    // An empty vector's data() may be null, which is UB for memcpy even with zero bytes
    if (!host.empty()) { pieces_.push_back({offset, host.data(), host.size() * sizeof(T)}); }
    size_ = offset + host.size() * sizeof(T);
    return {offset, host.size()};
  }

  [[nodiscard]] rmm::device_uvector<std::byte> upload(cuda::stream_ref stream,
                                                      rmm::device_async_resource_ref temp_mr) const
  {
    auto host = cudf::detail::make_pinned_vector_async<std::byte>(size_, stream);
    for (auto const& piece : pieces_) {
      std::memcpy(host.data() + piece.offset, piece.data, piece.bytes);
    }
    return cudf::detail::make_device_uvector_async(host, stream, temp_mr);
  }

  template <typename T>
  [[nodiscard]] static device_span<T const> get(rmm::device_uvector<std::byte> const& device,
                                                slice<T> slice)
  {
    return {reinterpret_cast<T const*>(device.data() + slice.offset), slice.count};
  }

 private:
  struct piece {
    std::size_t offset;
    void const* data;
    std::size_t bytes;
  };
  std::vector<piece> pieces_;
  std::size_t size_ = 0;
};

void validate_variant_column(column_view const& variant_column)
{
  CUDF_EXPECTS(variant_column.type().id() == type_id::STRUCT,
               "VARIANT column must be struct type",
               std::invalid_argument);
  CUDF_EXPECTS(variant_column.num_children() >= 2,
               "VARIANT struct must have at least two children",
               std::invalid_argument);
  validate_variant_child(variant_column.child(0));
  validate_variant_child(variant_column.child(1));
}

// A variant column's metadata and value children as the device reads them, resolved with respect to
// any slice of the parent struct, and its row validity copied so that it is indexable by row
struct variant_device_input {
  column_view meta_view;
  column_view val_view;
  std::unique_ptr<column_device_view, std::function<void(column_device_view*)>> meta_device_view;
  std::unique_ptr<column_device_view, std::function<void(column_device_view*)>> val_device_view;
  cuda::device_buffer<bitmask_type> row_mask;

  variant_device_input(column_view const& variant_column,
                       cuda::stream_ref stream,
                       rmm::device_async_resource_ref temp_mr)
    : meta_view{structs_column_view{variant_column}.get_sliced_child(0, stream)},
      val_view{structs_column_view{variant_column}.get_sliced_child(1, stream)},
      meta_device_view{column_device_view::create(meta_view, stream)},
      val_device_view{column_device_view::create(val_view, stream)},
      row_mask{variant_column.nullable()
                 ? cudf::detail::copy_bitmask(variant_column, stream, temp_mr)
                 : cudf::detail::create_null_mask(0, mask_state::UNALLOCATED, stream, temp_mr)}
  {
  }

  [[nodiscard]] cudf::lists_column_device_view metadata() const
  {
    return cudf::lists_column_device_view{*meta_device_view};
  }
  [[nodiscard]] cudf::lists_column_device_view values() const
  {
    return cudf::lists_column_device_view{*val_device_view};
  }
  [[nodiscard]] bitmask_type const* row_valid() const { return row_mask.data(); }
};

// Whether `s` is well-formed UTF-8; the host twin of `is_valid_utf8`
bool is_valid_utf8_host(std::string_view s)
{
  auto const* const bytes = reinterpret_cast<uint8_t const*>(s.data());
  auto const len          = s.size();
  for (std::size_t i = 0; i < len;) {
    auto const c = bytes[i];
    if (c < 0x80) {
      ++i;
      continue;
    }
    std::size_t extra = 0;
    uint8_t lo        = 0x80;
    uint8_t hi        = 0xBF;
    if (c >= 0xC2 && c <= 0xDF) {
      extra = 1;
    } else if (c >= 0xE0 && c <= 0xEF) {
      extra = 2;
      if (c == 0xE0) { lo = 0xA0; }
      if (c == 0xED) { hi = 0x9F; }
    } else if (c >= 0xF0 && c <= 0xF4) {
      extra = 3;
      if (c == 0xF0) { lo = 0x90; }
      if (c == 0xF4) { hi = 0x8F; }
    } else {
      return false;
    }
    if (len - i <= extra || bytes[i + 1] < lo || bytes[i + 1] > hi) { return false; }
    for (std::size_t k = 2; k <= extra; ++k) {
      if ((bytes[i + k] & 0xC0) != 0x80) { return false; }
    }
    i += extra + 1;
  }
  return true;
}

// Builds the device form of a path tree in a staging buffer, keeping the host arrays alive until
// the upload, and finds them in the uploaded buffer
class trie_staging {
 public:
  trie_staging(detail::variant_path_trie const& trie, staging_buffer& staging)
  {
    auto const num_edges = trie.edge_steps.size();
    edges_.reserve(num_edges);
    for (std::size_t e = 0; e < num_edges; ++e) {
      auto const& step = trie.edge_steps[e];
      trie_edge edge{};
      edge.child       = trie.edge_child[e];
      edge.paths_begin = trie.path_offsets[e];
      edge.paths_end   = trie.path_offsets[e + 1];
      edge.array_index = -1;
      if (step.front() == '[') {
        // The path parser has checked that the index fits
        std::from_chars(step.data() + 1, step.data() + step.size() - 1, edge.array_index);
      } else {
        edge.key_offset = static_cast<size_type>(key_chars_.size());
        edge.key_size   = static_cast<size_type>(step.size());
        for (std::size_t i = 0; i < 4 && i < step.size(); ++i) {
          edge.key_prefix |= static_cast<uint32_t>(static_cast<uint8_t>(step[i])) << (8 * i);
        }
        if (is_valid_utf8_host(step)) { edge.key_flags |= key_flag_valid_utf8; }
        if (step.find("\xEF\xBF\xBD") != std::string::npos) {
          edge.key_flags |= key_flag_has_replacement;
        }
        key_chars_.insert(key_chars_.end(), step.begin(), step.end());
      }
      edges_.push_back(edge);
    }
    auto const num_parents = trie.parent_key_edges.size();
    parents_.reserve(num_parents);
    for (std::size_t p = 0; p < num_parents; ++p) {
      parents_.push_back({trie.parent_edges[p],
                          trie.parent_edges[p] + trie.parent_key_edges[p],
                          trie.parent_edges[p + 1]});
    }
    parents_slice_ = staging.add(parents_);
    edges_slice_   = staging.add(edges_);
    paths_slice_   = staging.add(trie.path_indices);
    chars_slice_   = staging.add(key_chars_);
  }

  // The most key edges of any parent
  [[nodiscard]] size_type max_key_edges() const
  {
    size_type most = 0;
    for (auto const& parent : parents_) {
      most = std::max(most, parent.key_edges_end - parent.edges_begin);
    }
    return most;
  }

  [[nodiscard]] device_trie get(rmm::device_uvector<std::byte> const& d_staged) const
  {
    return {staging_buffer::get(d_staged, parents_slice_),
            staging_buffer::get(d_staged, edges_slice_),
            staging_buffer::get(d_staged, paths_slice_),
            staging_buffer::get(d_staged, chars_slice_).data()};
  }

 private:
  std::vector<trie_parent> parents_;
  std::vector<trie_edge> edges_;
  std::vector<uint8_t> key_chars_;
  staging_buffer::slice<trie_parent> parents_slice_{};
  staging_buffer::slice<trie_edge> edges_slice_{};
  staging_buffer::slice<size_type> paths_slice_{};
  staging_buffer::slice<uint8_t> chars_slice_{};
};

// Launches `locate_variant_paths_kernel` with groups of `group_size` threads
template <int group_size, int min_blocks>
void launch_locate_variant_paths(variant_device_input const& input,
                                 device_trie const& trie,
                                 size_type num_paths,
                                 device_span<size_type> d_sizes,
                                 device_span<size_type> d_src_offsets,
                                 device_span<bitmask_type* const> d_null_masks,
                                 device_span<op_status* const> d_statuses,
                                 uint64_t unknown_type_mask,
                                 cuda::stream_ref stream,
                                 rmm::device_async_resource_ref temp_mr)
{
  constexpr int groups_per_block = block_size / group_size;
  auto const num_rows            = input.val_view.size();
  auto const scratch_per_block =
    static_cast<std::size_t>(groups_per_block) * (trie.parents.size() - 1) * sizeof(slot_result);
  bool const shared_scratch = scratch_per_block <= max_shared_scratch_bytes;
  auto const row_blocks =
    static_cast<std::size_t>(cudf::detail::div_rounding_up_safe(num_rows, groups_per_block));
  // Blocks that fit in the scratch budget, at least one however many parents there are
  auto const num_blocks =
    shared_scratch
      ? row_blocks
      : std::min(row_blocks,
                 std::max(std::size_t{1}, max_global_scratch_bytes / scratch_per_block));
  cuda::device_buffer<slot_result> d_scratch(
    stream,
    temp_mr,
    shared_scratch ? 0 : num_blocks * scratch_per_block / sizeof(slot_result),
    cuda::no_init);

  auto const launch = [&](auto shared) {
    constexpr bool use_shared = decltype(shared)::value;
    locate_variant_paths_kernel<group_size, min_blocks, use_shared>
      <<<static_cast<unsigned>(num_blocks),
         block_size,
         use_shared ? scratch_per_block : 0,
         stream.get()>>>(input.metadata(),
                         input.values(),
                         trie,
                         input.row_valid(),
                         num_paths,
                         d_sizes,
                         d_src_offsets,
                         d_null_masks,
                         d_statuses,
                         d_scratch.data(),
                         unknown_type_mask);
  };
  if (shared_scratch) {
    launch(cuda::std::true_type{});
  } else {
    launch(cuda::std::false_type{});
  }
  CUDF_CUDA_TRY(cudaGetLastError());
}

/**
 * @brief Resolves every path of the staged tree in every row with `locate_variant_paths_kernel`.
 *
 * Path `p`'s located size and source offset for each row go to `d_sizes[p * num_rows + row]` and
 * `d_src_offsets`; unresolved rows are cleared in `d_null_masks[p]` unless it is empty, and
 * `d_statuses`, when not empty, receives each path's per-row status. The group size comes from
 * `locate_group_size`, and the register bound of each from its measured best: one thread is
 * compiled for two resident blocks per SM, wider groups for three (80 registers).
 */
void locate_variant_paths(variant_device_input const& input,
                          trie_staging const& staged_trie,
                          rmm::device_uvector<std::byte> const& d_staged,
                          size_type num_paths,
                          device_span<size_type> d_sizes,
                          device_span<size_type> d_src_offsets,
                          device_span<bitmask_type* const> d_null_masks,
                          device_span<op_status* const> d_statuses,
                          uint64_t unknown_type_mask,
                          cuda::stream_ref stream,
                          rmm::device_async_resource_ref temp_mr)
{
  auto const trie = staged_trie.get(d_staged);
  auto const run  = [&]<int group_size, int min_blocks>() {
    launch_locate_variant_paths<group_size, min_blocks>(input,
                                                        trie,
                                                        num_paths,
                                                        d_sizes,
                                                        d_src_offsets,
                                                        d_null_masks,
                                                        d_statuses,
                                                        unknown_type_mask,
                                                        stream,
                                                        temp_mr);
  };
  auto const num_rows = input.val_view.size();
  auto const metadata_bytes_per_row =
    num_rows == 0
      ? 0.0
      : static_cast<double>(lists_column_view{input.meta_view}.child().size()) / num_rows;
  auto group = locate_group_size(staged_trie.max_key_edges(), metadata_bytes_per_row);
  // LIBCUDF_VARIANT_LOCATE_GROUP_SIZE, unless empty, forces the group size, for tests and tuning
  if (auto const* forced = std::getenv("LIBCUDF_VARIANT_LOCATE_GROUP_SIZE");
      forced != nullptr && forced[0] != '\0') {
    std::string_view const value{forced};
    auto const [end, error] = std::from_chars(value.data(), value.data() + value.size(), group);
    CUDF_EXPECTS(error == std::errc{} && end == value.data() + value.size() &&
                   (group == 1 || group == 2 || group == 4 || group == 8),
                 "LIBCUDF_VARIANT_LOCATE_GROUP_SIZE must be 1, 2, 4 or 8");
  }
  switch (group) {
    case 1: return run.template operator()<1, 2>();
    case 2: return run.template operator()<2, 3>();
    case 4: return run.template operator()<4, 3>();
    default: return run.template operator()<8, 3>();
  }
}

/**
 * @brief How the fused decode turns one path's located values into its output: the target type,
 * and for the integer targets whether every encoded width is accepted.
 */
enum class decode_kind : int32_t {
  STRING,
  INT8,
  INT16,
  INT32,
  INT64,
  ANY_WIDTH_INT8,
  ANY_WIDTH_INT16,
  ANY_WIDTH_INT32,
  ANY_WIDTH_INT64,
  FLOAT32,
  FLOAT64,
  TIMESTAMP_US,
  TIMESTAMP_NS,
  BOOL8,
  DECIMAL32,
  DECIMAL64,
  DECIMAL128,
};

decode_kind decode_kind_of(data_type type, bool any_width_integer)
{
  validate_cast_type(type);
  auto const id = type.id();
  if (any_width_integer) {
    switch (id) {
      case type_id::INT8: return decode_kind::ANY_WIDTH_INT8;
      case type_id::INT16: return decode_kind::ANY_WIDTH_INT16;
      case type_id::INT32: return decode_kind::ANY_WIDTH_INT32;
      case type_id::INT64: return decode_kind::ANY_WIDTH_INT64;
      default:
        CUDF_FAIL("any-width integer decoding needs a signed integer type, found " +
                    cudf::type_to_name(type),
                  std::invalid_argument);
    }
  }
  switch (id) {
    case type_id::STRING: return decode_kind::STRING;
    case type_id::INT8: return decode_kind::INT8;
    case type_id::INT16: return decode_kind::INT16;
    case type_id::INT32: return decode_kind::INT32;
    case type_id::INT64: return decode_kind::INT64;
    case type_id::FLOAT32: return decode_kind::FLOAT32;
    case type_id::FLOAT64: return decode_kind::FLOAT64;
    case type_id::TIMESTAMP_MICROSECONDS: return decode_kind::TIMESTAMP_US;
    case type_id::TIMESTAMP_NANOSECONDS: return decode_kind::TIMESTAMP_NS;
    case type_id::BOOL8: return decode_kind::BOOL8;
    case type_id::DECIMAL32: return decode_kind::DECIMAL32;
    case type_id::DECIMAL64: return decode_kind::DECIMAL64;
    default: return decode_kind::DECIMAL128;
  }
}

// One path's output as the fused decode writes it
struct path_decode_target {
  void* data;  // The typed output; unused for strings, whose payloads are copied afterwards
  decode_kind kind;
  int32_t scale;  // The decimal scale; unused otherwise
  bool try_cast;  // Whether a value stored as another type is converted as Spark's TRY cast does
  // The precision of a decimal path decoded as Spark's decimal of that precision and scale
  // `-scale`, or 0
  uint8_t precision;
};

// Per-path counters the fused decode accumulates: one per status, then the string bytes, then,
// when a path converts values, the strings it formats, then, when source types are asked for,
// the TYPE_MISMATCH rows of each stored type
constexpr int path_counters        = num_variant_statuses + 1;
constexpr int string_bytes_counter = num_variant_statuses;

struct counter_layout {
  int formatted_strings;  // The counter of formatted strings, or -1
  int source_types;       // The counter of the first stored type, or -1
  int size;               // The number of counters each path has
};

CUDF_HOST_DEVICE constexpr counter_layout make_counter_layout(bool source_types, bool try_cast)
{
  int const formatted = try_cast ? path_counters : -1;
  int const sources   = path_counters + (try_cast ? 1 : 0);
  return {formatted,
          source_types ? sources : -1,
          sources + (source_types ? num_variant_logical_types : 0)};
}

// Each thread of the fused decode handles about this many rows of a path, so that each block's
// reduction of its counters is amortized over many rows
constexpr int decode_rows_per_thread = 16;

// Decodes `val` into element `row` of a fixed-width output, as `cast_variant_primitive_kernel` does
template <variant_fixed_width T>
__device__ op_status decode_fixed_width_row(device_span<uint8_t const> val,
                                            void* data,
                                            size_type row)
{
  auto const decoded         = decode_primitive<T>(val);
  static_cast<T*>(data)[row] = decoded.value_or(T{});
  return decoded.has_value() ? op_status::SUCCESS : cast_status_for_primitive<T>(val);
}

// Decodes `val` as `cast_variant_any_width_integer_kernel` does
template <variant_int T>
__device__ op_status decode_any_width_row(device_span<uint8_t const> val, void* data, size_type row)
{
  auto const decoded = decode_any_width_integer(val);
  if (decoded.has_value() && cuda::std::in_range<T>(*decoded)) {
    static_cast<T*>(data)[row] = static_cast<T>(*decoded);
    return op_status::SUCCESS;
  }
  static_cast<T*>(data)[row] = T{};
  return decoded.has_value() ? op_status::OVERFLOW : cast_status_for_any_width_integer(val);
}

// Decodes `val` as `cast_variant_decimal_kernel` does
template <typename Rep>
__device__ op_status
decode_decimal_row(device_span<uint8_t const> val, void* data, size_type row, int scale)
{
  auto const [value, status]   = decode_decimal<Rep>(val, scale);
  static_cast<Rep*>(data)[row] = status == op_status::SUCCESS ? value : Rep{};
  return status;
}

// Decodes `val` as `cast_variant_fn` does for `BOOL8`
__device__ op_status decode_bool_row(device_span<uint8_t const> val, void* data, size_type row)
{
  auto const decoded            = decode_bool(val);
  static_cast<bool*>(data)[row] = decoded.value_or(false);
  return decoded.has_value() ? op_status::SUCCESS : cast_status_for_bool(val);
}

// Decodes the located value of a fixed-width path's row whose walk status is `SUCCESS`
__device__ op_status decode_located_row(path_decode_target const& target,
                                        device_span<uint8_t const> val,
                                        size_type row)
{
  switch (target.kind) {
    case decode_kind::INT8: return decode_fixed_width_row<int8_t>(val, target.data, row);
    case decode_kind::INT16: return decode_fixed_width_row<int16_t>(val, target.data, row);
    case decode_kind::INT32: return decode_fixed_width_row<int32_t>(val, target.data, row);
    case decode_kind::INT64: return decode_fixed_width_row<int64_t>(val, target.data, row);
    case decode_kind::ANY_WIDTH_INT8: return decode_any_width_row<int8_t>(val, target.data, row);
    case decode_kind::ANY_WIDTH_INT16: return decode_any_width_row<int16_t>(val, target.data, row);
    case decode_kind::ANY_WIDTH_INT32: return decode_any_width_row<int32_t>(val, target.data, row);
    case decode_kind::ANY_WIDTH_INT64: return decode_any_width_row<int64_t>(val, target.data, row);
    case decode_kind::FLOAT32: return decode_fixed_width_row<float>(val, target.data, row);
    case decode_kind::FLOAT64: return decode_fixed_width_row<double>(val, target.data, row);
    case decode_kind::TIMESTAMP_US:
      return decode_fixed_width_row<cudf::timestamp_us>(val, target.data, row);
    case decode_kind::TIMESTAMP_NS:
      return decode_fixed_width_row<cudf::timestamp_ns>(val, target.data, row);
    case decode_kind::BOOL8: return decode_bool_row(val, target.data, row);
    case decode_kind::DECIMAL32:
      return decode_decimal_row<int32_t>(val, target.data, row, target.scale);
    case decode_kind::DECIMAL64:
      return decode_decimal_row<int64_t>(val, target.data, row, target.scale);
    default: return decode_decimal_row<__int128_t>(val, target.data, row, target.scale);
  }
}

// Zeroes element `row` of a fixed-width output, as the casts do for every row they do not decode
__device__ void zero_output_row(path_decode_target const& target, size_type row)
{
  switch (target.kind) {
    case decode_kind::INT8:
    case decode_kind::ANY_WIDTH_INT8:
    case decode_kind::BOOL8: static_cast<int8_t*>(target.data)[row] = 0; break;
    case decode_kind::INT16:
    case decode_kind::ANY_WIDTH_INT16: static_cast<int16_t*>(target.data)[row] = 0; break;
    case decode_kind::INT32:
    case decode_kind::ANY_WIDTH_INT32:
    case decode_kind::FLOAT32:
    case decode_kind::DECIMAL32: static_cast<int32_t*>(target.data)[row] = 0; break;
    case decode_kind::DECIMAL128: static_cast<__int128_t*>(target.data)[row] = 0; break;
    default: static_cast<int64_t*>(target.data)[row] = 0; break;
  }
}

// A located value that a path flagged for Spark's TRY cast may convert, decoded as the type Spark
// gives its literal: every integer width as BIGINT, the decimal with its own precision and scale
struct try_cast_source {
  enum class kind : uint8_t {
    UNHANDLED,  // A type that is not converted natively
    MALFORMED,  // A type that would be converted, whose payload Spark could not read
    BOOLEAN,
    LONG,
    DOUBLE,  // Also a FLOAT, widened exactly
    DECIMAL,
    UUID,
  };
  kind type{kind::UNHANDLED};
  bool boolean{false};
  int64_t long_value{0};
  double double_value{0};
  __int128_t unscaled{0};
  int scale{0};
};

__device__ unsigned __int128 magnitude(__int128_t value)
{
  auto const bits = static_cast<unsigned __int128>(value);
  return value < 0 ? -bits : bits;
}

__device__ unsigned __int128 unsigned_pow10(int exp)
{
  return static_cast<unsigned __int128>(
    numeric::detail::ipow<__int128_t, numeric::Radix::BASE_10>(exp));
}

// Whether `value` fits in an `int64_t`, where 64-bit arithmetic can replace the slow 128-bit one
__device__ bool fits_int64(__int128_t value)
{
  return value >= cuda::std::numeric_limits<int64_t>::min() &&
         value <= cuda::std::numeric_limits<int64_t>::max();
}

/**
 * @brief Decodes `val` for the TRY cast, as Spark reads it to build the literal it casts. A value
 * whose payload Spark could not read is `MALFORMED`: a truncated payload, or a decimal that fails
 * the check Spark makes when it reads one (`VariantUtil.checkDecimal`: at most 9, 18 or 38 digits
 * and a scale no larger, for the 4, 8 and 16 byte widths).
 */
__device__ try_cast_source decode_try_cast_source(device_span<uint8_t const> val)
{
  using kind = try_cast_source::kind;
  try_cast_source src;
  if (val.empty()) { return src; }
  auto const btype = decode_basic_type(val[0]);
  if (btype != basic_type::PRIMITIVE) { return src; }
  auto const ptype     = static_cast<primitive_type>(variant_value_header(val[0]));
  auto const malformed = [&] {
    src.type = kind::MALFORMED;
    return src;
  };
  switch (ptype) {
    case primitive_type::BOOLEAN_TRUE:
    case primitive_type::BOOLEAN_FALSE:
      src.type    = kind::BOOLEAN;
      src.boolean = ptype == primitive_type::BOOLEAN_TRUE;
      return src;
    case primitive_type::INT8:
    case primitive_type::INT16:
    case primitive_type::INT32:
    case primitive_type::INT64: {
      auto const value = decode_any_width_integer(val);
      if (!value.has_value()) { return malformed(); }
      src.type       = kind::LONG;
      src.long_value = *value;
      return src;
    }
    case primitive_type::FLOAT64: {
      auto const value = decode_primitive<double>(val);
      if (!value.has_value()) { return malformed(); }
      src.type         = kind::DOUBLE;
      src.double_value = *value;
      return src;
    }
    case primitive_type::FLOAT32: {
      auto const value = decode_primitive<float>(val);
      if (!value.has_value()) { return malformed(); }
      src.type         = kind::DOUBLE;
      src.double_value = static_cast<double>(*value);
      return src;
    }
    case primitive_type::DECIMAL4:
    case primitive_type::DECIMAL8:
    case primitive_type::DECIMAL16: {
      auto const width = variant_decimal_unscaled_width(ptype);
      if (cuda::std::cmp_less(val.size(), variant_header_bytes + 1 + width)) { return malformed(); }
      int const scale           = val[variant_header_bytes];
      int const max_precision   = width == 4 ? 9 : (width == 8 ? 18 : 38);
      auto const* data          = val.data() + variant_header_bytes + 1;
      __int128_t const unscaled = width == 4   ? cudf::io::unaligned_load<int32_t>(data)
                                  : width == 8 ? cudf::io::unaligned_load<int64_t>(data)
                                               : cudf::io::unaligned_load<__int128_t>(data);
      // 10^9 and 10^18 fit in 64 bits; a 16-byte value is compared in 128 bits
      bool const too_many_digits =
        width == 16
          ? magnitude(unscaled) >= unsigned_pow10(max_precision)
          : static_cast<uint64_t>(magnitude(unscaled)) >=
              (width == 4 ? uint64_t{1'000'000'000} : uint64_t{1'000'000'000'000'000'000});
      if (scale > max_precision || too_many_digits) { return malformed(); }
      src.type     = kind::DECIMAL;
      src.unscaled = unscaled;
      src.scale    = scale;
      return src;
    }
    // Spark reads a UUID's payload only to print it, so `try_cast_to_string` checks its size
    case primitive_type::UUID: src.type = kind::UUID; return src;
    default: return src;
  }
}

// Drops the trailing fractional zeros of a decimal, as `BigDecimal.stripTrailingZeros` does for a
// nonnegative scale
__device__ void strip_trailing_zeros(__int128_t& unscaled, int& scale)
{
  if (unscaled == 0) {
    scale = 0;
    return;
  }
  if (fits_int64(unscaled)) {
    auto value = static_cast<int64_t>(unscaled);
    while (scale > 0 && value % 10 == 0) {
      value /= 10;
      --scale;
    }
    unscaled = value;
    return;
  }
  while (scale > 0 && unscaled % 10 == 0) {
    unscaled /= 10;
    --scale;
  }
}

// The largest power of ten a double holds exactly
constexpr int max_exact_pow10 = 22;

// 10^0 to 10^22, in constant memory: a table local to a function would be built on the stack at
// every call
__constant__ double exact_pow10_table[max_exact_pow10 + 1] = {
  1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,  1e8,  1e9,  1e10, 1e11,
  1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};

// 10^exp as a double, exactly, for `exp` in [0, 22]
__device__ double exact_pow10(int exp) { return exact_pow10_table[exp]; }

/**
 * @brief The correctly rounded `double` of a decimal, as `BigDecimal.doubleValue` gives it, when
 * it can be computed exactly here: after the trailing zeros are dropped, an integer in the
 * `int64_t` range (one rounding of an exact integer), or an unscaled value below 2^53 in magnitude
 * with a scale of at most 22 (one correctly rounded division of two exact `double`s); else nullopt
 */
__device__ cuda::std::optional<double> decimal_to_double(__int128_t unscaled, int scale)
{
  strip_trailing_zeros(unscaled, scale);
  if (scale == 0) {
    if (!fits_int64(unscaled)) { return cuda::std::nullopt; }
    return __ll2double_rn(static_cast<long long>(unscaled));
  }
  constexpr __int128_t max_exact = __int128_t{1} << 53;
  if (scale > max_exact_pow10 || unscaled >= max_exact || unscaled <= -max_exact) {
    return cuda::std::nullopt;
  }
  return __ddiv_rn(__ll2double_rn(static_cast<long long>(unscaled)), exact_pow10(scale));
}

/**
 * @brief The correctly rounded `float` of a decimal, as `BigDecimal.floatValue` gives it, when it
 * can be computed exactly here: an integer in the `int64_t` range (one rounding), or the `float`
 * of `decimal_to_double`'s result unless that `double` is exactly halfway between two `float`s and
 * was rounded (rounding twice can only differ from rounding once there); else nullopt
 */
__device__ cuda::std::optional<float> decimal_to_float(__int128_t unscaled, int scale)
{
  strip_trailing_zeros(unscaled, scale);
  if (scale == 0 && fits_int64(unscaled)) {
    return __ll2float_rn(static_cast<long long>(unscaled));
  }
  auto const as_double = decimal_to_double(unscaled, scale);
  if (!as_double.has_value()) { return cuda::std::nullopt; }
  auto const d = *as_double;
  auto const f = __double2float_rn(d);
  // Every decimal is below 10^38 in magnitude, so `f` is finite
  if (static_cast<double>(f) != d) {
    constexpr float inf = cuda::std::numeric_limits<float>::infinity();
    auto const other    = nextafterf(f, d > static_cast<double>(f) ? inf : -inf);
    if ((static_cast<double>(f) + static_cast<double>(other)) / 2 == d) {
      // `d` is a halfway point. When the division was exact it is the decimal itself, and rounding
      // it to nearest even is right; the fused multiply-add's residual is zero exactly then, since
      // the dividend and the divisor are exact doubles
      auto const residual =
        fma(d, exact_pow10(scale), -__ll2double_rn(static_cast<long long>(unscaled)));
      if (residual != 0) { return cuda::std::nullopt; }
    }
  }
  return f;
}

/**
 * @brief Spark's TRY cast of a `DOUBLE` (or a widened `FLOAT`) to an integer: null unless
 * `floor(v) <= MAX && ceil(v) >= MIN` for `INT` (`BIGINT` for `int64_t`), then the value truncated
 * toward zero (Java's `(long) v`, which gives `Long.MAX_VALUE` for 2^63), and for `SMALLINT` and
 * `TINYINT` null unless that `INT` fits
 */
template <variant_int T>
__device__ cuda::std::optional<T> double_to_integral(double value)
{
  if constexpr (cuda::std::is_same_v<T, int64_t>) {
    constexpr double two_63 = 9223372036854775808.0;
    if (!(floor(value) <= two_63 && ceil(value) >= -two_63)) { return cuda::std::nullopt; }
    if (value >= two_63) { return cuda::std::numeric_limits<int64_t>::max(); }
    return static_cast<int64_t>(value);
  } else {
    if (!(floor(value) <= 2147483647.0 && ceil(value) >= -2147483648.0)) {
      return cuda::std::nullopt;
    }
    auto const as_int = static_cast<int32_t>(value);
    if (!cuda::std::in_range<T>(as_int)) { return cuda::std::nullopt; }
    return static_cast<T>(as_int);
  }
}

/**
 * @brief Spark's TRY cast of a decimal to an integer. To `BIGINT` the value is truncated toward
 * zero (`BigDecimal.toBigInteger().longValueExact()`). To `INT`, `SMALLINT` and `TINYINT` Spark
 * (`Decimal.roundToInt`) converts the decimal to its correctly rounded `double` and then truncates
 * that as `double_to_integral` does. Truncating the `double` gives the truncated decimal `n`, or
 * `n + 1` in magnitude when the value lies within half a `double` unit below `n + 1`; that is
 * decided here exactly, for any precision and scale.
 */
template <variant_int T>
__device__ cuda::std::optional<T> decimal_to_integral(__int128_t unscaled, int scale)
{
  if constexpr (cuda::std::is_same_v<T, int64_t>) {
    auto const truncated = divide_pow10(unscaled, scale);
    if (!cuda::std::in_range<int64_t>(truncated)) { return cuda::std::nullopt; }
    return static_cast<int64_t>(truncated);
  } else {
    constexpr uint64_t two_31 = uint64_t{1} << 31;
    // The doubles just below `truncated + 1` are `2^(p - 53)` apart, `p` being the bit width of
    // `truncated`; the value rounds up to `truncated + 1` (an even double, so ties go up) when
    // `(divisor - fraction) / divisor <= 2^(p - 54)`
    auto const rounds_up = [](auto divisor, auto fraction, uint64_t truncated) {
      auto const shift = 54 - static_cast<int>(cuda::std::bit_width(truncated));
      return fraction != 0 && divisor - fraction <= (divisor >> shift);
    };
    auto const mag = magnitude(unscaled);
    uint64_t truncated{};
    // 10^19 is the largest power of ten in 64 bits
    if (mag <= cuda::std::numeric_limits<uint64_t>::max() && scale <= 19) {
      auto const small   = static_cast<uint64_t>(mag);
      auto const divisor = numeric::detail::ipow<uint64_t, numeric::Radix::BASE_10>(scale);
      truncated          = small / divisor;
      if (truncated > two_31) { return cuda::std::nullopt; }
      if (rounds_up(divisor, small % divisor, truncated)) { ++truncated; }
    } else {
      auto const divisor = unsigned_pow10(scale);
      auto const whole   = mag / divisor;
      if (whole > two_31) { return cuda::std::nullopt; }
      truncated = static_cast<uint64_t>(whole);
      if (rounds_up(divisor, mag % divisor, truncated)) { ++truncated; }
    }
    bool const negative = unscaled < 0;
    // floor(d) <= INT_MAX for a positive value, ceil(d) >= INT_MIN for a negative one
    if (truncated > (negative ? two_31 : two_31 - 1)) { return cuda::std::nullopt; }
    auto const value =
      negative ? -static_cast<int64_t>(truncated) : static_cast<int64_t>(truncated);
    if (!cuda::std::in_range<T>(value)) { return cuda::std::nullopt; }
    return static_cast<T>(value);
  }
}

// The status and output of a converted row whose output is a fixed-width `T`
template <typename T>
__device__ op_status store_converted(cuda::std::optional<T> value, void* data, size_type row)
{
  static_cast<T*>(data)[row] = value.value_or(T{});
  return value.has_value() ? op_status::SUCCESS : op_status::OVERFLOW;
}

// Spark's TRY cast of `src` to the integer `T`, or nullopt when the pair is not converted here
template <variant_int T>
__device__ cuda::std::optional<op_status> try_cast_to_integral(try_cast_source const& src,
                                                               void* data,
                                                               size_type row)
{
  using kind = try_cast_source::kind;
  switch (src.type) {
    case kind::BOOLEAN: return store_converted<T>(static_cast<T>(src.boolean ? 1 : 0), data, row);
    case kind::LONG:
      return store_converted<T>(cuda::std::in_range<T>(src.long_value)
                                  ? cuda::std::optional<T>{static_cast<T>(src.long_value)}
                                  : cuda::std::nullopt,
                                data,
                                row);
    case kind::DOUBLE:
      return store_converted<T>(double_to_integral<T>(src.double_value), data, row);
    case kind::DECIMAL:
      return store_converted<T>(decimal_to_integral<T>(src.unscaled, src.scale), data, row);
    default: return cuda::std::nullopt;
  }
}

/**
 * @brief Converts the value of a row that the plain decode found to be of another type, for a
 * fixed-width path flagged for Spark's TRY cast. Writes the output element and returns the
 * row's status: `SUCCESS`, `OVERFLOW` (Spark's cast gives null), `MALFORMED_VARIANT`, or
 * `TYPE_MISMATCH` when the pair is not converted here (the output is then zero).
 */
__device__ op_status try_cast_fixed_width_row(path_decode_target const& target,
                                              device_span<uint8_t const> val,
                                              size_type row)
{
  using kind     = try_cast_source::kind;
  auto const src = decode_try_cast_source(val);
  if (src.type == kind::MALFORMED) { return op_status::MALFORMED_VARIANT; }
  cuda::std::optional<op_status> status;
  switch (target.kind) {
    case decode_kind::INT8:
    case decode_kind::ANY_WIDTH_INT8:
      status = try_cast_to_integral<int8_t>(src, target.data, row);
      break;
    case decode_kind::INT16:
    case decode_kind::ANY_WIDTH_INT16:
      status = try_cast_to_integral<int16_t>(src, target.data, row);
      break;
    case decode_kind::INT32:
    case decode_kind::ANY_WIDTH_INT32:
      status = try_cast_to_integral<int32_t>(src, target.data, row);
      break;
    case decode_kind::INT64:
    case decode_kind::ANY_WIDTH_INT64:
      status = try_cast_to_integral<int64_t>(src, target.data, row);
      break;
    case decode_kind::BOOL8: {
      bool value = false;
      switch (src.type) {
        case kind::LONG: value = src.long_value != 0; break;
        // NaN is not zero, so it is true
        case kind::DOUBLE: value = src.double_value != 0; break;
        case kind::DECIMAL: value = src.unscaled != 0; break;
        default: return op_status::TYPE_MISMATCH;
      }
      status = store_converted<bool>(value, target.data, row);
      break;
    }
    case decode_kind::FLOAT64: {
      cuda::std::optional<double> value;
      switch (src.type) {
        case kind::BOOLEAN: value = src.boolean ? 1.0 : 0.0; break;
        case kind::LONG: value = __ll2double_rn(src.long_value); break;
        case kind::DOUBLE: value = src.double_value; break;  // A FLOAT, widened exactly
        case kind::DECIMAL:
          value = decimal_to_double(src.unscaled, src.scale);
          if (!value.has_value()) { return op_status::TYPE_MISMATCH; }
          break;
        default: return op_status::TYPE_MISMATCH;
      }
      status = store_converted<double>(value, target.data, row);
      break;
    }
    case decode_kind::FLOAT32: {
      cuda::std::optional<float> value;
      switch (src.type) {
        case kind::BOOLEAN: value = src.boolean ? 1.0f : 0.0f; break;
        case kind::LONG: value = __ll2float_rn(src.long_value); break;
        case kind::DOUBLE: value = __double2float_rn(src.double_value); break;
        case kind::DECIMAL:
          value = decimal_to_float(src.unscaled, src.scale);
          if (!value.has_value()) { return op_status::TYPE_MISMATCH; }
          break;
        default: return op_status::TYPE_MISMATCH;
      }
      status = store_converted<float>(value, target.data, row);
      break;
    }
    default: break;
  }
  return status.value_or(op_status::TYPE_MISMATCH);
}

// 10^0 to 10^19, in constant memory: a table local to a function would be built on the stack at
// every call
__constant__ uint64_t pow10_u64_table[20] = {1ULL,
                                             10ULL,
                                             100ULL,
                                             1'000ULL,
                                             10'000ULL,
                                             100'000ULL,
                                             1'000'000ULL,
                                             10'000'000ULL,
                                             100'000'000ULL,
                                             1'000'000'000ULL,
                                             10'000'000'000ULL,
                                             100'000'000'000ULL,
                                             1'000'000'000'000ULL,
                                             10'000'000'000'000ULL,
                                             100'000'000'000'000ULL,
                                             1'000'000'000'000'000ULL,
                                             10'000'000'000'000'000ULL,
                                             100'000'000'000'000'000ULL,
                                             1'000'000'000'000'000'000ULL,
                                             10'000'000'000'000'000'000ULL};

// 10^exp in 64 bits, for `exp` in [0, 19]
__device__ uint64_t pow10_u64(int exp) { return pow10_u64_table[exp]; }

// 10^exp for `exp` in [0, 38], with at most one 64-bit product
__device__ unsigned __int128 pow10_u128(int exp)
{
  constexpr int max_u64_exp = 19;
  if (exp <= max_u64_exp) { return pow10_u64(exp); }
  return static_cast<unsigned __int128>(pow10_u64(max_u64_exp)) * pow10_u64(exp - max_u64_exp);
}

/**
 * @brief Spark's `Decimal.changePrecision(precision, target_scale, ROUND_HALF_UP)` of the decimal
 * `unscaled * 10^-scale`, with `|unscaled| < 10^38` and `scale` in [0, 38]: the unscaled value at
 * `target_scale` (in [0, `precision`]), rounded half away from zero, or nullopt when it has more
 * than `precision` digits, where Spark's TRY cast gives null.
 *
 * Whether the result fits is decided by comparing the source with a power of ten before the result
 * is computed, so nothing overflows, and the result is a single multiplication or division by a
 * power of ten: in 64 bits whenever the operands fit (always for a 4 or 8 byte decimal or an
 * integer), since 128-bit division is a slow software sequence.
 */
__device__ cuda::std::optional<__int128_t> spark_rescale_decimal(__int128_t unscaled,
                                                                 int scale,
                                                                 int precision,
                                                                 int target_scale)
{
  constexpr int max_digits = 38;
  auto const mag           = magnitude(unscaled);
  unsigned __int128 result = 0;
  if (target_scale >= scale) {
    int const up = target_scale - scale;
    // `mag * 10^up < 10^precision` exactly when `mag < 10^(precision - up)`, and every `mag` is
    // below 10^38
    int const room = precision - up;
    if (mag != 0) {
      if (room <= 0 || (room < max_digits && mag >= pow10_u128(room))) {
        return cuda::std::nullopt;
      }
      // The product is below 10^precision
      result = precision <= max_int64_pow10
                 ? static_cast<unsigned __int128>(static_cast<uint64_t>(mag) * pow10_u64(up))
                 : mag * pow10_u128(up);
    }
  } else {
    int const down = scale - target_scale;
    // Rounding half up truncates `mag + 10^down / 2`, which is below 1.5 * 10^38 < 2^127
    auto const biased = mag + 5 * pow10_u128(down - 1);
    // `biased / 10^down < 10^precision` exactly when `biased < 10^(precision + down)`, which holds
    // for every `biased` once that power is past 10^38
    if (precision + down <= max_digits && biased >= pow10_u128(precision + down)) {
      return cuda::std::nullopt;
    }
    // A `biased` of 64 bits is at least 5 * 10^(down - 1), so `down` is at most 19 there
    result = biased <= cuda::std::numeric_limits<uint64_t>::max()
               ? static_cast<unsigned __int128>(static_cast<uint64_t>(biased) / pow10_u64(down))
               : biased / pow10_u128(down);
  }
  auto const value = static_cast<__int128_t>(result);
  return unscaled < 0 ? -value : value;
}

/**
 * @brief Decodes the located value of a decimal path with a Spark precision as Spark's
 * `try_variant_get` with that decimal type does: Spark reads a stored decimal (failing on one that
 * `VariantUtil.checkDecimal` rejects) and, with the path's `try_cast` flag, an integer (as BIGINT)
 * or a boolean, and casts it with a TRY cast (`Decimal.changePrecision` with `ROUND_HALF_UP`, null
 * on overflow). Writes the output element and returns `SUCCESS`, `OVERFLOW`, `MALFORMED_VARIANT`
 * for such a value that Spark cannot read (a truncated payload, or a decimal with too many digits
 * or too large a scale), or for any other value the status `cast_variant` gives it.
 */
template <typename Rep>
__device__ op_status spark_decimal_row(path_decode_target const& target,
                                       device_span<uint8_t const> val,
                                       size_type row)
{
  using kind      = try_cast_source::kind;
  auto* const out = static_cast<Rep*>(target.data);
  out[row]        = Rep{};
  auto const src  = decode_try_cast_source(val);
  __int128_t unscaled{};
  int scale = 0;
  switch (src.type) {
    case kind::DECIMAL:
      unscaled = src.unscaled;
      scale    = src.scale;
      break;
    case kind::LONG:
      if (!target.try_cast) { return op_status::TYPE_MISMATCH; }
      unscaled = src.long_value;
      break;
    case kind::BOOLEAN:
      if (!target.try_cast) { return op_status::TYPE_MISMATCH; }
      unscaled = src.boolean ? 1 : 0;
      break;
    case kind::MALFORMED: {
      // A primitive of a type that would be converted; other truncated values were not read
      auto const ptype     = static_cast<primitive_type>(variant_value_header(val[0]));
      bool const converted = variant_decimal_unscaled_width(ptype) != 0 ||
                             (target.try_cast && is_integer_primitive_type(ptype));
      return converted ? op_status::MALFORMED_VARIANT : op_status::TYPE_MISMATCH;
    }
    // Not a decimal, so `cast_variant` reads only the header
    default: return decode_decimal<Rep>(val, target.scale).second;
  }
  auto const rescaled = spark_rescale_decimal(unscaled, scale, target.precision, -target.scale);
  if (!rescaled.has_value()) { return op_status::OVERFLOW; }
  out[row] = static_cast<Rep>(*rescaled);
  return op_status::SUCCESS;
}

// Decodes the located value of a row of a decimal path with a Spark precision
__device__ op_status spark_decimal_located_row(path_decode_target const& target,
                                               device_span<uint8_t const> val,
                                               size_type row)
{
  switch (target.kind) {
    case decode_kind::DECIMAL32: return spark_decimal_row<int32_t>(target, val, row);
    case decode_kind::DECIMAL64: return spark_decimal_row<int64_t>(target, val, row);
    default: return spark_decimal_row<__int128_t>(target, val, row);
  }
}

// The number of decimal digits of `value`, at least 1
__device__ int decimal_digits(unsigned __int128 value)
{
  int digits = 1;
  while (value > cuda::std::numeric_limits<uint64_t>::max()) {
    value /= 10;
    ++digits;
  }
  for (auto small = static_cast<uint64_t>(value); small >= 10; small /= 10) {
    ++digits;
  }
  return digits;
}

/**
 * @brief Formats a decimal as Spark's TRY cast to `STRING` prints the decimal of a VARIANT: the
 * value with its trailing fractional zeros dropped (`Variant.getDecimal`), in plain notation
 * (`Decimal.toPlainString`, since the TRY cast prints decimals as ANSI casts do).
 *
 * @return The length; the characters are written to `out` unless it is null
 */
__device__ size_type format_decimal(__int128_t unscaled, int scale, char* out)
{
  strip_trailing_zeros(unscaled, scale);
  bool const negative = unscaled < 0;
  auto mag            = magnitude(unscaled);
  int const digits    = cuda::std::max(decimal_digits(mag), scale + 1);
  auto const length   = static_cast<size_type>(negative + digits + (scale > 0 ? 1 : 0));
  if (out == nullptr) { return length; }
  auto* p = out + length;
  for (int i = 0; i < digits; ++i) {
    if (i == scale && scale > 0) { *--p = '.'; }
    // 64-bit division once the value fits, since 128-bit division is a slow software sequence
    if (mag <= cuda::std::numeric_limits<uint64_t>::max()) {
      auto small = static_cast<uint64_t>(mag);
      *--p       = static_cast<char>('0' + small % 10);
      mag        = small / 10;
    } else {
      *--p = static_cast<char>('0' + static_cast<int>(mag % 10));
      mag /= 10;
    }
  }
  if (negative) { *--p = '-'; }
  return length;
}

// Formats an integer as `Long.toString` does; returns the length, writing to `out` unless null
__device__ size_type format_long(int64_t value, char* out)
{
  bool const negative = value < 0;
  auto mag   = negative ? uint64_t{0} - static_cast<uint64_t>(value) : static_cast<uint64_t>(value);
  int digits = 1;
  for (auto rest = mag; rest >= 10; rest /= 10) {
    ++digits;
  }
  auto const length = static_cast<size_type>(negative + digits);
  if (out == nullptr) { return length; }
  auto* p = out + length;
  for (int i = 0; i < digits; ++i) {
    *--p = static_cast<char>('0' + mag % 10);
    mag /= 10;
  }
  if (negative) { *--p = '-'; }
  return length;
}

// The payload of a UUID, and the length of its canonical text: 32 hexadecimal digits and 4 dashes
constexpr size_type uuid_bytes       = 16;
constexpr size_type uuid_text_length = 36;

// Formats the 16 big-endian bytes of a UUID as `java.util.UUID.toString` does
__device__ void format_uuid(uint8_t const* bytes, char* out)
{
  constexpr char hex[] = "0123456789abcdef";
  for (int i = 0; i < 16; ++i) {
    if (i == 4 || i == 6 || i == 8 || i == 10) { *out++ = '-'; }
    *out++ = hex[bytes[i] >> 4];
    *out++ = hex[bytes[i] & 0xf];
  }
}

/**
 * @brief Spark's TRY cast to `STRING` of a value that is not a string: its length, and its text
 * written to `out` unless it is null. The status is `SUCCESS`, `MALFORMED_VARIANT`, or
 * `TYPE_MISMATCH` when the value's type is not formatted here. With `FloatStrings`, a `DOUBLE`
 * or `FLOAT` is printed as Java 17's `Double.toString` or `Float.toString` prints it.
 */
template <bool FloatStrings = false>
__device__ cuda::std::pair<op_status, size_type> try_cast_to_string(device_span<uint8_t const> val,
                                                                    char* out)
{
  using kind = try_cast_source::kind;
  if constexpr (FloatStrings) {
    if (!val.empty() && decode_basic_type(val[0]) == basic_type::PRIMITIVE) {
      auto const ptype = static_cast<primitive_type>(variant_value_header(val[0]));
      if (ptype == primitive_type::FLOAT64) {
        auto const value = decode_primitive<double>(val);
        if (!value.has_value()) { return {op_status::MALFORMED_VARIANT, 0}; }
        return {op_status::SUCCESS, java17::double_to_string(*value, out)};
      }
      if (ptype == primitive_type::FLOAT32) {
        auto const value = decode_primitive<float>(val);
        if (!value.has_value()) { return {op_status::MALFORMED_VARIANT, 0}; }
        return {op_status::SUCCESS, java17::float_to_string(*value, out)};
      }
    }
  }
  auto const src = decode_try_cast_source(val);
  switch (src.type) {
    case kind::MALFORMED: return {op_status::MALFORMED_VARIANT, 0};
    case kind::BOOLEAN: {
      size_type const length = src.boolean ? 4 : 5;
      if (out != nullptr) { cuda::std::memcpy(out, src.boolean ? "true" : "false", length); }
      return {op_status::SUCCESS, length};
    }
    case kind::LONG: return {op_status::SUCCESS, format_long(src.long_value, out)};
    case kind::DECIMAL: return {op_status::SUCCESS, format_decimal(src.unscaled, src.scale, out)};
    case kind::UUID:
      if (cuda::std::cmp_less(val.size(), variant_header_bytes + uuid_bytes)) {
        return {op_status::MALFORMED_VARIANT, 0};
      }
      if (out != nullptr) { format_uuid(val.data() + variant_header_bytes, out); }
      return {op_status::SUCCESS, uuid_text_length};
    default: return {op_status::TYPE_MISMATCH, 0};
  }
}

/**
 * @brief Decodes the located value of every (path, row) pair into its final status and output.
 *
 * Each block handles rows of one path at a time (`blockIdx.y`). It reads the status the walk left
 * and overwrites it with the final status that `cast_variant`, or `cast_variant_integer` for an
 * any-width target, gives the row when passed that status, so a row is valid exactly when its
 * final status is `SUCCESS`. Each warp writes the null mask words of the rows it handles, so the
 * masks need no initialization.
 *
 * A fixed-width path's values are written to its typed output. A string path's located size and
 * source offset are replaced by the string's length (0 for a null row) and the offset of its
 * payload within the row's value, so that a scan and the batched copy produce the strings column.
 *
 * `d_counts[path * layout.size + s]`, `layout` being `make_counter_layout(SourceTypes,
 * TryCast)`, accumulates the rows of each status `s`, and slot `string_bytes_counter` the total
 * string length of a string path. The counts must start at zero.
 *
 * With `TryCast`, a path whose `try_cast` is set converts a row that the plain decode finds to be
 * of another type as Spark's TRY cast does (`try_cast_fixed_width_row`, `try_cast_to_string`). A
 * string formatted that way has its length in `d_sizes` and, in `d_src_offsets`, `-1 -` the offset
 * of its value within the row's value, so that the copy skips it and
 * `write_formatted_strings_kernel` writes it; slot `layout.formatted_strings` counts them.
 *
 * With `SparkDecimal` (which needs `TryCast`), a decimal path with a `precision` decodes every
 * located row as Spark's decimal of that precision (`spark_decimal_row`).
 *
 * With `FloatStrings` (which needs `TryCast`), a flagged string path also formats `DOUBLE` and
 * `FLOAT` values, as Java 17 prints them. That needs much more state per thread, so it is an
 * instance of its own, launched only when a call asks for it.
 *
 * With `SourceTypes`, each row of `d_source_types[path]` is set to the `variant_logical_type` of
 * the located value when the final status is `TYPE_MISMATCH`, else to `variant_no_source_type`,
 * and slot `layout.source_types + t` counts the `TYPE_MISMATCH` rows of stored type `t`.
 */
template <bool SourceTypes, bool TryCast, bool SparkDecimal = false, bool FloatStrings = false>
CUDF_KERNEL __launch_bounds__(block_size) void decode_located_values_kernel(
  cudf::lists_column_device_view values,
  device_span<path_decode_target const> targets,
  device_span<op_status* const> d_statuses,
  device_span<bitmask_type* const> d_null_masks,
  device_span<size_type> d_sizes,
  device_span<size_type> d_src_offsets,
  device_span<uint8_t* const> d_source_types,
  int64_t* d_counts)
{
  constexpr auto layout      = make_counter_layout(SourceTypes, TryCast);
  constexpr int num_counters = layout.size;

  auto const num_rows  = values.size();
  auto const num_paths = static_cast<size_type>(targets.size());
  auto const lane      = static_cast<thread_index_type>(threadIdx.x % cudf::detail::warp_size);
  auto const first_row = static_cast<thread_index_type>(blockIdx.x) * block_size + threadIdx.x;
  auto const stride    = static_cast<thread_index_type>(gridDim.x) * block_size;

  __shared__ int64_t block_counts[num_counters];

  for (auto path = static_cast<size_type>(blockIdx.y); path < num_paths;
       path += static_cast<size_type>(gridDim.y)) {
    auto const target    = targets[path];
    auto* const status   = d_statuses[path];
    auto* const mask     = d_null_masks[path];
    bool const is_string = target.kind == decode_kind::STRING;

    if (threadIdx.x < num_counters) { block_counts[threadIdx.x] = 0; }
    __syncthreads();

    cuda::std::array<size_type, num_variant_statuses> counts{};
    int64_t string_bytes                         = 0;
    [[maybe_unused]] size_type formatted_strings = 0;
    // A thread counts its TYPE_MISMATCH rows by stored type a run of one type at a time, so that
    // rows of one type, the usual case, cost one shared-memory add per thread and path
    [[maybe_unused]] uint8_t run_type     = variant_no_source_type;
    [[maybe_unused]] int32_t run_count    = 0;
    [[maybe_unused]] auto const flush_run = [&] {
      if (run_count > 0) {
        cuda::atomic_ref<int64_t, cuda::thread_scope_block>{
          block_counts[layout.source_types + run_type]}
          .fetch_add(run_count, cuda::std::memory_order_relaxed);
        run_count = 0;
      }
    };
    // Every lane of a warp runs the same iterations, since the warp's rows make up one mask word
    for (auto row = first_row; row - lane < num_rows; row += stride) {
      bool valid = false;
      if (row < num_rows) {
        auto const r   = static_cast<size_type>(row);
        auto const out = flat_index(path, r, num_rows);
        auto st        = status[r];
        // Only the decode below gives TYPE_MISMATCH, so only it can set a source type
        [[maybe_unused]] uint8_t source_type = variant_no_source_type;
        if (st == op_status::SUCCESS) {
          auto const row_val = list_row_span(values, r);
          auto const val     = row_val.subspan(d_src_offsets[out], d_sizes[out]);
          if (is_string) {
            auto const str = decode_string(val);
            if (str.has_value()) {
              d_sizes[out]       = static_cast<size_type>(str->size());
              d_src_offsets[out] = static_cast<size_type>(str->data() - row_val.data());
              string_bytes += static_cast<int64_t>(str->size());
            } else {
              d_sizes[out] = 0;
              st           = cast_status_for_string(val);
              if constexpr (TryCast) {
                if (target.try_cast && st == op_status::TYPE_MISMATCH) {
                  auto const [cast_status, length] = try_cast_to_string<FloatStrings>(val, nullptr);
                  st                               = cast_status;
                  if (st == op_status::SUCCESS) {
                    d_sizes[out]       = length;
                    d_src_offsets[out] = -1 - static_cast<size_type>(val.data() - row_val.data());
                    string_bytes += length;
                    ++formatted_strings;
                  }
                }
              }
            }
          } else if (SparkDecimal && target.precision != 0) {
            st = spark_decimal_located_row(target, val, r);
          } else {
            st = decode_located_row(target, val, r);
            if constexpr (TryCast) {
              if (target.try_cast && st == op_status::TYPE_MISMATCH) {
                st = try_cast_fixed_width_row(target, val, r);
              }
            }
          }
          if constexpr (SourceTypes) {
            if (st == op_status::TYPE_MISMATCH) {
              // A TYPE_MISMATCH value always has a recognized type
              auto const ltype = logical_type_of(val);
              if (ltype.has_value()) {
                source_type = static_cast<uint8_t>(*ltype);
                if (source_type != run_type) {
                  flush_run();
                  run_type = source_type;
                }
                ++run_count;
              }
            }
          }
        } else if (is_string) {
          d_sizes[out] = 0;
        } else {
          zero_output_row(target, r);
        }
        if constexpr (SourceTypes) { d_source_types[path][r] = source_type; }
        status[r] = st;
        valid     = st == op_status::SUCCESS;
#pragma unroll
        for (int s = 0; s < num_variant_statuses; ++s) {
          counts[s] += (static_cast<int>(st) == s);
        }
      }
      auto const word = __ballot_sync(0xffff'ffffu, valid);
      if (lane == 0) { mask[cudf::word_index(static_cast<size_type>(row))] = word; }
    }

    if constexpr (SourceTypes) { flush_run(); }
    // Each warp sums its counters, and one lane per warp adds them to the block's
#pragma unroll
    for (int s = 0; s < path_counters; ++s) {
      int64_t value = s < num_variant_statuses ? int64_t{counts[s]} : string_bytes;
      for (int offset = cudf::detail::warp_size / 2; offset > 0; offset /= 2) {
        value += __shfl_down_sync(0xffff'ffffu, value, offset);
      }
      if (lane == 0 && value != 0) {
        cuda::atomic_ref<int64_t, cuda::thread_scope_block>{block_counts[s]}.fetch_add(
          value, cuda::std::memory_order_relaxed);
      }
    }
    if constexpr (TryCast) {
      auto value = formatted_strings;
      for (int offset = cudf::detail::warp_size / 2; offset > 0; offset /= 2) {
        value += __shfl_down_sync(0xffff'ffffu, value, offset);
      }
      if (lane == 0 && value != 0) {
        cuda::atomic_ref<int64_t, cuda::thread_scope_block>{block_counts[layout.formatted_strings]}
          .fetch_add(value, cuda::std::memory_order_relaxed);
      }
    }
    __syncthreads();
    if (threadIdx.x < num_counters && block_counts[threadIdx.x] != 0) {
      cuda::atomic_ref<int64_t, cuda::thread_scope_device>{
        d_counts[static_cast<int64_t>(path) * num_counters + threadIdx.x]}
        .fetch_add(block_counts[threadIdx.x], cuda::std::memory_order_relaxed);
    }
    // The block's counters are reset for its next path only once they have all been read
    __syncthreads();
  }
}

// The string paths' sizes are scanned in groups of whole paths of at most this many sizes, since a
// scan counts its inputs in 32 bits
constexpr int64_t max_sizes_per_scan = int64_t{1} << 30;

/**
 * @brief For each of the first `num_string_paths` paths, records where its bytes start among the
 * bytes of its group of `paths_per_group` paths, and writes its last offset. A single thread runs
 * it, since there are few paths.
 */
CUDF_KERNEL void string_path_bases_kernel(int64_t const* d_counts,
                                          int num_counters,
                                          size_type num_string_paths,
                                          size_type paths_per_group,
                                          size_type num_rows,
                                          size_type* const* d_offsets,
                                          int64_t* d_bases)
{
  int64_t base = 0;
  for (size_type path = 0; path < num_string_paths; ++path) {
    if (path % paths_per_group == 0) { base = 0; }
    auto const total = d_counts[static_cast<int64_t>(path) * num_counters + string_bytes_counter];
    d_bases[path]    = base;
    // A total past size_type is rejected on the host before the column is returned
    d_offsets[path][num_rows] = static_cast<size_type>(total);
    base += total;
  }
}

/**
 * @brief Writes the strings that the fused decode formatted (those whose source offset it set
 * negative) into each string path's chars, at the offsets the scan produced. The copy of the other
 * strings skips them. `FloatStrings` must be the decode's.
 */
template <bool FloatStrings>
CUDF_KERNEL __launch_bounds__(block_size) void write_formatted_strings_kernel(
  cudf::lists_column_device_view values,
  device_span<size_type const> d_src_offsets,
  size_type* const* d_offsets,
  uint8_t* const* d_chars,
  size_type num_rows)
{
  auto const num_pairs = static_cast<int64_t>(d_src_offsets.size());
  for (auto i = cudf::detail::grid_1d::global_thread_id(); i < num_pairs;
       i += cudf::detail::grid_1d::grid_stride()) {
    auto const src = d_src_offsets[i];
    if (src >= 0) { continue; }
    auto const path  = static_cast<size_type>(i / num_rows);
    auto const row   = static_cast<size_type>(i % num_rows);
    auto const begin = d_offsets[path][row];
    // The source offset of a row that is not valid is never set, so only its size tells it apart
    if (d_offsets[path][row + 1] == begin) { continue; }
    auto const row_val = list_row_span(values, row);
    auto const offset  = static_cast<std::size_t>(-1 - src);
    auto const val     = row_val.subspan(offset, row_val.size() - offset);
    try_cast_to_string<FloatStrings>(val, reinterpret_cast<char*>(d_chars[path] + begin));
  }
}

// Writes element `i` of the scan of the string paths' sizes, which are stored one path after
// another, as row `i % num_rows` of path `i / num_rows`'s offsets
template <typename Index>
struct write_string_offset_fn {
  size_type* const* d_offsets;
  int64_t const* d_bases;
  cuda::fast_mod_div<Index> rows;

  __device__ void operator()(Index i, int64_t value) const
  {
    auto const path = static_cast<Index>(i / rows);
    auto const row  = i - path * static_cast<Index>(rows);
    // A path past size_type is rejected on the host before the column is returned
    d_offsets[path][row] = static_cast<size_type>(value - d_bases[path]);
  }
};

// Scans the sizes of the string paths into each path's offsets, one scan per group of
// `paths_per_group` paths (a single scan unless the paths are huge)
template <typename Index>
void scan_string_offsets(device_span<size_type const> d_sizes,
                         size_type num_rows,
                         size_type paths_per_group,
                         size_type* const* d_offsets,
                         int64_t const* d_bases,
                         cuda::stream_ref stream,
                         rmm::device_async_resource_ref temp_mr)
{
  auto const group_sizes = static_cast<int64_t>(paths_per_group) * num_rows;
  for (int64_t first = 0; first < static_cast<int64_t>(d_sizes.size()); first += group_sizes) {
    auto const count = std::min(group_sizes, static_cast<int64_t>(d_sizes.size()) - first);
    auto const out   = cuda::make_tabulate_output_iterator(
      write_string_offset_fn<Index>{d_offsets, d_bases, cuda::fast_mod_div<Index>{num_rows}},
      static_cast<Index>(first));
    thrust::exclusive_scan(rmm::exec_policy_nosync(stream, temp_mr),
                           d_sizes.begin() + first,
                           d_sizes.begin() + first + count,
                           out,
                           int64_t{0});
  }
}

}  // namespace

namespace detail {

std::unique_ptr<table> get_variant_fields(column_view const& variant_column,
                                          std::span<std::string_view const> paths,
                                          std::span<mutable_column_view const> statuses,
                                          cuda::stream_ref stream,
                                          cudf::memory_resources resources)
{
  auto const mr      = resources.get_output_mr();
  auto const temp_mr = resources.get_temporary_mr();

  validate_variant_column(variant_column);

  auto const num_paths = static_cast<size_type>(paths.size());
  auto const num_rows  = variant_column.size();

  // Validate the status columns even for empty inputs
  auto const want_status = !statuses.empty();
  CUDF_EXPECTS(!want_status || statuses.size() == paths.size(),
               "status columns must be empty or one per path",
               std::invalid_argument);
  for (auto const& status : statuses) {
    validate_status_column(status, num_rows, "variant_column");
  }

  if (num_paths == 0) { return std::make_unique<table>(std::vector<std::unique_ptr<column>>{}); }

  // Validate and merge the paths even for empty input columns
  auto const trie = build_variant_path_trie(paths);

  if (num_rows == 0) {
    std::vector<std::unique_ptr<column>> output(num_paths);
    std::ranges::generate(output, [] {
      return cudf::make_lists_column(0,
                                     make_empty_column(type_id::INT32),
                                     make_empty_column(type_id::UINT8),
                                     0,
                                     cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
    });
    return std::make_unique<table>(std::move(output));
  }

  variant_device_input const input{variant_column, stream, temp_mr};

  // Per-path outputs are contiguous, so each path's sizes can be scanned on their own. Only each
  // path has to fit in size_type, so the (path, row) index across all of them is 64-bit
  auto const num_outputs = static_cast<int64_t>(num_paths) * num_rows;
  cuda::device_buffer<size_type> d_sizes(stream, temp_mr, num_outputs, cuda::no_init);
  cuda::device_buffer<size_type> d_src_offsets(stream, temp_mr, num_outputs, cuda::no_init);

  // One null mask per output column, narrowed from all-valid by the walk, and each output's
  // offsets column, which the copy below finds through `d_offsets`
  std::vector<cuda::device_buffer<bitmask_type>> null_masks;
  std::vector<std::unique_ptr<column>> offsets_columns;
  null_masks.reserve(num_paths);
  offsets_columns.reserve(num_paths);
  for (size_type path_idx = 0; path_idx < num_paths; ++path_idx) {
    null_masks.push_back(cudf::create_null_mask(num_rows, mask_state::ALL_VALID, stream, mr));
    offsets_columns.push_back(make_numeric_column(
      data_type{type_id::INT32}, num_rows + 1, mask_state::UNALLOCATED, stream, mr));
  }

  // Everything the device reads from the host is staged with one copy
  std::vector<bitmask_type*> mask_ptrs;
  std::ranges::transform(
    null_masks, std::back_inserter(mask_ptrs), [](auto& mask) { return mask.data(); });
  std::vector<op_status*> status_ptrs;
  std::ranges::transform(
    statuses, std::back_inserter(status_ptrs), [](mutable_column_view const& status) {
      return reinterpret_cast<op_status*>(status.data<uint8_t>());
    });
  std::vector<size_type*> offsets_ptrs;
  std::ranges::transform(offsets_columns, std::back_inserter(offsets_ptrs), [](auto& column) {
    return column->mutable_view().template data<size_type>();
  });

  staging_buffer staging;
  trie_staging const staged_trie{trie, staging};
  auto const masks_slice    = staging.add(mask_ptrs);
  auto const statuses_slice = staging.add(status_ptrs);
  auto const offsets_slice  = staging.add(offsets_ptrs);
  auto const d_staged       = staging.upload(stream, temp_mr);
  auto const d_null_masks   = staging_buffer::get(d_staged, masks_slice);
  auto const d_statuses     = staging_buffer::get(d_staged, statuses_slice);
  auto const d_offsets      = staging_buffer::get(d_staged, offsets_slice);

  // Resolve the whole trie per row and compute the output sizes
  locate_variant_paths(input,
                       staged_trie,
                       d_staged,
                       num_paths,
                       d_sizes,
                       d_src_offsets,
                       d_null_masks,
                       d_statuses,
                       0,
                       stream,
                       temp_mr);

  // Byte totals and valid counts share a buffer, since each extra readback costs a synchronization
  auto d_path_counts = cudf::detail::make_zeroed_device_uvector_async<int64_t>(
    2 * static_cast<std::size_t>(num_paths), stream, temp_mr);
  auto const d_byte_totals  = device_span<int64_t>{d_path_counts}.first(num_paths);
  auto const d_valid_counts = device_span<int64_t>{d_path_counts}.last(num_paths);

  // One scan per path; `exclusive_scan_by_key` was slower once rows outnumber paths
  for (size_type path_idx = 0; path_idx < num_paths; ++path_idx) {
    // The scan takes one input per output; the extra trailing input is never read for its own
    // output element
    auto const path_sizes = cudf::detail::make_counting_transform_iterator(
      size_type{0},
      cuda::proclaim_return_type<size_type>(
        [sizes = d_sizes.data() + flat_index(path_idx, 0, num_rows), num_rows] __device__(
          size_type row) -> size_type { return row < num_rows ? sizes[row] : 0; }));
    // Offsets are narrowed to size_type on the way out while the scan accumulates in 64 bits, so
    // the total still reveals an overflow that the offsets themselves would have wrapped away
    auto const offsets_out =
      cudf::detail::make_sizes_to_offsets_iterator(offsets_ptrs[path_idx],
                                                   offsets_ptrs[path_idx] + num_rows + 1,
                                                   d_byte_totals.data() + path_idx);
    thrust::exclusive_scan(rmm::exec_policy_nosync(stream, temp_mr),
                           path_sizes,
                           path_sizes + num_rows + 1,
                           offsets_out,
                           int64_t{0});
  }

  count_valid_rows(d_null_masks, num_rows, d_valid_counts, stream);
  // The copy reads the sizes back from the offsets, so they are freed before the outputs grow
  d_sizes.destroy();

  auto const path_counts  = cudf::detail::make_pinned_vector(d_path_counts, stream);
  auto const byte_totals  = host_span<int64_t const>{path_counts}.first(num_paths);
  auto const valid_counts = host_span<int64_t const>{path_counts}.last(num_paths);

  // Allocate each path's output bytes now that its total is known
  std::vector<std::unique_ptr<column>> value_children;
  value_children.reserve(num_paths);
  auto h_out              = cudf::detail::make_pinned_vector_async<uint8_t*>(num_paths, stream);
  int64_t all_paths_bytes = 0;
  for (size_type path_idx = 0; path_idx < num_paths; ++path_idx) {
    auto const total_bytes = byte_totals[path_idx];
    CUDF_EXPECTS(total_bytes <= std::numeric_limits<size_type>::max(),
                 "VARIANT extracted bytes exceed cudf size_type limit",
                 std::overflow_error);
    auto value_child = make_numeric_column(data_type{type_id::UINT8},
                                           static_cast<size_type>(total_bytes),
                                           mask_state::UNALLOCATED,
                                           stream,
                                           mr);
    h_out[path_idx]  = value_child->mutable_view().data<uint8_t>();
    all_paths_bytes += total_bytes;
    value_children.push_back(std::move(value_child));
  }

  // Copy the located values of every (path, row) pair in one pass
  if (all_paths_bytes > 0) {
    auto const d_out = cudf::detail::make_device_uvector_async(h_out, stream, temp_mr);
    // 64-bit division costs the copy a few percent, so it is only paid when the index needs it
    if (num_outputs <= std::numeric_limits<size_type>::max()) {
      copy_located_values<size_type>(input.values(),
                                     d_src_offsets,
                                     d_offsets,
                                     d_out,
                                     num_rows,
                                     stream,
                                     resources.as_temporary());
    } else {
      copy_located_values<int64_t>(input.values(),
                                   d_src_offsets,
                                   d_offsets,
                                   d_out,
                                   num_rows,
                                   stream,
                                   resources.as_temporary());
    }
  }

  std::vector<std::unique_ptr<column>> output;
  output.reserve(num_paths);
  for (size_type path_idx = 0; path_idx < num_paths; ++path_idx) {
    auto const null_count = num_rows - static_cast<size_type>(valid_counts[path_idx]);
    output.push_back(make_lists_column(
      num_rows,
      std::move(offsets_columns[path_idx]),
      std::move(value_children[path_idx]),
      null_count,
      null_count > 0 ? std::move(null_masks[path_idx])
                     : cudf::detail::create_null_mask(0, mask_state::UNALLOCATED, stream, mr)));
  }

  return std::make_unique<table>(std::move(output));
}

std::unique_ptr<column> get_variant_field(column_view const& variant_column,
                                          std::string_view path,
                                          std::optional<mutable_column_view> status,
                                          cuda::stream_ref stream,
                                          cudf::memory_resources mr)
{
  std::array const paths{path};
  std::vector<mutable_column_view> statuses;
  if (status.has_value()) { statuses.push_back(*status); }
  return std::move(
    get_variant_fields(variant_column, paths, statuses, stream, mr)->release().front());
}

std::unique_ptr<column> cast_variant(column_view const& values,
                                     data_type desired_type,
                                     std::optional<mutable_column_view> status,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
{
  validate_variant_child(values);
  validate_cast_type(desired_type);

  size_type const num_rows = values.size();

  // Validate status before the empty-values fast path so callers always get
  // std::invalid_argument for a malformed status column, even when values is empty.
  validate_status_column(status, num_rows, "the values column");

  if (num_rows == 0) { return make_empty_column(desired_type); }

  auto val_device_view = column_device_view::create(values, stream);
  cudf::lists_column_device_view val_lists_device_view(*val_device_view);

  auto null_mask    = values.nullable()
                        ? cudf::detail::copy_bitmask(values, stream, mr)
                        : cudf::create_null_mask(num_rows, mask_state::ALL_VALID, stream, mr);
  auto* d_null_mask = null_mask.data();

  return cudf::type_dispatcher(
    desired_type,
    cast_variant_fn{
      val_lists_device_view,
      num_rows,
      desired_type,
      d_null_mask,
      std::move(null_mask),
      stream,
      mr,
      status.has_value() ? reinterpret_cast<op_status*>(status->data<uint8_t>()) : nullptr});
}

std::unique_ptr<column> cast_variant_integer(column_view const& values,
                                             data_type desired_type,
                                             std::optional<mutable_column_view> status,
                                             cuda::stream_ref stream,
                                             cudf::memory_resources mr)
{
  validate_variant_child(values);
  auto const id = desired_type.id();
  CUDF_EXPECTS(
    id == type_id::INT8 || id == type_id::INT16 || id == type_id::INT32 || id == type_id::INT64,
    "unsupported type for variant integer cast: " + cudf::type_to_name(desired_type),
    std::invalid_argument);

  size_type const num_rows = values.size();
  validate_status_column(status, num_rows, "the values column");
  if (num_rows == 0) { return make_empty_column(desired_type); }

  auto val_device_view = column_device_view::create(values, stream);
  cudf::lists_column_device_view val_lists_device_view(*val_device_view);

  auto null_mask    = values.nullable()
                        ? cudf::detail::copy_bitmask(values, stream, mr)
                        : cudf::create_null_mask(num_rows, mask_state::ALL_VALID, stream, mr);
  auto* d_null_mask = null_mask.data();
  auto* d_status =
    status.has_value() ? reinterpret_cast<op_status*>(status->data<uint8_t>()) : nullptr;

  auto const decode = [&]<typename T>() {
    rmm::device_buffer data{num_rows * sizeof(T), stream, mr.get_output_mr()};
    auto const grid = cudf::detail::grid_1d{num_rows, block_size};
    auto const d_out =
      device_span<T>{static_cast<T*>(data.data()), static_cast<std::size_t>(num_rows)};
    cast_variant_any_width_integer_kernel<T><<<grid.num_blocks, block_size, 0, stream.get()>>>(
      val_lists_device_view, d_out, d_null_mask, d_status);
    CUDF_CUDA_TRY(cudaGetLastError());
    return data;
  };
  auto data = [&] {
    switch (id) {
      case type_id::INT8: return decode.template operator()<int8_t>();
      case type_id::INT16: return decode.template operator()<int16_t>();
      case type_id::INT32: return decode.template operator()<int32_t>();
      default: return decode.template operator()<int64_t>();
    }
  }();

  auto const null_count = num_rows - cudf::detail::count_set_bits(d_null_mask, 0, num_rows, stream);
  return std::make_unique<column>(desired_type,
                                  num_rows,
                                  std::move(data),
                                  null_count > 0
                                    ? std::move(null_mask)
                                    : cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED),
                                  null_count);
}

std::vector<size_type> count_variant_statuses(column_view const& status, cuda::stream_ref stream)
{
  CUDF_EXPECTS(!status.nullable(),
               "status column must not be nullable; use row_null for SQL-null rows",
               std::invalid_argument);
  CUDF_EXPECTS(
    status.type().id() == type_id::UINT8, "status column must be UINT8", std::invalid_argument);

  size_type const num_rows = status.size();
  if (num_rows == 0) { return std::vector<size_type>(num_variant_statuses, 0); }

  auto d_counts = cudf::detail::make_zeroed_device_uvector_async<size_type>(
    num_variant_statuses, stream, cudf::get_current_device_resource_ref());
  auto const rows_per_block = block_size * status_rows_per_thread;
  auto const num_blocks     = cudf::detail::div_rounding_up_safe(num_rows, rows_per_block);
  count_variant_statuses_kernel<<<num_blocks, block_size, 0, stream.get()>>>(
    device_span<uint8_t const>{status.data<uint8_t>(), static_cast<std::size_t>(num_rows)},
    d_counts.data());
  CUDF_CUDA_TRY(cudaGetLastError());

  auto counts       = cudf::detail::make_std_vector(d_counts, stream);
  auto const totals = std::accumulate(counts.begin(), counts.end(), int64_t{0});
  CUDF_EXPECTS(totals == num_rows,
               "status column holds a value that is not a variant_operation_status",
               std::invalid_argument);
  return counts;
}

std::unique_ptr<table> extract_variant_fields(column_view const& variant_column,
                                              std::span<std::string_view const> paths,
                                              std::span<data_type const> desired_types,
                                              std::span<mutable_column_view const> statuses,
                                              cuda::stream_ref stream,
                                              cudf::memory_resources resources)
{
  CUDF_EXPECTS(paths.size() == desired_types.size(),
               "VARIANT paths and desired types must have the same size",
               std::invalid_argument);

  for (auto const desired_type : desired_types) {
    validate_cast_type(desired_type);
  }

  auto const want_status = !statuses.empty();
  // Each path's status is filled by the walk, then read back by that path's cast as incoming status
  // and overwritten in place with the final status
  auto const values =
    get_variant_fields(variant_column, paths, statuses, stream, resources.as_temporary());

  std::vector<std::unique_ptr<column>> output;
  output.reserve(paths.size());
  for (size_type path_idx = 0; path_idx < values->num_columns(); ++path_idx) {
    output.push_back(cast_variant(values->get_column(path_idx).view(),
                                  desired_types[path_idx],
                                  want_status ? std::optional{statuses[path_idx]} : std::nullopt,
                                  stream,
                                  resources.get_output_mr()));
  }
  return std::make_unique<table>(std::move(output));
}

extracted_variant_fields extract_typed_variant_fields(column_view const& variant_column,
                                                      std::span<std::string_view const> paths,
                                                      std::span<data_type const> desired_types,
                                                      extract_variant_fields_options const& options,
                                                      cuda::stream_ref stream,
                                                      cudf::memory_resources resources)
{
  auto const mr      = resources.get_output_mr();
  auto const temp_mr = resources.get_temporary_mr();

  validate_variant_column(variant_column);
  CUDF_EXPECTS(paths.size() == desired_types.size(),
               "VARIANT paths and desired types must have the same size",
               std::invalid_argument);
  CUDF_EXPECTS(
    options.any_width_integer.empty() || options.any_width_integer.size() == paths.size(),
    "any-width integer flags must be empty or one per path",
    std::invalid_argument);
  CUDF_EXPECTS(options.spark_try_cast.empty() || options.spark_try_cast.size() == paths.size(),
               "Spark TRY cast flags must be empty or one per path",
               std::invalid_argument);
  CUDF_EXPECTS(options.spark_decimal_precisions.empty() ||
                 options.spark_decimal_precisions.size() == paths.size(),
               "Spark decimal precisions must be empty or one per path",
               std::invalid_argument);
  CUDF_EXPECTS(options.spark_float_to_string == spark_float_to_string_format::NONE ||
                 options.spark_float_to_string == spark_float_to_string_format::JAVA17,
               "invalid Spark float to string format",
               std::invalid_argument);

  auto const num_paths = static_cast<size_type>(paths.size());
  auto const num_rows  = variant_column.size();

  std::vector<decode_kind> kinds(num_paths);
  std::vector<bool> try_cast(num_paths, false);
  std::vector<uint8_t> precisions(num_paths, 0);
  for (size_type path_idx = 0; path_idx < num_paths; ++path_idx) {
    auto const type = desired_types[path_idx];
    kinds[path_idx] = decode_kind_of(
      type, !options.any_width_integer.empty() && options.any_width_integer[path_idx]);
    try_cast[path_idx] = !options.spark_try_cast.empty() && options.spark_try_cast[path_idx];
    auto const precision =
      options.spark_decimal_precisions.empty() ? 0 : options.spark_decimal_precisions[path_idx];
    if (precision != 0) {
      auto const max_precision = type.id() == type_id::DECIMAL32    ? max_int32_pow10
                                 : type.id() == type_id::DECIMAL64  ? max_int64_pow10
                                 : type.id() == type_id::DECIMAL128 ? max_int128_pow10
                                                                    : 0;
      CUDF_EXPECTS(
        max_precision != 0,
        "a Spark decimal precision needs a decimal type, found " + cudf::type_to_name(type),
        std::invalid_argument);
      CUDF_EXPECTS(precision >= 1 && precision <= max_precision && type.scale() <= 0 &&
                     -type.scale() <= precision,
                   "invalid Spark decimal precision " + std::to_string(precision) + " for " +
                     cudf::type_to_name(type) + " of scale " + std::to_string(type.scale()),
                   std::invalid_argument);
      precisions[path_idx] = static_cast<uint8_t>(precision);
    }
    if (try_cast[path_idx]) {
      switch (type.id()) {
        case type_id::BOOL8:
        case type_id::INT8:
        case type_id::INT16:
        case type_id::INT32:
        case type_id::INT64:
        case type_id::FLOAT32:
        case type_id::FLOAT64:
        case type_id::STRING: break;
        case type_id::DECIMAL32:
        case type_id::DECIMAL64:
        case type_id::DECIMAL128:
          if (precision != 0) { break; }
          [[fallthrough]];
        default:
          CUDF_FAIL(
            "Spark TRY cast flags need a BOOL8, integer, float or STRING type, or a decimal type "
            "with a Spark decimal precision, found " +
              cudf::type_to_name(type),
            std::invalid_argument);
      }
    }
  }
  // Spark decimal paths use the decode with the conversions, in an instance of its own
  bool const any_spark_decimal = std::ranges::any_of(precisions, [](auto p) { return p != 0; });
  bool const any_try_cast = std::ranges::any_of(try_cast, std::identity{}) || any_spark_decimal;
  // Java 17's text of DOUBLE and FLOAT values, for the flagged string paths
  bool float_strings = false;
  if (options.spark_float_to_string == spark_float_to_string_format::JAVA17) {
    for (size_type path_idx = 0; path_idx < num_paths; ++path_idx) {
      float_strings |= try_cast[path_idx] && kinds[path_idx] == decode_kind::STRING;
    }
  }

  extracted_variant_fields result;
  result.status_counts.resize(num_paths);
  if (options.return_source_types) { result.source_type_counts.resize(num_paths); }
  if (num_paths == 0) {
    result.columns = std::make_unique<table>(std::vector<std::unique_ptr<column>>{});
    return result;
  }

  // Validate and merge the paths even for empty input columns
  auto trie = build_variant_path_trie(paths);

  if (num_rows == 0) {
    std::vector<std::unique_ptr<column>> output;
    for (auto const type : desired_types) {
      output.push_back(make_empty_column(type));
      if (options.return_statuses) {
        result.statuses.push_back(make_empty_column(data_type{type_id::UINT8}));
      }
      if (options.return_source_types) {
        result.source_types.push_back(make_empty_column(data_type{type_id::UINT8}));
      }
    }
    result.columns = std::make_unique<table>(std::move(output));
    return result;
  }

  // The paths are handled in an order that puts the string paths first, so that their sizes and
  // source offsets are contiguous for the scan and the copy. `order[k]` is the input path at
  // position `k`
  std::vector<size_type> order;
  order.reserve(num_paths);
  for (bool const strings : {true, false}) {
    for (size_type path_idx = 0; path_idx < num_paths; ++path_idx) {
      if ((kinds[path_idx] == decode_kind::STRING) == strings) { order.push_back(path_idx); }
    }
  }
  auto const num_string_paths =
    static_cast<size_type>(std::ranges::count(kinds, decode_kind::STRING));
  std::vector<size_type> position(num_paths);
  for (size_type k = 0; k < num_paths; ++k) {
    position[order[k]] = k;
  }
  for (auto& path_idx : trie.path_indices) {
    path_idx = position[path_idx];
  }

  variant_device_input const input{variant_column, stream, temp_mr};

  auto const num_outputs = static_cast<int64_t>(num_paths) * num_rows;
  cuda::device_buffer<size_type> d_sizes(stream, temp_mr, num_outputs, cuda::no_init);
  cuda::device_buffer<size_type> d_src_offsets(stream, temp_mr, num_outputs, cuda::no_init);

  // The outputs, in processing order. The decode writes every word of the null masks, so they are
  // not initialized. The statuses go to returned columns or, when none are asked for, to scratch
  std::vector<cuda::device_buffer<bitmask_type>> null_masks;
  std::vector<rmm::device_buffer> data;
  std::vector<std::unique_ptr<column>> offsets_columns;
  std::vector<std::unique_ptr<column>> status_columns;
  std::vector<std::unique_ptr<column>> source_type_columns;
  rmm::device_buffer status_scratch(
    options.return_statuses ? 0 : static_cast<std::size_t>(num_outputs), stream, temp_mr);
  std::vector<bitmask_type*> mask_ptrs;
  std::vector<op_status*> status_ptrs;
  std::vector<size_type*> offsets_ptrs;
  std::vector<uint8_t*> source_type_ptrs;
  std::vector<path_decode_target> targets;
  for (size_type k = 0; k < num_paths; ++k) {
    auto const path_idx = order[k];
    auto const type     = desired_types[path_idx];
    null_masks.push_back(cudf::create_null_mask(num_rows, mask_state::UNINITIALIZED, stream, mr));
    mask_ptrs.push_back(null_masks.back().data());
    if (options.return_statuses) {
      status_columns.push_back(make_numeric_column(
        data_type{type_id::UINT8}, num_rows, mask_state::UNALLOCATED, stream, mr));
      status_ptrs.push_back(
        reinterpret_cast<op_status*>(status_columns.back()->mutable_view().data<uint8_t>()));
    } else {
      status_ptrs.push_back(static_cast<op_status*>(status_scratch.data()) +
                            flat_index(k, 0, num_rows));
    }
    if (options.return_source_types) {
      source_type_columns.push_back(make_numeric_column(
        data_type{type_id::UINT8}, num_rows, mask_state::UNALLOCATED, stream, mr));
      source_type_ptrs.push_back(source_type_columns.back()->mutable_view().data<uint8_t>());
    }
    if (kinds[path_idx] == decode_kind::STRING) {
      offsets_columns.push_back(make_numeric_column(
        data_type{type_id::INT32}, num_rows + 1, mask_state::UNALLOCATED, stream, mr));
      offsets_ptrs.push_back(offsets_columns.back()->mutable_view().data<size_type>());
      data.emplace_back(0, stream, mr);
    } else {
      data.emplace_back(static_cast<std::size_t>(num_rows) * cudf::size_of(type), stream, mr);
    }
    targets.push_back({data.back().data(),
                       kinds[path_idx],
                       type.scale(),
                       try_cast[path_idx],
                       precisions[path_idx]});
  }

  // Everything the device reads from the host is staged with one copy
  staging_buffer staging;
  trie_staging const staged_trie{trie, staging};
  auto const masks_slice    = staging.add(mask_ptrs);
  auto const statuses_slice = staging.add(status_ptrs);
  auto const offsets_slice  = staging.add(offsets_ptrs);
  auto const targets_slice  = staging.add(targets);
  auto const sources_slice  = staging.add(source_type_ptrs);
  auto const d_staged       = staging.upload(stream, temp_mr);
  auto const d_null_masks   = staging_buffer::get(d_staged, masks_slice);
  auto const d_statuses     = staging_buffer::get(d_staged, statuses_slice);
  auto const d_offsets      = staging_buffer::get(d_staged, offsets_slice);
  auto const d_targets      = staging_buffer::get(d_staged, targets_slice);
  auto const d_source_types = staging_buffer::get(d_staged, sources_slice);

  // The decode writes every word of the null masks, so the walk leaves them alone
  locate_variant_paths(input,
                       staged_trie,
                       d_staged,
                       num_paths,
                       d_sizes,
                       d_src_offsets,
                       {},
                       d_statuses,
                       options.unknown_type_mask,
                       stream,
                       temp_mr);

  // Status counts, string byte totals and source type counts of every path, and the string paths'
  // byte bases, share a buffer so that the counters come back with a single readback
  auto const layout       = make_counter_layout(options.return_source_types, any_try_cast);
  auto const stride       = layout.size;
  auto const num_counters = static_cast<std::size_t>(num_paths) * stride;
  auto d_counts           = cudf::detail::make_zeroed_device_uvector_async<int64_t>(
    num_counters + num_string_paths, stream, temp_mr);
  {
    constexpr std::size_t max_grid_y = 65535;
    auto const rows_per_block        = static_cast<size_type>(block_size) * decode_rows_per_thread;
    dim3 const grid{
      static_cast<unsigned>(cudf::detail::div_rounding_up_safe(num_rows, rows_per_block)),
      static_cast<unsigned>(std::min(static_cast<std::size_t>(num_paths), max_grid_y))};
    auto const launch = [&](auto kernel) {
      kernel<<<grid, block_size, 0, stream.get()>>>(input.values(),
                                                    d_targets,
                                                    d_statuses,
                                                    d_null_masks,
                                                    d_sizes,
                                                    d_src_offsets,
                                                    d_source_types,
                                                    d_counts.data());
    };
    // The Spark decimal decode and the Java 17 text of DOUBLE and FLOAT values are kernel instances
    // of their own, so that the others keep their register use
    if (float_strings) {
      if (options.return_source_types) {
        launch(decode_located_values_kernel<true, true, true, true>);
      } else {
        launch(decode_located_values_kernel<false, true, true, true>);
      }
    } else if (options.return_source_types) {
      if (any_spark_decimal) {
        launch(decode_located_values_kernel<true, true, true>);
      } else if (any_try_cast) {
        launch(decode_located_values_kernel<true, true>);
      } else {
        launch(decode_located_values_kernel<true, false>);
      }
    } else if (any_spark_decimal) {
      launch(decode_located_values_kernel<false, true, true>);
    } else if (any_try_cast) {
      launch(decode_located_values_kernel<false, true>);
    } else {
      launch(decode_located_values_kernel<false, false>);
    }
    CUDF_CUDA_TRY(cudaGetLastError());
  }

  auto const num_string_outputs = static_cast<int64_t>(num_string_paths) * num_rows;
  if (num_string_paths > 0) {
    auto* const d_bases        = d_counts.data() + num_counters;
    auto const paths_per_group = static_cast<size_type>(
      std::clamp<int64_t>(max_sizes_per_scan / num_rows, 1, num_string_paths));
    string_path_bases_kernel<<<1, 1, 0, stream.get()>>>(d_counts.data(),
                                                        stride,
                                                        num_string_paths,
                                                        paths_per_group,
                                                        num_rows,
                                                        d_offsets.data(),
                                                        d_bases);
    CUDF_CUDA_TRY(cudaGetLastError());
    auto const string_sizes =
      device_span<size_type const>{d_sizes.data(), static_cast<std::size_t>(num_string_outputs)};
    if (num_string_outputs <= std::numeric_limits<size_type>::max()) {
      scan_string_offsets<size_type>(
        string_sizes, num_rows, paths_per_group, d_offsets.data(), d_bases, stream, temp_mr);
    } else {
      scan_string_offsets<int64_t>(
        string_sizes, num_rows, paths_per_group, d_offsets.data(), d_bases, stream, temp_mr);
    }
  }
  // The copy reads the sizes back from the offsets, so they are freed before the outputs grow
  d_sizes.destroy();

  auto const counts = cudf::detail::make_pinned_vector(
    device_span<int64_t const>{d_counts.data(), num_counters}, stream);
  auto const counter = [&](size_type k, int c) {
    return counts[static_cast<std::size_t>(k) * stride + c];
  };

  // Allocate each string path's chars now that its total is known, and copy them in one pass
  std::vector<rmm::device_buffer> chars;
  if (num_string_paths > 0) {
    auto h_out = cudf::detail::make_pinned_vector_async<uint8_t*>(num_string_paths, stream);
    int64_t all_paths_bytes   = 0;
    int64_t formatted_strings = 0;
    for (size_type k = 0; k < num_string_paths; ++k) {
      auto const total_bytes = counter(k, string_bytes_counter);
      CUDF_EXPECTS(total_bytes <= std::numeric_limits<size_type>::max(),
                   "VARIANT extracted strings exceed cudf size_type limit",
                   std::overflow_error);
      chars.emplace_back(static_cast<std::size_t>(total_bytes), stream, mr);
      h_out[k] = static_cast<uint8_t*>(chars.back().data());
      all_paths_bytes += total_bytes;
      if (layout.formatted_strings >= 0) {
        formatted_strings += counter(k, layout.formatted_strings);
      }
    }
    if (all_paths_bytes > 0) {
      auto const d_out = cudf::detail::make_device_uvector_async(h_out, stream, temp_mr);
      auto const string_src_offsets = device_span<size_type const>{
        d_src_offsets.data(), static_cast<std::size_t>(num_string_outputs)};
      auto const string_offsets = d_offsets.first(num_string_paths);
      auto const copy           = [&]<typename Index, bool SkipFormatted>() {
        copy_located_values<Index, SkipFormatted>(input.values(),
                                                  string_src_offsets,
                                                  string_offsets,
                                                  d_out,
                                                  num_rows,
                                                  stream,
                                                  resources.as_temporary());
      };
      bool const fits_size_type = num_string_outputs <= std::numeric_limits<size_type>::max();
      if (formatted_strings == 0) {
        if (fits_size_type) {
          copy.template operator()<size_type, false>();
        } else {
          copy.template operator()<int64_t, false>();
        }
      } else {
        if (fits_size_type) {
          copy.template operator()<size_type, true>();
        } else {
          copy.template operator()<int64_t, true>();
        }
        // The formatted strings are written where the copy left room for them
        auto const grid  = cudf::detail::grid_1d{num_string_outputs, block_size};
        auto const write = [&](auto kernel) {
          kernel<<<grid.num_blocks, block_size, 0, stream.get()>>>(
            input.values(), string_src_offsets, d_offsets.data(), d_out.data(), num_rows);
        };
        if (float_strings) {
          write(write_formatted_strings_kernel<true>);
        } else {
          write(write_formatted_strings_kernel<false>);
        }
        CUDF_CUDA_TRY(cudaGetLastError());
      }
    }
  }

  // Assemble the outputs in the order the paths were given
  std::vector<std::unique_ptr<column>> output(num_paths);
  if (options.return_statuses) { result.statuses.resize(num_paths); }
  if (options.return_source_types) { result.source_types.resize(num_paths); }
  for (size_type k = 0; k < num_paths; ++k) {
    auto const path_idx = order[k];
    auto& path_counts   = result.status_counts[path_idx];
    for (int s = 0; s < num_variant_statuses; ++s) {
      path_counts[s] = static_cast<size_type>(counter(k, s));
    }
    if (options.return_source_types) {
      auto& type_counts = result.source_type_counts[path_idx];
      for (int t = 0; t < num_variant_logical_types; ++t) {
        type_counts[t] = static_cast<size_type>(counter(k, layout.source_types + t));
      }
      result.source_types[path_idx] = std::move(source_type_columns[k]);
    }
    auto const null_count = num_rows - path_counts[static_cast<int>(op_status::SUCCESS)];
    auto mask             = null_count > 0
                              ? std::move(null_masks[k])
                              : cudf::detail::create_null_mask(0, mask_state::UNALLOCATED, stream, mr);
    if (k < num_string_paths) {
      output[path_idx] = make_strings_column(
        num_rows, std::move(offsets_columns[k]), std::move(chars[k]), null_count, std::move(mask));
    } else {
      output[path_idx] = std::make_unique<column>(
        desired_types[path_idx], num_rows, std::move(data[k]), std::move(mask), null_count);
    }
    if (options.return_statuses) { result.statuses[path_idx] = std::move(status_columns[k]); }
  }
  result.columns = std::make_unique<table>(std::move(output));
  return result;
}

std::unique_ptr<column> get_variant_type_id(column_view const& values,
                                            cuda::stream_ref stream,
                                            cudf::memory_resources mr)
{
  validate_variant_child(values);
  size_type const num_rows = values.size();
  if (num_rows == 0) { return make_empty_column(data_type{type_id::UINT8}); }

  auto val_device_view = column_device_view::create(values, stream);
  cudf::lists_column_device_view val_lists_device_view(*val_device_view);

  auto null_mask    = values.nullable()
                        ? cudf::detail::copy_bitmask(values, stream, mr)
                        : cudf::create_null_mask(num_rows, mask_state::ALL_VALID, stream, mr);
  auto* d_null_mask = null_mask.data();

  rmm::device_buffer data{
    static_cast<std::size_t>(num_rows) * sizeof(uint8_t), stream, mr.get_output_mr()};

  thrust::transform(
    rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
    cuda::counting_iterator<size_type>(0),
    cuda::counting_iterator<size_type>(num_rows),
    static_cast<uint8_t*>(data.data()),
    [values = val_lists_device_view, d_null_mask] __device__(size_type row) -> uint8_t {
      if (!cudf::bit_is_set(d_null_mask, row)) { return 0; }
      auto const ltype = logical_type_of(list_row_span(values, row));
      if (ltype.has_value()) { return static_cast<uint8_t>(ltype.value()); }
      cudf::clear_bit(d_null_mask, row);
      return 0;
    });

  auto const null_count = num_rows - cudf::detail::count_set_bits(d_null_mask, 0, num_rows, stream);
  return std::make_unique<column>(data_type{type_id::UINT8},
                                  num_rows,
                                  std::move(data),
                                  null_count > 0
                                    ? std::move(null_mask)
                                    : cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED),
                                  null_count);
}

}  // namespace detail

std::unique_ptr<column> get_variant_field(column_view const& variant_column,
                                          std::string_view path,
                                          std::optional<mutable_column_view> status,
                                          cuda::stream_ref stream,
                                          cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return detail::get_variant_field(variant_column, path, status, stream, mr);
}

std::unique_ptr<column> cast_variant(column_view const& values,
                                     data_type desired_type,
                                     std::optional<mutable_column_view> status,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return detail::cast_variant(values, desired_type, status, stream, mr);
}

std::unique_ptr<column> get_variant_type_id(column_view const& values,
                                            cuda::stream_ref stream,
                                            cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return detail::get_variant_type_id(values, stream, mr);
}

std::unique_ptr<column> cast_variant_integer(column_view const& values,
                                             data_type desired_type,
                                             std::optional<mutable_column_view> status,
                                             cuda::stream_ref stream,
                                             cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return detail::cast_variant_integer(values, desired_type, status, stream, mr);
}

std::vector<size_type> count_variant_statuses(column_view const& status, cuda::stream_ref stream)
{
  CUDF_FUNC_RANGE();
  return detail::count_variant_statuses(status, stream);
}

std::unique_ptr<column> extract_variant_field(column_view const& variant_column,
                                              std::string_view path,
                                              data_type desired_type,
                                              std::optional<mutable_column_view> status,
                                              cuda::stream_ref stream,
                                              cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  auto const temp_mr = cudf::get_current_device_resource_ref();

  if (status.has_value()) {
    // `status` is filled by `get_variant_field`, then read back by `cast_variant` as incoming
    // status and overwritten in place with the final per-row status.
    auto value = detail::get_variant_field(variant_column, path, status, stream, temp_mr);
    return detail::cast_variant(value->view(), desired_type, status, stream, mr);
  }

  auto value = detail::get_variant_field(variant_column, path, std::nullopt, stream, temp_mr);
  return detail::cast_variant(value->view(), desired_type, std::nullopt, stream, mr);
}

std::unique_ptr<table> get_variant_fields(column_view const& variant_column,
                                          std::span<std::string_view const> paths,
                                          std::span<mutable_column_view const> statuses,
                                          cuda::stream_ref stream,
                                          cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return detail::get_variant_fields(variant_column, paths, statuses, stream, mr);
}

std::unique_ptr<table> extract_variant_fields(column_view const& variant_column,
                                              std::span<std::string_view const> paths,
                                              std::span<data_type const> desired_types,
                                              std::span<mutable_column_view const> statuses,
                                              cuda::stream_ref stream,
                                              cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return detail::extract_variant_fields(variant_column, paths, desired_types, statuses, stream, mr);
}

extracted_variant_fields extract_typed_variant_fields(column_view const& variant_column,
                                                      std::span<std::string_view const> paths,
                                                      std::span<data_type const> desired_types,
                                                      extract_variant_fields_options const& options,
                                                      cuda::stream_ref stream,
                                                      cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return detail::extract_typed_variant_fields(
    variant_column, paths, desired_types, options, stream, mr);
}

}  // namespace io::parquet::experimental
}  // namespace cudf
