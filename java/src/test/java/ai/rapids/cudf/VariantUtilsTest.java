/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package ai.rapids.cudf;

import ai.rapids.cudf.HostColumnVector.BasicType;
import ai.rapids.cudf.HostColumnVector.ListType;
import ai.rapids.cudf.HostColumnVector.StructData;
import ai.rapids.cudf.HostColumnVector.StructType;

import org.junit.jupiter.api.Test;

import java.math.BigInteger;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Random;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

import static ai.rapids.cudf.AssertUtils.assertColumnsAreEqual;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

public class VariantUtilsTest extends CudfTestBase {
  private static final ListType BINARY_TYPE =
      new ListType(true, new BasicType(false, DType.UINT8));
  private static final StructType VARIANT_TYPE =
      new StructType(true, Arrays.asList(BINARY_TYPE, BINARY_TYPE));

  private static List<Byte> bytes(int... values) {
    List<Byte> list = new ArrayList<>(values.length);
    for (int value : values) {
      list.add(VariantEncoder.oneByte(value, "byte literal"));
    }
    return list;
  }

  private static byte statusId(VariantOperationStatus status) {
    return (byte) status.getNativeId();
  }

  private static void assertStatusColumnsAreEqual(ColumnView expected, ColumnView actual) {
    assertColumnsAreEqual(expected, actual);
    // Logical equality and null count alone do not exclude an allocated all-valid mask.
    assertNull(actual.getValid());
  }

  private static final class ScopedExecutor implements AutoCloseable {
    private final ExecutorService executor;

    private ScopedExecutor(int threads) {
      executor = Executors.newFixedThreadPool(threads);
    }

    @Override
    public void close() throws InterruptedException {
      executor.shutdownNow();
      assertTrue(executor.awaitTermination(10, TimeUnit.SECONDS));
    }
  }

  @SafeVarargs
  private static List<Byte> concat(List<Byte>... lists) {
    List<Byte> result = new ArrayList<>();
    for (List<Byte> list : lists) {
      result.addAll(list);
    }
    return result;
  }

  private static StructData variant(List<Byte> metadata, List<Byte> value) {
    return new StructData(metadata, value);
  }

  private static Field field(String name, List<Byte> value) {
    return new Field(name, value);
  }

  private static Map<String, List<Byte>> fields(Field... fields) {
    Map<String, List<Byte>> result = new LinkedHashMap<>();
    for (Field field : fields) {
      if (result.put(field.name, field.value) != null) {
        throw new IllegalArgumentException("duplicate Variant field: " + field.name);
      }
    }
    return result;
  }

  private static final class Field {
    private final String name;
    private final List<Byte> value;

    private Field(String name, List<Byte> value) {
      this.name = name;
      this.value = value;
    }
  }

  private static final class VariantEncoder {
    private static final int VERSION = 1;
    private static final int SORTED = 0;
    private static final int SMALL_OFFSET_SIZE = 1;
    private static final int SMALL_FIELD_ID_SIZE = 1;
    private static final int SMALL_CONTAINER = 0;

    private final String[] keys;
    private final Map<String, Integer> keyIndices = new HashMap<>();

    private VariantEncoder(String... keys) {
      this.keys = keys;
      for (int i = 0; i < keys.length; i++) {
        keyIndices.put(keys[i], i);
      }
    }

    private List<Byte> metadata() {
      List<Byte> offsets = new ArrayList<>();
      List<Byte> encodedKeys = new ArrayList<>();
      int offset = 0;
      for (String key : keys) {
        offsets.add(oneByte(offset, "metadata offset"));
        byte[] keyBytes = key.getBytes(StandardCharsets.UTF_8);
        offset += keyBytes.length;
        encodedKeys.addAll(box(keyBytes));
      }
      offsets.add(oneByte(offset, "metadata offset"));
      int header = (VERSION & 0x0f)
          | ((SORTED & 0x01) << 4)
          | (((SMALL_OFFSET_SIZE - 1) & 0x03) << 6);
      return concat(bytes(header, keys.length), offsets, encodedKeys);
    }

    private List<Byte> object(Map<String, List<Byte>> fields) {
      return object(fields, sortedFieldNames(fields));
    }

    private List<Byte> object(Map<String, List<Byte>> fields, String... valueOrder) {
      return object(fields, Arrays.asList(valueOrder));
    }

    private List<Byte> object(Map<String, List<Byte>> fields, List<String> valueOrder) {
      List<String> sortedNames = sortedFieldNames(fields);
      if (valueOrder.size() != fields.size()) {
        throw new IllegalArgumentException("value order must include every Variant field");
      }

      Map<String, Integer> valueOffsets = new HashMap<>();
      List<Byte> encodedValues = new ArrayList<>();
      int offset = 0;
      for (String name : valueOrder) {
        List<Byte> encodedValue = fields.get(name);
        if (encodedValue == null) {
          throw new IllegalArgumentException("unknown Variant field in value order: " + name);
        }
        if (valueOffsets.put(name, offset) != null) {
          throw new IllegalArgumentException("duplicate Variant field in value order: " + name);
        }
        offset += encodedValue.size();
        encodedValues.addAll(encodedValue);
      }
      if (valueOffsets.size() != fields.size()) {
        throw new IllegalArgumentException("value order must include every Variant field");
      }

      List<Byte> fieldIds = new ArrayList<>();
      List<Byte> offsets = new ArrayList<>();
      for (String name : sortedNames) {
        fieldIds.add(oneByte(keyIndex(name), "field id"));
        offsets.add(oneByte(valueOffsets.get(name), "object offset"));
      }
      offsets.add(oneByte(encodedValues.size(), "object offset"));

      int header = header(0x02,
          ((SMALL_FIELD_ID_SIZE - 1) & 0x03)
              | (((SMALL_OFFSET_SIZE - 1) & 0x03) << 2)
              | ((SMALL_CONTAINER & 0x01) << 4));
      return concat(bytes(header, fields.size()), fieldIds, offsets, encodedValues);
    }

    @SafeVarargs
    private static List<Byte> array(List<Byte>... values) {
      List<Byte> offsets = new ArrayList<>(values.length + 1);
      List<Byte> encodedValues = new ArrayList<>();
      int offset = 0;
      for (List<Byte> value : values) {
        offsets.add(oneByte(offset, "array offset"));
        offset += value.size();
        encodedValues.addAll(value);
      }
      offsets.add(oneByte(offset, "array offset"));

      int header = header(0x03,
          ((SMALL_OFFSET_SIZE - 1) & 0x03)
              | ((SMALL_CONTAINER & 0x01) << 2));
      return concat(bytes(header, values.length), offsets, encodedValues);
    }

    private static List<String> sortedFieldNames(Map<String, List<Byte>> fields) {
      List<String> sortedNames = new ArrayList<>(fields.keySet());
      sortedNames.sort(VariantEncoder::compareUtf8Unsigned);
      return sortedNames;
    }

    private static int compareUtf8Unsigned(String left, String right) {
      byte[] leftBytes = left.getBytes(StandardCharsets.UTF_8);
      byte[] rightBytes = right.getBytes(StandardCharsets.UTF_8);
      int commonLength = Math.min(leftBytes.length, rightBytes.length);
      for (int i = 0; i < commonLength; i++) {
        int difference = Byte.toUnsignedInt(leftBytes[i]) - Byte.toUnsignedInt(rightBytes[i]);
        if (difference != 0) {
          return difference;
        }
      }
      return Integer.compare(leftBytes.length, rightBytes.length);
    }

    private static List<Byte> int8(int value) {
      if (value < Byte.MIN_VALUE || value > Byte.MAX_VALUE) {
        throw new IllegalArgumentException("int8 value out of range: " + value);
      }
      return bytes(simple(0x03), value & 0xff);
    }

    private static List<Byte> int16(int value) {
      if (value < Short.MIN_VALUE || value > Short.MAX_VALUE) {
        throw new IllegalArgumentException("int16 value out of range: " + value);
      }
      return bytes(simple(0x04), value & 0xff, (value >>> 8) & 0xff);
    }

    private static List<Byte> int32(int value) {
      return bytes(simple(0x05),
          value & 0xff,
          (value >>> 8) & 0xff,
          (value >>> 16) & 0xff,
          (value >>> 24) & 0xff);
    }

    private static List<Byte> int64(long value) {
      return bytes(simple(0x06),
          (int) (value & 0xff),
          (int) ((value >>> 8) & 0xff),
          (int) ((value >>> 16) & 0xff),
          (int) ((value >>> 24) & 0xff),
          (int) ((value >>> 32) & 0xff),
          (int) ((value >>> 40) & 0xff),
          (int) ((value >>> 48) & 0xff),
          (int) ((value >>> 56) & 0xff));
    }

    private static List<Byte> float32(float value) {
      int bits = Float.floatToRawIntBits(value);
      return bytes(simple(0x0e),
          bits & 0xff,
          (bits >>> 8) & 0xff,
          (bits >>> 16) & 0xff,
          (bits >>> 24) & 0xff);
    }

    private static List<Byte> timestamp(long value, boolean nanoseconds, boolean ntz) {
      // Variant primitive type IDs: TIMESTAMP_MICROS=12, TIMESTAMP_NTZ_MICROS=13,
      // TIMESTAMP_NANOS=18, TIMESTAMP_NTZ_NANOS=19. All have an int64 payload.
      int primitiveType;
      if (nanoseconds) {
        primitiveType = ntz ? 19 : 18;
      } else {
        primitiveType = ntz ? 13 : 12;
      }
      List<Byte> encoded = int64(value);
      encoded.set(0, oneByte(simple(primitiveType), "timestamp header"));
      return encoded;
    }

    private static List<Byte> float64(double value) {
      long bits = Double.doubleToRawLongBits(value);
      return bytes(simple(0x07),
          (int) (bits & 0xff),
          (int) ((bits >>> 8) & 0xff),
          (int) ((bits >>> 16) & 0xff),
          (int) ((bits >>> 24) & 0xff),
          (int) ((bits >>> 32) & 0xff),
          (int) ((bits >>> 40) & 0xff),
          (int) ((bits >>> 48) & 0xff),
          (int) ((bits >>> 56) & 0xff));
    }

    private static List<Byte> decimal4(int unscaled, int fractionalDigits) {
      return decimal(BigInteger.valueOf(unscaled), fractionalDigits, 4, 0x08);
    }

    private static List<Byte> decimal8(long unscaled, int fractionalDigits) {
      return decimal(BigInteger.valueOf(unscaled), fractionalDigits, 8, 0x09);
    }

    private static List<Byte> decimal16(BigInteger unscaled, int fractionalDigits) {
      return decimal(unscaled, fractionalDigits, 16, 0x0a);
    }

    private static List<Byte> decimal(
        BigInteger unscaled, int fractionalDigits, int width, int primitiveType) {
      if (fractionalDigits < 0 || fractionalDigits > 255) {
        throw new IllegalArgumentException(
            "decimal fractional digits do not fit in one byte: " + fractionalDigits);
      }
      BigInteger limit = BigInteger.ONE.shiftLeft(width * Byte.SIZE - 1);
      if (unscaled.compareTo(limit.negate()) < 0 || unscaled.compareTo(limit) >= 0) {
        throw new IllegalArgumentException(
            "decimal value does not fit in " + width + " bytes: " + unscaled);
      }

      List<Byte> result = new ArrayList<>(width + 2);
      result.add(oneByte(simple(primitiveType), "decimal header"));
      result.add(oneByte(fractionalDigits, "decimal fractional digits"));
      for (int byteIndex = 0; byteIndex < width; byteIndex++) {
        result.add(unscaled.shiftRight(byteIndex * Byte.SIZE).byteValue());
      }
      return result;
    }

    private static List<Byte> bool(boolean value) {
      return bytes(simple(value ? 0x01 : 0x02));
    }

    private static List<Byte> nullValue() {
      return bytes(simple(0x00));
    }

    private static List<Byte> string(String value) {
      byte[] bytes = value.getBytes(StandardCharsets.UTF_8);
      if (bytes.length >= (1 << 6)) {
        throw new IllegalArgumentException("only 6-bit string lengths are supported");
      }
      return concat(bytes(header(0x01, bytes.length)), box(bytes));
    }

    private static List<Byte> box(byte[] bytes) {
      List<Byte> result = new ArrayList<>(bytes.length);
      for (byte value : bytes) {
        result.add(value);
      }
      return result;
    }

    private int keyIndex(String key) {
      Integer index = keyIndices.get(key);
      if (index == null) {
        throw new IllegalArgumentException("unknown Variant metadata key: " + key);
      }
      return index;
    }

    private static byte oneByte(int value, String description) {
      if (value < 0 || value >= (1 << 8)) {
        throw new IllegalArgumentException(description + " does not fit in one byte: " + value);
      }
      return (byte) value;
    }

    private static int header(int kind, int value) {
      if (kind < 0 || kind >= (1 << 2)) {
        throw new IllegalArgumentException("Variant header kind does not fit in two bits: " + kind);
      }
      if (value < 0 || value >= (1 << 6)) {
        throw new IllegalArgumentException("Variant header value does not fit in six bits: " + value);
      }
      return (value << 2) | kind;
    }

    private static int simple(int type) {
      return header(0x00, type);
    }

    private static List<Byte> primitiveHeader(int type) {
      return bytes(simple(type));
    }

    private static List<Byte> shortStringHeader(int length) {
      return bytes(header(0x01, length));
    }

    private static List<Byte> containerHeader(boolean array) {
      return bytes(header(array ? 0x03 : 0x02, 0));
    }
  }

  // Test data is constructed according to Apache Parquet's Variant encoding spec:
  // https://github.com/apache/parquet-format/blob/master/VariantEncoding.md
  private static ColumnVector makeApacheObjectNestedVariantColumn() {
    VariantEncoder encoder = new VariantEncoder(
        "id", "species", "name", "population", "observation",
        "time", "location", "value", "temperature", "humidity");
    return ColumnVector.fromStructs(VARIANT_TYPE, variant(
        encoder.metadata(),
        encoder.object(fields(
            field("id", VariantEncoder.int8(1)),
            field("species", encoder.object(fields(
                field("name", VariantEncoder.string("lava monster")),
                field("population", VariantEncoder.int16(6789))))),
            field("observation", encoder.object(fields(
                field("time", VariantEncoder.string("12:34:56")),
                field("location", VariantEncoder.string("In the Volcano")),
                field("value", encoder.object(fields(
                    field("temperature", VariantEncoder.int8(123)),
                    field("humidity", VariantEncoder.int16(456))))))))),
            // Store values in a different order than field-id lookup order to cover
            // non-monotonic object offsets.
            "id", "species", "observation")));
  }

  private static ColumnVector makeXyzVariantColumn() {
    VariantEncoder xyEncoder = new VariantEncoder("x", "y");
    VariantEncoder xzEncoder = new VariantEncoder("x", "z");
    VariantEncoder yEncoder = new VariantEncoder("y");

    return ColumnVector.fromStructs(
        VARIANT_TYPE,
        variant(xyEncoder.metadata(), xyEncoder.object(fields(
            field("x", VariantEncoder.int32(7)),
            field("y", VariantEncoder.string("hi"))))),
        variant(xzEncoder.metadata(), xzEncoder.object(fields(
            field("x", VariantEncoder.int32(42)),
            field("z", VariantEncoder.int32(99))))),
        variant(yEncoder.metadata(), yEncoder.object(fields(
            field("y", VariantEncoder.string("zzz"))))));
  }

  private static ColumnVector makeExactWidthIntVariantColumn() {
    VariantEncoder encoder = new VariantEncoder("b", "l");
    return ColumnVector.fromStructs(VARIANT_TYPE, variant(
        encoder.metadata(),
        encoder.object(fields(
            field("b", VariantEncoder.int8(42)),
            field("l", VariantEncoder.int64(1234567890123456789L))))));
  }

  private static ColumnVector makeArrayVariantColumn() {
    VariantEncoder encoder = new VariantEncoder();
    return ColumnVector.fromStructs(
        VARIANT_TYPE,
        variant(encoder.metadata(), VariantEncoder.array(
            VariantEncoder.int8(2), VariantEncoder.int8(1), VariantEncoder.int8(5))),
        variant(encoder.metadata(), VariantEncoder.array(
            VariantEncoder.int8(9), VariantEncoder.int8(8))));
  }

  private static ColumnVector makeNestedArrayVariantColumn() {
    VariantEncoder encoder = new VariantEncoder();
    return ColumnVector.fromStructs(
        VARIANT_TYPE,
        variant(encoder.metadata(), VariantEncoder.array(
            VariantEncoder.array(VariantEncoder.int8(2), VariantEncoder.int8(1)),
            VariantEncoder.array(VariantEncoder.int8(5)))),
        variant(encoder.metadata(), VariantEncoder.array(
            VariantEncoder.array(VariantEncoder.int8(9)),
            VariantEncoder.array(VariantEncoder.int8(8), VariantEncoder.int8(7)))));
  }

  private static ColumnVector makeMixedArrayVariantColumn() {
    VariantEncoder encoder = new VariantEncoder("a", "b");
    return ColumnVector.fromStructs(VARIANT_TYPE, variant(
        encoder.metadata(),
        encoder.object(fields(field("a", VariantEncoder.array(
            encoder.object(fields(field("b", VariantEncoder.int32(7)))),
            encoder.object(fields(field("b", VariantEncoder.int32(42))))))))));
  }

  private static ColumnVector makeFloatVariantColumn() {
    VariantEncoder encoder = new VariantEncoder("f", "d");
    return ColumnVector.fromStructs(
        VARIANT_TYPE,
        variant(encoder.metadata(), encoder.object(fields(
            field("f", VariantEncoder.float32(1.25f)),
            field("d", VariantEncoder.float64(-2.5))))),
        variant(encoder.metadata(), encoder.object(fields(
            field("f", VariantEncoder.float32(-4.5f)),
            field("d", VariantEncoder.float64(8.125))))));
  }

  private static ColumnVector makeBoolVariantColumn() {
    VariantEncoder encoder = new VariantEncoder("b");
    return ColumnVector.fromStructs(
        VARIANT_TYPE,
        variant(encoder.metadata(), encoder.object(fields(
            field("b", VariantEncoder.int8(0))))),
        variant(encoder.metadata(), encoder.object(fields(
            field("b", VariantEncoder.bool(true))))),
        variant(encoder.metadata(), encoder.object(fields(
            field("b", VariantEncoder.bool(false))))),
        variant(encoder.metadata(), encoder.object(fields(
            field("b", VariantEncoder.nullValue())))),
        variant(encoder.metadata(), encoder.object(fields(
            field("b", VariantEncoder.int8(1))))),
        null);
  }

  @Test
  void extractStringField() {
    try (ColumnVector variant = makeXyzVariantColumn();
         ColumnVector result = VariantUtils.extractVariantField(variant, "y", DType.STRING);
         ColumnVector expected = ColumnVector.fromStrings("hi", null, "zzz")) {
      assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void extractIntField() {
    try (ColumnVector variant = makeXyzVariantColumn();
         ColumnVector result = VariantUtils.extractVariantField(variant, "x", DType.INT32);
         ColumnVector expected = ColumnVector.fromBoxedInts(7, 42, null)) {
      assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void extractDollarPrefixedPath() {
    try (ColumnVector variant = makeXyzVariantColumn();
         ColumnVector result = VariantUtils.extractVariantField(variant, "$.x", DType.INT32);
         ColumnVector expected = ColumnVector.fromBoxedInts(7, 42, null)) {
      assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void extractNestedStringField() {
    try (ColumnVector variant = makeApacheObjectNestedVariantColumn();
         ColumnVector result = VariantUtils.extractVariantField(
             variant, "$.species.name", DType.STRING);
         ColumnVector expected = ColumnVector.fromStrings("lava monster")) {
      assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void extractNestedInt16Field() {
    try (ColumnVector variant = makeApacheObjectNestedVariantColumn();
         ColumnVector result = VariantUtils.extractVariantField(
             variant, "$.species.population", DType.INT16);
         ColumnVector expected = ColumnVector.fromBoxedShorts((short) 6789)) {
      assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void extractNestedFieldWithNonMonotonicOffset() {
    try (ColumnVector variant = makeApacheObjectNestedVariantColumn();
         ColumnVector result = VariantUtils.extractVariantField(
             variant, "$.observation.value.temperature", DType.INT8);
         ColumnVector expected = ColumnVector.fromBoxedBytes((byte) 123)) {
      assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void extractInt8Field() {
    try (ColumnVector variant = makeExactWidthIntVariantColumn();
         ColumnVector result = VariantUtils.extractVariantField(variant, "b", DType.INT8);
         ColumnVector expected = ColumnVector.fromBoxedBytes((byte) 42)) {
      assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void extractInt64Field() {
    try (ColumnVector variant = makeExactWidthIntVariantColumn();
         ColumnVector result = VariantUtils.extractVariantField(variant, "l", DType.INT64);
         ColumnVector expected = ColumnVector.fromBoxedLongs(1234567890123456789L)) {
      assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void getThenCastFieldValue() {
    try (ColumnVector variant = makeXyzVariantColumn();
         ColumnVector valueBytes = VariantUtils.getVariantFieldValue(variant, "z");
         ColumnVector result = VariantUtils.castVariantValue(valueBytes, DType.INT32);
         ColumnVector expected = ColumnVector.fromBoxedInts(null, 99, null)) {
      assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void extractRootArrayElement() {
    try (ColumnVector variant = makeArrayVariantColumn();
         ColumnVector result = VariantUtils.extractVariantField(variant, "$[0]", DType.INT8);
         ColumnVector expected = ColumnVector.fromBoxedBytes((byte) 2, (byte) 9)) {
      assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void getThenCastArrayElement() {
    try (ColumnVector variant = makeArrayVariantColumn();
         ColumnVector valueBytes = VariantUtils.getVariantFieldValue(variant, "$[1]");
         ColumnVector result = VariantUtils.castVariantValue(valueBytes, DType.INT8);
         ColumnVector expected = ColumnVector.fromBoxedBytes((byte) 1, (byte) 8)) {
      assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void extractNestedArrayElement() {
    try (ColumnVector variant = makeNestedArrayVariantColumn();
         ColumnVector result = VariantUtils.extractVariantField(variant, "$[0][0]", DType.INT8);
         ColumnVector expected = ColumnVector.fromBoxedBytes((byte) 2, (byte) 9)) {
      assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void extractMixedObjectArrayPath() {
    try (ColumnVector variant = makeMixedArrayVariantColumn();
         ColumnVector result = VariantUtils.extractVariantField(
             variant, "$.a[1].b", DType.INT32);
         ColumnVector expected = ColumnVector.fromBoxedInts(42)) {
      assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void arrayIndexResolutionFailuresProduceNulls() {
    try (ColumnVector variant = makeArrayVariantColumn();
         ColumnVector outOfBounds = VariantUtils.extractVariantField(
             variant, "$[99]", DType.INT8);
         ColumnVector containerMismatch = VariantUtils.extractVariantField(
             variant, "$[0][0]", DType.INT8);
         ColumnVector expected = ColumnVector.fromBoxedBytes(null, null)) {
      assertColumnsAreEqual(expected, outOfBounds);
      assertColumnsAreEqual(expected, containerMismatch);
    }
  }

  @Test
  void extractArrayElementFromSlice() {
    try (ColumnVector variant = makeArrayVariantColumn();
         ColumnVector sliced = variant.subVector(1, 2);
         ColumnVector result = VariantUtils.extractVariantField(sliced, "$[0]", DType.INT8);
         ColumnVector expected = ColumnVector.fromBoxedBytes((byte) 9)) {
      assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void castFloatFields() {
    try (ColumnVector variant = makeFloatVariantColumn();
         ColumnVector floatBytes = VariantUtils.getVariantFieldValue(variant, "f");
         ColumnVector doubleBytes = VariantUtils.getVariantFieldValue(variant, "d");
         ColumnVector floats = VariantUtils.castVariantValue(floatBytes, DType.FLOAT32);
         ColumnVector doubles = VariantUtils.castVariantValue(doubleBytes, DType.FLOAT64);
         ColumnVector expectedFloats = ColumnVector.fromBoxedFloats(1.25f, -4.5f);
         ColumnVector expectedDoubles = ColumnVector.fromBoxedDoubles(-2.5, 8.125)) {
      assertColumnsAreEqual(expectedFloats, floats);
      assertColumnsAreEqual(expectedDoubles, doubles);
    }
  }

  @Test
  void extractFloatFields() {
    try (ColumnVector variant = makeFloatVariantColumn();
         ColumnVector floats = VariantUtils.extractVariantField(variant, "f", DType.FLOAT32);
         ColumnVector doubles = VariantUtils.extractVariantField(variant, "d", DType.FLOAT64);
         ColumnVector expectedFloats = ColumnVector.fromBoxedFloats(1.25f, -4.5f);
         ColumnVector expectedDoubles = ColumnVector.fromBoxedDoubles(-2.5, 8.125)) {
      assertColumnsAreEqual(expectedFloats, floats);
      assertColumnsAreEqual(expectedDoubles, doubles);
    }
  }

  @Test
  void floatWidthMismatchProducesNulls() {
    try (ColumnVector variant = makeFloatVariantColumn();
         ColumnVector result = VariantUtils.extractVariantField(variant, "f", DType.FLOAT64);
         ColumnVector expected = ColumnVector.fromBoxedDoubles(null, null)) {
      assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void castFloatWidthMismatchesProduceNulls() {
    try (ColumnVector variant = makeFloatVariantColumn();
         ColumnVector floatBytes = VariantUtils.getVariantFieldValue(variant, "f");
         ColumnVector doubleBytes = VariantUtils.getVariantFieldValue(variant, "d");
         ColumnVector floatsAsDoubles = VariantUtils.castVariantValue(floatBytes, DType.FLOAT64);
         ColumnVector doublesAsFloats = VariantUtils.castVariantValue(doubleBytes, DType.FLOAT32);
         ColumnVector expectedDoubles = ColumnVector.fromBoxedDoubles(null, null);
         ColumnVector expectedFloats = ColumnVector.fromBoxedFloats(null, null)) {
      assertColumnsAreEqual(expectedDoubles, floatsAsDoubles);
      assertColumnsAreEqual(expectedFloats, doublesAsFloats);
    }
  }

  @Test
  void castFloatNullInputIsPreserved() {
    try (ColumnVector values = ColumnVector.fromLists(
             BINARY_TYPE, VariantEncoder.float32(1.25f), null);
         ColumnVector result = VariantUtils.castVariantValue(values, DType.FLOAT32);
         ColumnVector expected = ColumnVector.fromBoxedFloats(1.25f, null)) {
      assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void castBooleanValues() {
    try (ColumnVector values = ColumnVector.fromLists(
             BINARY_TYPE,
             VariantEncoder.int8(0),
             VariantEncoder.bool(true),
             VariantEncoder.bool(false),
             VariantEncoder.nullValue(),
             VariantEncoder.int8(1),
             null);
         ColumnVector sliced = values.subVector(1, 6);
         ColumnVector unslicedResult = VariantUtils.castVariantValue(values, DType.BOOL8);
         ColumnVector result = VariantUtils.castVariantValue(sliced, DType.BOOL8);
         ColumnVector unslicedExpected = ColumnVector.fromBoxedBooleans(
             null, true, false, null, null, null);
         ColumnVector expected = ColumnVector.fromBoxedBooleans(true, false, null, null, null)) {
      assertColumnsAreEqual(unslicedExpected, unslicedResult);
      assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void extractBooleanFieldFromSlice() {
    try (ColumnVector variant = makeBoolVariantColumn();
         ColumnVector sliced = variant.subVector(1, 6);
         ColumnVector unslicedResult = VariantUtils.extractVariantField(variant, "b", DType.BOOL8);
         ColumnVector result = VariantUtils.extractVariantField(sliced, "b", DType.BOOL8);
         ColumnVector unslicedExpected = ColumnVector.fromBoxedBooleans(
             null, true, false, null, null, null);
         ColumnVector expected = ColumnVector.fromBoxedBooleans(true, false, null, null, null)) {
      assertColumnsAreEqual(unslicedExpected, unslicedResult);
      assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void castDecimalWidthsToEveryOutputWidthFromSlice() {
    DType decimal32 = DType.create(DType.DTypeEnum.DECIMAL32, -2);
    DType decimal64 = DType.create(DType.DTypeEnum.DECIMAL64, -2);
    DType decimal128 = DType.create(DType.DTypeEnum.DECIMAL128, -2);
    try (ColumnVector values = ColumnVector.fromLists(
             BINARY_TYPE,
             VariantEncoder.int8(0),
             VariantEncoder.decimal4(1234, 2),
             VariantEncoder.decimal8(-5678, 2),
             VariantEncoder.decimal16(BigInteger.valueOf(9012), 2));
         ColumnVector sliced = values.subVector(1, 4);
         ColumnVector result32 = VariantUtils.castVariantValue(sliced, decimal32);
         ColumnVector result64 = VariantUtils.castVariantValue(sliced, decimal64);
         ColumnVector result128 = VariantUtils.castVariantValue(sliced, decimal128);
         ColumnVector expected32 = ColumnVector.decimalFromInts(-2, 1234, -5678, 9012);
         ColumnVector expected64 = ColumnVector.decimalFromLongs(-2, 1234, -5678, 9012);
         ColumnVector expected128 = ColumnVector.decimalFromBigInt(
             -2, BigInteger.valueOf(1234), BigInteger.valueOf(-5678), BigInteger.valueOf(9012))) {
      assertColumnsAreEqual(expected32, result32);
      assertColumnsAreEqual(expected64, result64);
      assertColumnsAreEqual(expected128, result128);
    }
  }

  @Test
  @SuppressWarnings("unchecked")
  void castDecimalAcceptsEveryEncodedScaleForEveryWidth() {
    List<List<Byte>> encoded = new ArrayList<>();
    List<Integer> expected32 = new ArrayList<>();
    List<Long> expected64 = new ArrayList<>();
    List<BigInteger> expected128 = new ArrayList<>();
    for (int fractionalDigits = 0; fractionalDigits <= 38; fractionalDigits++) {
      for (int sign : new int[] {1, -1}) {
        // The encoded scale is independent of the payload width, even for DECIMAL4/8.
        encoded.add(VariantEncoder.decimal4(sign, fractionalDigits));
        encoded.add(VariantEncoder.decimal8(sign, fractionalDigits));
        encoded.add(VariantEncoder.decimal16(BigInteger.valueOf(sign), fractionalDigits));
        for (int width = 0; width < 3; width++) {
          expected32.add(fractionalDigits <= 9 ?
              BigInteger.TEN.pow(9 - fractionalDigits).intValueExact() * sign : 0);
          expected64.add(fractionalDigits <= 18 ?
              BigInteger.TEN.pow(18 - fractionalDigits).longValueExact() * sign : 0L);
          expected128.add(BigInteger.TEN.pow(38 - fractionalDigits)
              .multiply(BigInteger.valueOf(sign)));
        }
      }
    }
    List<Byte>[] encodedRows = (List<Byte>[]) encoded.toArray(new List<?>[0]);
    try (ColumnVector values = ColumnVector.fromLists(BINARY_TYPE, encodedRows);
         ColumnVector result32 = VariantUtils.castVariantValue(
             values, DType.create(DType.DTypeEnum.DECIMAL32, -9));
         ColumnVector result64 = VariantUtils.castVariantValue(
             values, DType.create(DType.DTypeEnum.DECIMAL64, -18));
         ColumnVector result128 = VariantUtils.castVariantValue(
             values, DType.create(DType.DTypeEnum.DECIMAL128, -38));
         ColumnVector expected32Column = ColumnVector.decimalFromBoxedInts(
             -9, expected32.toArray(new Integer[0]));
         ColumnVector expected64Column = ColumnVector.decimalFromBoxedLongs(
             -18, expected64.toArray(new Long[0]));
         ColumnVector expected128Column = ColumnVector.decimalFromBigInt(
             -38, expected128.toArray(new BigInteger[0]))) {
      assertColumnsAreEqual(expected32Column, result32);
      assertColumnsAreEqual(expected64Column, result64);
      assertColumnsAreEqual(expected128Column, result128);
    }
  }

  @Test
  @SuppressWarnings("unchecked")
  void positiveDecimalTargetScaleUsesBase10ExponentForBothEntryPoints() {
    VariantEncoder encoder = new VariantEncoder("price");
    List<List<Byte>> encoded = Arrays.asList(
        VariantEncoder.decimal4(12345, 0),
        VariantEncoder.decimal8(-12345, 0),
        VariantEncoder.decimal16(BigInteger.valueOf(12345), 2));
    List<StructData> rows = new ArrayList<>();
    for (List<Byte> value : encoded) {
      rows.add(variant(encoder.metadata(), encoder.object(fields(field("price", value)))));
    }
    DType[] targets = {
        DType.create(DType.DTypeEnum.DECIMAL32, 2),
        DType.create(DType.DTypeEnum.DECIMAL64, 2),
        DType.create(DType.DTypeEnum.DECIMAL128, 2)
    };
    List<Byte>[] encodedRows = (List<Byte>[]) encoded.toArray(new List<?>[0]);
    try (ColumnVector values = ColumnVector.fromLists(BINARY_TYPE, encodedRows);
         ColumnVector variant = ColumnVector.fromStructs(VARIANT_TYPE, rows);
         ColumnVector expected32 = ColumnVector.decimalFromInts(2, 123, -123, 1);
         ColumnVector expected64 = ColumnVector.decimalFromLongs(2, 123, -123, 1);
         ColumnVector expected128 = ColumnVector.decimalFromBigInt(
             2, BigInteger.valueOf(123), BigInteger.valueOf(-123), BigInteger.ONE)) {
      ColumnVector[] expected = {expected32, expected64, expected128};
      for (int i = 0; i < targets.length; i++) {
        try (ColumnVector direct = VariantUtils.castVariantValue(values, targets[i]);
             ColumnVector extracted =
                 VariantUtils.extractVariantField(variant, "price", targets[i])) {
          assertColumnsAreEqual(expected[i], direct);
          assertColumnsAreEqual(expected[i], extracted);
        }
      }
    }
  }

  @Test
  void castDecimalRejectsOverflowWhenWideningTargetScale() {
    DType target = DType.create(DType.DTypeEnum.DECIMAL128, -38);
    try (ColumnVector values = ColumnVector.fromLists(
             BINARY_TYPE,
             VariantEncoder.decimal4(0, 0),
             VariantEncoder.decimal4(1, 0),
             VariantEncoder.decimal4(-1, 0),
             VariantEncoder.decimal8(2, 0),
             VariantEncoder.decimal16(BigInteger.valueOf(-2), 0));
         ColumnVector result = VariantUtils.castVariantValue(values, target);
         ColumnVector expected = ColumnVector.decimalFromBigInt(
             -38, BigInteger.ZERO, BigInteger.TEN.pow(38), BigInteger.TEN.pow(38).negate(),
             null, null)) {
      assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void castDecimal128UsesFullPayloadWidth() {
    BigInteger high = BigInteger.ONE.shiftLeft(100).add(BigInteger.valueOf(1234));
    DType decimal128 = DType.create(DType.DTypeEnum.DECIMAL128, 0);
    try (ColumnVector values = ColumnVector.fromLists(
             BINARY_TYPE,
             VariantEncoder.decimal16(high, 0),
             VariantEncoder.decimal16(high.negate(), 0));
         ColumnVector result = VariantUtils.castVariantValue(values, decimal128);
         ColumnVector expected = ColumnVector.decimalFromBigInt(0, high, high.negate())) {
      assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void castDecimalRescalesAndTruncatesTowardZero() {
    DType target = DType.create(DType.DTypeEnum.DECIMAL32, -1);
    try (ColumnVector values = ColumnVector.fromLists(
             BINARY_TYPE,
             VariantEncoder.decimal4(125, 2),
             VariantEncoder.decimal4(-125, 2),
             VariantEncoder.decimal4(7, 0),
             VariantEncoder.decimal8(30, 3),
             VariantEncoder.decimal16(BigInteger.ONE, 38));
         ColumnVector result = VariantUtils.castVariantValue(values, target);
         ColumnVector expected = ColumnVector.decimalFromInts(-1, 12, -12, 70, 0, 0)) {
      assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void castDecimalInvalidRowsProduceNulls() {
    DType target = DType.create(DType.DTypeEnum.DECIMAL32, -3);
    try (ColumnVector values = ColumnVector.fromLists(
             BINARY_TYPE,
             VariantEncoder.decimal4(1234, 2),
             VariantEncoder.decimal8((long) Integer.MAX_VALUE + 1, 3),
             VariantEncoder.decimal4(Integer.MAX_VALUE / 1000 + 1, 0),
             VariantEncoder.nullValue(),
             VariantEncoder.int32(1234),
             VariantEncoder.decimal4(1234, 39),
             bytes(VariantEncoder.simple(0x09), 0x03, 0x00),
             null);
         ColumnVector result = VariantUtils.castVariantValue(values, target);
         ColumnVector expected = ColumnVector.decimalFromBoxedInts(
             -3, 12340, null, null, null, null, null, null, null)) {
      assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void extractDecimalFieldRescalesAndPreservesNulls() {
    VariantEncoder priceEncoder = new VariantEncoder("price");
    VariantEncoder otherEncoder = new VariantEncoder("other");
    DType target = DType.create(DType.DTypeEnum.DECIMAL64, -2);
    try (ColumnVector variant = ColumnVector.fromStructs(
             VARIANT_TYPE,
             variant(priceEncoder.metadata(), priceEncoder.object(fields(
                 field("price", VariantEncoder.decimal8(123456, 3))))),
             variant(priceEncoder.metadata(), priceEncoder.object(fields(
                 field("price", VariantEncoder.decimal4(-5, 1))))),
             variant(otherEncoder.metadata(), otherEncoder.object(fields(
                 field("other", VariantEncoder.decimal4(1, 0))))),
             variant(priceEncoder.metadata(), priceEncoder.object(fields(
                 field("price", VariantEncoder.nullValue())))),
             null);
         ColumnVector result = VariantUtils.extractVariantField(variant, "price", target);
         ColumnVector expected = ColumnVector.decimalFromBoxedLongs(
             -2, 12345L, -50L, null, null, null)) {
      assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void emptyInputSupportsEveryDecimalOutputWidthAndScale() {
    DType[] targets = {
        DType.create(DType.DTypeEnum.DECIMAL32, -1),
        DType.create(DType.DTypeEnum.DECIMAL64, -2),
        DType.create(DType.DTypeEnum.DECIMAL128, -3)
    };
    try (ColumnVector values = ColumnVector.fromLists(BINARY_TYPE);
         ColumnVector variant = ColumnVector.fromStructs(VARIANT_TYPE)) {
      for (DType target : targets) {
        try (ColumnVector directResult = VariantUtils.castVariantValue(values, target);
             ColumnVector extractedResult =
                 VariantUtils.extractVariantField(variant, "x", target)) {
          assertEquals(target, directResult.getType());
          assertEquals(target, extractedResult.getType());
          assertEquals(0, directResult.getRowCount());
          assertEquals(0, extractedResult.getRowCount());
        }
      }
    }
  }

  @Test
  void variantOperationStatusIdsMatchNativeValues() {
    VariantOperationStatus[] statuses = {
        VariantOperationStatus.SUCCESS,
        VariantOperationStatus.ROW_NULL,
        VariantOperationStatus.MISSING_PATH,
        VariantOperationStatus.VARIANT_NULL,
        VariantOperationStatus.TYPE_MISMATCH,
        VariantOperationStatus.MALFORMED_VARIANT,
        VariantOperationStatus.OVERFLOW,
        VariantOperationStatus.INVALID_CONVERSION,
        VariantOperationStatus.UNKNOWN_TYPE
    };

    for (int nativeId = 0; nativeId < statuses.length; nativeId++) {
      assertEquals(nativeId, statuses[nativeId].getNativeId());
      assertEquals(statuses[nativeId], VariantOperationStatus.fromNative(nativeId));
    }
    assertThrows(IllegalArgumentException.class, () -> VariantOperationStatus.fromNative(-1));
    assertThrows(IllegalArgumentException.class, () -> VariantOperationStatus.fromNative(9));
  }

  @Test
  void getVariantFieldValueStatusDistinguishesRowOutcomes() {
    VariantEncoder encoder = new VariantEncoder("x");
    VariantEncoder missingEncoder = new VariantEncoder("y");
    try (ColumnVector variant = ColumnVector.fromStructs(
             VARIANT_TYPE,
             variant(encoder.metadata(), encoder.object(fields(
                 field("x", VariantEncoder.int32(7))))),
             variant(encoder.metadata(), encoder.object(fields(
                 field("x", VariantEncoder.nullValue())))),
             variant(bytes(0x02), encoder.object(fields(
                 field("x", VariantEncoder.int32(9))))),
             null,
             variant(missingEncoder.metadata(), missingEncoder.object(fields(
                 field("y", VariantEncoder.int32(11))))));
         VariantOperationResult result =
             VariantUtils.getVariantFieldValueWithStatus(variant, "x");
         ColumnVector expectedValues = ColumnVector.fromLists(
             BINARY_TYPE,
             VariantEncoder.int32(7),
             VariantEncoder.nullValue(),
             null,
             null,
             null);
         ColumnVector expectedStatus = ColumnVector.fromUnsignedBytes(
             statusId(VariantOperationStatus.SUCCESS),
             statusId(VariantOperationStatus.VARIANT_NULL),
             statusId(VariantOperationStatus.MALFORMED_VARIANT),
             statusId(VariantOperationStatus.ROW_NULL),
             statusId(VariantOperationStatus.MISSING_PATH))) {
      assertColumnsAreEqual(expectedValues, result.getValue());
      assertStatusColumnsAreEqual(expectedStatus, result.getStatus());
      assertEquals(DType.UINT8, result.getStatus().getType());
      assertEquals(0, result.getStatus().getNullCount());
      assertNull(result.getStatus().getValid());
      assertEquals(result.getValue().getRowCount(), result.getStatus().getRowCount());
    }
  }

  @Test
  void getVariantFieldValueStatusCoversMissingPathForms() {
    VariantEncoder encoder = new VariantEncoder("x");
    try (ColumnVector arrays = makeArrayVariantColumn();
         VariantOperationResult outOfBounds =
             VariantUtils.getVariantFieldValueWithStatus(arrays, "$[99]");
         ColumnVector expectedArrayStatus = ColumnVector.fromUnsignedBytes(
             statusId(VariantOperationStatus.MISSING_PATH),
             statusId(VariantOperationStatus.MISSING_PATH));
         ColumnVector nullIntermediate = ColumnVector.fromStructs(
             VARIANT_TYPE,
             variant(encoder.metadata(), encoder.object(fields(
                 field("x", VariantEncoder.nullValue())))));
         VariantOperationResult nested =
             VariantUtils.getVariantFieldValueWithStatus(nullIntermediate, "$.x.y");
         ColumnVector expectedNestedStatus = ColumnVector.fromUnsignedBytes(
             statusId(VariantOperationStatus.MISSING_PATH))) {
      assertStatusColumnsAreEqual(expectedArrayStatus, outOfBounds.getStatus());
      assertStatusColumnsAreEqual(expectedNestedStatus, nested.getStatus());
    }
  }

  @Test
  void castVariantValueStatusDistinguishesRowOutcomes() {
    try (ColumnVector values = ColumnVector.fromLists(
             BINARY_TYPE,
             VariantEncoder.int32(42),
             VariantEncoder.nullValue(),
             VariantEncoder.int8(5),
             bytes(VariantEncoder.simple(0x05), 0x01),
             bytes(),
             null);
         VariantOperationResult result =
             VariantUtils.castVariantValueWithStatus(values, DType.INT32);
         ColumnVector expectedValues = ColumnVector.fromBoxedInts(42, null, null, null, null, null);
         ColumnVector expectedStatus = ColumnVector.fromUnsignedBytes(
             statusId(VariantOperationStatus.SUCCESS),
             statusId(VariantOperationStatus.VARIANT_NULL),
             statusId(VariantOperationStatus.TYPE_MISMATCH),
             statusId(VariantOperationStatus.MALFORMED_VARIANT),
             statusId(VariantOperationStatus.MALFORMED_VARIANT),
             statusId(VariantOperationStatus.ROW_NULL))) {
      assertColumnsAreEqual(expectedValues, result.getValue());
      assertStatusColumnsAreEqual(expectedStatus, result.getStatus());
      assertEquals(0, result.getStatus().getNullCount());
    }
  }

  @Test
  void castVariantIntegerAcceptsEveryWidth() {
    try (ColumnVector values = ColumnVector.fromLists(
             BINARY_TYPE,
             VariantEncoder.int8(-5),
             VariantEncoder.int16(-300),
             VariantEncoder.int32(70000),
             VariantEncoder.int64(1L << 40),
             VariantEncoder.int64(Long.MIN_VALUE),
             null);
         ColumnVector got = VariantUtils.castVariantInteger(values, DType.INT64);
         ColumnVector expected =
             ColumnVector.fromBoxedLongs(-5L, -300L, 70000L, 1L << 40, Long.MIN_VALUE, null)) {
      assertColumnsAreEqual(expected, got);
    }
  }

  @Test
  void castVariantIntegerNarrowsWithOverflowStatus() {
    try (ColumnVector values = ColumnVector.fromLists(
             BINARY_TYPE,
             VariantEncoder.int8(127),
             VariantEncoder.int16(128),
             VariantEncoder.int16(-128),
             VariantEncoder.int32(-129),
             VariantEncoder.int64(5),
             VariantEncoder.int64(1L << 40));
         VariantOperationResult toByte = VariantUtils.castVariantIntegerWithStatus(values, DType.INT8);
         VariantOperationResult toInt = VariantUtils.castVariantIntegerWithStatus(values, DType.INT32);
         ColumnVector plainShort = VariantUtils.castVariantInteger(values, DType.INT16);
         ColumnVector expectedBytes = ColumnVector.fromBoxedBytes(
             (byte) 127, null, (byte) -128, null, (byte) 5, null);
         ColumnVector expectedByteStatus = ColumnVector.fromUnsignedBytes(
             statusId(VariantOperationStatus.SUCCESS),
             statusId(VariantOperationStatus.OVERFLOW),
             statusId(VariantOperationStatus.SUCCESS),
             statusId(VariantOperationStatus.OVERFLOW),
             statusId(VariantOperationStatus.SUCCESS),
             statusId(VariantOperationStatus.OVERFLOW));
         ColumnVector expectedInts = ColumnVector.fromBoxedInts(127, 128, -128, -129, 5, null);
         ColumnVector expectedShorts = ColumnVector.fromBoxedShorts(
             (short) 127, (short) 128, (short) -128, (short) -129, (short) 5, null)) {
      assertColumnsAreEqual(expectedBytes, toByte.getValue());
      assertStatusColumnsAreEqual(expectedByteStatus, toByte.getStatus());
      assertColumnsAreEqual(expectedInts, toInt.getValue());
      assertColumnsAreEqual(expectedShorts, plainShort);
    }
  }

  @Test
  void castVariantIntegerStatusMatchesExactCastForNonIntegers() {
    try (ColumnVector values = ColumnVector.fromLists(
             BINARY_TYPE,
             VariantEncoder.nullValue(),
             VariantEncoder.string("12"),
             VariantEncoder.float64(1.5),
             VariantEncoder.bool(true),
             VariantEncoder.decimal4(1234, 2),
             bytes(0xfc),
             bytes(),
             null);
         VariantOperationResult integer =
             VariantUtils.castVariantIntegerWithStatus(values, DType.INT64);
         VariantOperationResult exact =
             VariantUtils.castVariantValueWithStatus(values, DType.INT64);
         ColumnVector expectedStatus = ColumnVector.fromUnsignedBytes(
             statusId(VariantOperationStatus.VARIANT_NULL),
             statusId(VariantOperationStatus.TYPE_MISMATCH),
             statusId(VariantOperationStatus.TYPE_MISMATCH),
             statusId(VariantOperationStatus.TYPE_MISMATCH),
             statusId(VariantOperationStatus.TYPE_MISMATCH),
             statusId(VariantOperationStatus.MALFORMED_VARIANT),
             statusId(VariantOperationStatus.MALFORMED_VARIANT),
             statusId(VariantOperationStatus.ROW_NULL))) {
      assertStatusColumnsAreEqual(expectedStatus, integer.getStatus());
      assertStatusColumnsAreEqual(exact.getStatus(), integer.getStatus());
      assertEquals(values.getRowCount(), integer.getValue().getNullCount());
    }
  }

  @Test
  void castVariantIntegerPropagatesPriorStatusWithoutModifyingIt() {
    try (ColumnVector values = ColumnVector.fromLists(
             BINARY_TYPE,
             VariantEncoder.int8(1),
             VariantEncoder.int16(2),
             VariantEncoder.int32(3),
             VariantEncoder.int64(4));
         ColumnVector priorStatus = ColumnVector.fromUnsignedBytes(
             statusId(VariantOperationStatus.SUCCESS),
             statusId(VariantOperationStatus.MISSING_PATH),
             statusId(VariantOperationStatus.SUCCESS),
             statusId(VariantOperationStatus.MALFORMED_VARIANT));
         ColumnVector expectedOriginal = priorStatus.copyToColumnVector();
         VariantOperationResult result =
             VariantUtils.castVariantIntegerWithStatus(values, DType.INT64, priorStatus);
         ColumnVector expectedValues = ColumnVector.fromBoxedLongs(1L, null, 3L, null)) {
      assertColumnsAreEqual(expectedValues, result.getValue());
      assertStatusColumnsAreEqual(expectedOriginal, result.getStatus());
      assertColumnsAreEqual(expectedOriginal, priorStatus);
    }
  }

  @Test
  void castVariantIntegerAfterMultiFieldExtraction() {
    VariantEncoder encoder = new VariantEncoder("a", "b");
    try (ColumnVector variant = ColumnVector.fromStructs(
             VARIANT_TYPE,
             variant(encoder.metadata(), encoder.object(fields(
                 field("a", VariantEncoder.int8(7)),
                 field("b", VariantEncoder.int64(1L << 40))))),
             variant(encoder.metadata(), encoder.object(fields(
                 field("a", VariantEncoder.int32(100000)),
                 field("b", VariantEncoder.nullValue())))),
             null)) {
      VariantOperationResult[] raw =
          VariantUtils.getVariantFieldValuesWithStatus(variant, new String[] {"a", "b"});
      try (VariantOperationResult a = raw[0];
           VariantOperationResult b = raw[1];
           VariantOperationResult aInts =
               VariantUtils.castVariantIntegerWithStatus(a.getValue(), DType.INT32, a.getStatus());
           VariantOperationResult bInts =
               VariantUtils.castVariantIntegerWithStatus(b.getValue(), DType.INT32, b.getStatus());
           ColumnVector expectedA = ColumnVector.fromBoxedInts(7, 100000, null);
           ColumnVector expectedB = ColumnVector.fromBoxedInts(null, null, null);
           ColumnVector expectedBStatus = ColumnVector.fromUnsignedBytes(
               statusId(VariantOperationStatus.OVERFLOW),
               statusId(VariantOperationStatus.VARIANT_NULL),
               statusId(VariantOperationStatus.ROW_NULL))) {
        assertColumnsAreEqual(expectedA, aInts.getValue());
        assertColumnsAreEqual(expectedB, bInts.getValue());
        assertStatusColumnsAreEqual(expectedBStatus, bInts.getStatus());
        assertEquals(1L, VariantUtils.countVariantStatuses(bInts.getStatus())[
            VariantOperationStatus.OVERFLOW.getNativeId()]);
      }
    }
  }

  @Test
  void castVariantIntegerRejectsInvalidArguments() {
    try (ColumnVector values = ColumnVector.fromLists(BINARY_TYPE, VariantEncoder.int8(1));
         ColumnVector wrongLength = ColumnVector.fromUnsignedBytes(
             statusId(VariantOperationStatus.SUCCESS), statusId(VariantOperationStatus.SUCCESS))) {
      for (DType type : new DType[] {DType.FLOAT64, DType.UINT8, DType.STRING, DType.BOOL8,
          DType.create(DType.DTypeEnum.DECIMAL64, -2)}) {
        assertThrows(IllegalArgumentException.class,
            () -> VariantUtils.castVariantInteger(values, type).close(), type.toString());
      }
      assertThrows(NullPointerException.class,
          () -> VariantUtils.castVariantInteger(values, null).close());
      assertThrows(IllegalArgumentException.class,
          () -> VariantUtils.castVariantIntegerWithStatus(values, DType.INT64, wrongLength)
              .close());
    }
  }

  @Test
  void castVariantIntegerOnEmptyAndSlicedInput() {
    try (ColumnVector values = ColumnVector.fromLists(
             BINARY_TYPE,
             VariantEncoder.int8(1),
             VariantEncoder.int16(2),
             VariantEncoder.int32(3),
             VariantEncoder.int64(4));
         ColumnVector empty = ColumnVector.fromLists(BINARY_TYPE);
         ColumnVector gotEmpty = VariantUtils.castVariantInteger(empty, DType.INT16);
         ColumnVector expected = ColumnVector.fromBoxedLongs(2L, 3L)) {
      assertEquals(0, gotEmpty.getRowCount());
      assertEquals(DType.INT16, gotEmpty.getType());
      ColumnVector[] slices = values.slice(1, 3);
      try (ColumnVector slice = slices[0];
           ColumnVector got = VariantUtils.castVariantInteger(slice, DType.INT64)) {
        assertColumnsAreEqual(expected, got);
      }
    }
  }

  @Test
  void countVariantStatusesCountsEveryStatus() {
    VariantOperationStatus[] all = VariantOperationStatus.values();
    try (ColumnVector status = ColumnVector.fromUnsignedBytes(
             statusId(VariantOperationStatus.SUCCESS),
             statusId(VariantOperationStatus.SUCCESS),
             statusId(VariantOperationStatus.MISSING_PATH),
             statusId(VariantOperationStatus.VARIANT_NULL),
             statusId(VariantOperationStatus.VARIANT_NULL),
             statusId(VariantOperationStatus.OVERFLOW),
             statusId(VariantOperationStatus.ROW_NULL));
         ColumnVector empty = ColumnVector.fromUnsignedBytes()) {
      long[] counts = VariantUtils.countVariantStatuses(status);
      assertEquals(all.length, counts.length);
      long[] expected = new long[all.length];
      expected[VariantOperationStatus.SUCCESS.getNativeId()] = 2;
      expected[VariantOperationStatus.MISSING_PATH.getNativeId()] = 1;
      expected[VariantOperationStatus.VARIANT_NULL.getNativeId()] = 2;
      expected[VariantOperationStatus.OVERFLOW.getNativeId()] = 1;
      expected[VariantOperationStatus.ROW_NULL.getNativeId()] = 1;
      assertArrayEquals(expected, counts);
      assertArrayEquals(new long[all.length], VariantUtils.countVariantStatuses(empty));
    }
  }

  @Test
  void countVariantStatusesOverManyRowsAndSlices() {
    int rows = 1_000_003;
    int statuses = VariantOperationStatus.values().length;
    byte[] data = new byte[rows];
    for (int i = 0; i < rows; i++) {
      data[i] = (byte) (i % statuses);
    }
    try (ColumnVector status = ColumnVector.fromUnsignedBytes(data)) {
      long[] counts = VariantUtils.countVariantStatuses(status);
      for (int s = 0; s < statuses; s++) {
        assertEquals(rows / statuses + (s < rows % statuses ? 1 : 0), counts[s]);
      }
      ColumnVector[] slices = status.slice(5, 5 + 2 * statuses);
      try (ColumnVector slice = slices[0]) {
        long[] sliceCounts = VariantUtils.countVariantStatuses(slice);
        for (int s = 0; s < statuses; s++) {
          assertEquals(2, sliceCounts[s]);
        }
      }
    }
  }

  @Test
  void countVariantStatusesRejectsInvalidInput() {
    try (ColumnVector notAStatus = ColumnVector.fromUnsignedBytes((byte) 0, (byte) 9);
         ColumnVector wrongType = ColumnVector.fromBytes((byte) 0);
         ColumnVector nullable = ColumnVector.fromBoxedUnsignedBytes((byte) 0, null)) {
      // Only the native count sees the values, and it reports them through CudfException.
      assertThrows(CudfException.class, () -> VariantUtils.countVariantStatuses(notAStatus));
      assertThrows(IllegalArgumentException.class,
          () -> VariantUtils.countVariantStatuses(wrongType));
      assertThrows(IllegalArgumentException.class,
          () -> VariantUtils.countVariantStatuses(nullable));
      assertThrows(NullPointerException.class, () -> VariantUtils.countVariantStatuses(null));
    }
  }

  @Test
  void castBooleanAndStringStatusesUseTheirNativePaths() {
    try (ColumnVector boolValues = ColumnVector.fromLists(
             BINARY_TYPE,
             VariantEncoder.bool(true),
             VariantEncoder.nullValue(),
             VariantEncoder.int8(1),
             bytes(0xfc));
         VariantOperationResult boolResult =
             VariantUtils.castVariantValueWithStatus(boolValues, DType.BOOL8);
         ColumnVector expectedBools = ColumnVector.fromBoxedBooleans(true, null, null, null);
         ColumnVector expectedBoolStatus = ColumnVector.fromUnsignedBytes(
             statusId(VariantOperationStatus.SUCCESS),
             statusId(VariantOperationStatus.VARIANT_NULL),
             statusId(VariantOperationStatus.TYPE_MISMATCH),
             statusId(VariantOperationStatus.MALFORMED_VARIANT));
         ColumnVector stringValues = ColumnVector.fromLists(
             BINARY_TYPE,
             VariantEncoder.string("hi"),
             VariantEncoder.nullValue(),
             VariantEncoder.int32(1),
             bytes(VariantEncoder.header(0x01, 5)));
         VariantOperationResult stringResult =
             VariantUtils.castVariantValueWithStatus(stringValues, DType.STRING);
         ColumnVector expectedStrings = ColumnVector.fromStrings("hi", null, null, null);
         ColumnVector expectedStringStatus = ColumnVector.fromUnsignedBytes(
             statusId(VariantOperationStatus.SUCCESS),
             statusId(VariantOperationStatus.VARIANT_NULL),
             statusId(VariantOperationStatus.TYPE_MISMATCH),
             statusId(VariantOperationStatus.MALFORMED_VARIANT))) {
      assertColumnsAreEqual(expectedBools, boolResult.getValue());
      assertStatusColumnsAreEqual(expectedBoolStatus, boolResult.getStatus());
      assertColumnsAreEqual(expectedStrings, stringResult.getValue());
      assertStatusColumnsAreEqual(expectedStringStatus, stringResult.getStatus());
    }
  }

  @Test
  void castFloatingPointStatusesUseTheirNativePaths() {
    try (ColumnVector values = ColumnVector.fromLists(
             BINARY_TYPE,
             VariantEncoder.float32(1.25f),
             VariantEncoder.float64(-2.5),
             VariantEncoder.nullValue(),
             bytes(VariantEncoder.simple(0x07), 0x01),
             null);
         VariantOperationResult floats =
             VariantUtils.castVariantValueWithStatus(values, DType.FLOAT32);
         VariantOperationResult doubles =
             VariantUtils.castVariantValueWithStatus(values, DType.FLOAT64);
         ColumnVector expectedFloats =
             ColumnVector.fromBoxedFloats(1.25f, null, null, null, null);
         ColumnVector expectedDoubles =
             ColumnVector.fromBoxedDoubles(null, -2.5, null, null, null);
         ColumnVector expectedFloatStatus = ColumnVector.fromUnsignedBytes(
             statusId(VariantOperationStatus.SUCCESS),
             statusId(VariantOperationStatus.TYPE_MISMATCH),
             statusId(VariantOperationStatus.VARIANT_NULL),
             statusId(VariantOperationStatus.TYPE_MISMATCH),
             statusId(VariantOperationStatus.ROW_NULL));
         ColumnVector expectedDoubleStatus = ColumnVector.fromUnsignedBytes(
             statusId(VariantOperationStatus.TYPE_MISMATCH),
             statusId(VariantOperationStatus.SUCCESS),
             statusId(VariantOperationStatus.VARIANT_NULL),
             statusId(VariantOperationStatus.MALFORMED_VARIANT),
             statusId(VariantOperationStatus.ROW_NULL))) {
      assertColumnsAreEqual(expectedFloats, floats.getValue());
      assertColumnsAreEqual(expectedDoubles, doubles.getValue());
      assertStatusColumnsAreEqual(expectedFloatStatus, floats.getStatus());
      assertStatusColumnsAreEqual(expectedDoubleStatus, doubles.getStatus());
    }
  }

  @Test
  void variantPriorStatusRejectsAllValidMasks() {
    try (ColumnVector values = ColumnVector.fromLists(
             BINARY_TYPE, VariantEncoder.int32(7), VariantEncoder.int32(8));
         ColumnVector data = ColumnVector.fromUnsignedBytes((byte) 0, (byte) 0);
         ColumnVector maskOwner =
             ColumnVector.fromBoxedUnsignedBytes((byte) 0, (byte) 0, null);
         ColumnView allValidMaskedStatus = new ColumnView(
             DType.UINT8, 2, Optional.of(0L), data.getData(), maskOwner.getValid());
         CloseableArray<ColumnView> statusViews =
             CloseableArray.wrap(allValidMaskedStatus.splitAsViews(1));
         CloseableArray<ColumnView> valueViews = CloseableArray.wrap(values.splitAsViews(1))) {
      ColumnView slicedStatus = statusViews.get(1);
      ColumnView slicedValues = valueViews.get(1);
      assertEquals(0, allValidMaskedStatus.getNullCount());
      assertNotNull(allValidMaskedStatus.getValid());
      assertEquals(0, slicedStatus.getNullCount());
      assertNotNull(slicedStatus.getValid());
      assertThrows(IllegalArgumentException.class,
          () -> VariantUtils.castVariantValueWithStatus(values, DType.INT32, allValidMaskedStatus));
      assertThrows(IllegalArgumentException.class,
          () -> VariantUtils.castVariantValueWithStatus(slicedValues, DType.INT32, slicedStatus));
    }
  }

  @Test
  void variantPriorStatusSupportsNonzeroOffsetAndEmptyInputs() {
    try (ColumnVector values = ColumnVector.fromLists(
             BINARY_TYPE, VariantEncoder.int32(0), VariantEncoder.int32(7),
             VariantEncoder.int32(8), VariantEncoder.int32(9));
         ColumnVector status = ColumnVector.fromUnsignedBytes(
             statusId(VariantOperationStatus.TYPE_MISMATCH),
             statusId(VariantOperationStatus.SUCCESS),
             statusId(VariantOperationStatus.MISSING_PATH),
             statusId(VariantOperationStatus.SUCCESS));
         CloseableArray<ColumnView> valueViews = CloseableArray.wrap(values.splitAsViews(1));
         CloseableArray<ColumnView> statusViews = CloseableArray.wrap(status.splitAsViews(1));
         VariantOperationResult sliced =
             VariantUtils.castVariantValueWithStatus(
                 valueViews.get(1), DType.INT32, statusViews.get(1));
         ColumnVector expectedValues = ColumnVector.fromBoxedInts(7, null, 9);
         ColumnVector expectedStatus = ColumnVector.fromUnsignedBytes(
             statusId(VariantOperationStatus.SUCCESS),
             statusId(VariantOperationStatus.MISSING_PATH),
             statusId(VariantOperationStatus.SUCCESS));
         ColumnVector emptyValues = ColumnVector.fromLists(BINARY_TYPE);
         ColumnVector emptyStatus = ColumnVector.fromUnsignedBytes();
         VariantOperationResult empty =
             VariantUtils.castVariantValueWithStatus(emptyValues, DType.INT32, emptyStatus)) {
      assertColumnsAreEqual(expectedValues, sliced.getValue());
      assertStatusColumnsAreEqual(expectedStatus, sliced.getStatus());
      assertColumnsAreEqual(expectedStatus, statusViews.get(1));
      assertEquals(0, empty.getValue().getRowCount());
      assertEquals(0, empty.getStatus().getRowCount());
      assertNull(empty.getStatus().getValid());
    }
  }

  @Test
  void variantResultCloseIsIdempotentAndRetainedColumnsRemainValid() {
    try (ColumnVector values = ColumnVector.fromLists(BINARY_TYPE, VariantEncoder.int32(7));
         VariantOperationResult result =
             VariantUtils.castVariantValueWithStatus(values, DType.INT32);
         ColumnVector retainedValue = result.getValue().incRefCount();
         ColumnVector retainedStatus = result.getStatus().incRefCount();
         ColumnVector expectedValue = ColumnVector.fromInts(7);
         ColumnVector expectedStatus = ColumnVector.fromUnsignedBytes((byte) 0)) {
      result.close();
      result.close();
      assertEquals(1, retainedValue.getRefCount());
      assertEquals(1, retainedStatus.getRefCount());
      assertColumnsAreEqual(expectedValue, retainedValue);
      assertColumnsAreEqual(expectedStatus, retainedStatus);
    }
  }

  @Test
  void castVariantValuePropagatesEveryPriorStatusWithoutMutatingInput() {
    try (ColumnVector values = ColumnVector.fromLists(
             BINARY_TYPE,
             VariantEncoder.int32(7),
             VariantEncoder.int32(1),
             VariantEncoder.int32(2),
             VariantEncoder.int32(3),
             VariantEncoder.int32(4),
             VariantEncoder.int32(5),
             VariantEncoder.int32(6),
             VariantEncoder.int32(7),
             VariantEncoder.int8(8));
         ColumnVector priorStatus = ColumnVector.fromUnsignedBytes(
             statusId(VariantOperationStatus.SUCCESS),
             statusId(VariantOperationStatus.ROW_NULL),
             statusId(VariantOperationStatus.MISSING_PATH),
             statusId(VariantOperationStatus.VARIANT_NULL),
             statusId(VariantOperationStatus.TYPE_MISMATCH),
             statusId(VariantOperationStatus.MALFORMED_VARIANT),
             statusId(VariantOperationStatus.OVERFLOW),
             statusId(VariantOperationStatus.INVALID_CONVERSION),
             statusId(VariantOperationStatus.SUCCESS));
         ColumnVector expectedOriginalStatus = ColumnVector.fromUnsignedBytes(
             statusId(VariantOperationStatus.SUCCESS),
             statusId(VariantOperationStatus.ROW_NULL),
             statusId(VariantOperationStatus.MISSING_PATH),
             statusId(VariantOperationStatus.VARIANT_NULL),
             statusId(VariantOperationStatus.TYPE_MISMATCH),
             statusId(VariantOperationStatus.MALFORMED_VARIANT),
             statusId(VariantOperationStatus.OVERFLOW),
             statusId(VariantOperationStatus.INVALID_CONVERSION),
             statusId(VariantOperationStatus.SUCCESS));
         ColumnVector expectedFinalStatus = ColumnVector.fromUnsignedBytes(
             statusId(VariantOperationStatus.SUCCESS),
             statusId(VariantOperationStatus.ROW_NULL),
             statusId(VariantOperationStatus.MISSING_PATH),
             statusId(VariantOperationStatus.VARIANT_NULL),
             statusId(VariantOperationStatus.TYPE_MISMATCH),
             statusId(VariantOperationStatus.MALFORMED_VARIANT),
             statusId(VariantOperationStatus.OVERFLOW),
             statusId(VariantOperationStatus.INVALID_CONVERSION),
             statusId(VariantOperationStatus.TYPE_MISMATCH));
         VariantOperationResult result =
             VariantUtils.castVariantValueWithStatus(values, DType.INT32, priorStatus);
         ColumnVector expectedValues =
             ColumnVector.fromBoxedInts(7, null, null, null, null, null, null, null, null)) {
      assertColumnsAreEqual(expectedValues, result.getValue());
      assertStatusColumnsAreEqual(expectedFinalStatus, result.getStatus());
      assertColumnsAreEqual(expectedOriginalStatus, priorStatus);
    }
  }

  @Test
  void fusedVariantStatusMatchesStagedExtraction() {
    VariantEncoder encoder = new VariantEncoder("x");
    VariantEncoder missingEncoder = new VariantEncoder("y");
    try (ColumnVector variant = ColumnVector.fromStructs(
             VARIANT_TYPE,
             variant(encoder.metadata(), encoder.object(fields(
                 field("x", VariantEncoder.int32(7))))),
             variant(missingEncoder.metadata(), missingEncoder.object(fields(
                 field("y", VariantEncoder.int32(8))))),
             variant(encoder.metadata(), encoder.object(fields(
                 field("x", VariantEncoder.nullValue())))),
             variant(encoder.metadata(), encoder.object(fields(
                 field("x", VariantEncoder.int8(9))))),
             variant(bytes(0x02), encoder.object(fields(
                 field("x", VariantEncoder.int32(10))))),
             null);
         VariantOperationResult raw =
             VariantUtils.getVariantFieldValueWithStatus(variant, "x");
         VariantOperationResult staged = VariantUtils.castVariantValueWithStatus(
             raw.getValue(), DType.INT32, raw.getStatus());
         VariantOperationResult fused =
             VariantUtils.extractVariantFieldWithStatus(variant, "x", DType.INT32);
         ColumnVector expectedValues =
             ColumnVector.fromBoxedInts(7, null, null, null, null, null);
         ColumnVector expectedStatus = ColumnVector.fromUnsignedBytes(
             statusId(VariantOperationStatus.SUCCESS),
             statusId(VariantOperationStatus.MISSING_PATH),
             statusId(VariantOperationStatus.VARIANT_NULL),
             statusId(VariantOperationStatus.TYPE_MISMATCH),
             statusId(VariantOperationStatus.MALFORMED_VARIANT),
             statusId(VariantOperationStatus.ROW_NULL));
         ColumnVector expectedRawStatus = ColumnVector.fromUnsignedBytes(
             statusId(VariantOperationStatus.SUCCESS),
             statusId(VariantOperationStatus.MISSING_PATH),
             statusId(VariantOperationStatus.VARIANT_NULL),
             statusId(VariantOperationStatus.SUCCESS),
             statusId(VariantOperationStatus.MALFORMED_VARIANT),
             statusId(VariantOperationStatus.ROW_NULL))) {
      assertColumnsAreEqual(expectedValues, staged.getValue());
      assertColumnsAreEqual(expectedValues, fused.getValue());
      assertStatusColumnsAreEqual(expectedStatus, staged.getStatus());
      assertStatusColumnsAreEqual(expectedStatus, fused.getStatus());
      assertStatusColumnsAreEqual(expectedRawStatus, raw.getStatus());
    }
  }

  @Test
  void variantStatusSupportsSlicesAndEmptyInputs() {
    try (ColumnVector values = ColumnVector.fromLists(
             BINARY_TYPE,
             VariantEncoder.int8(0),
             VariantEncoder.int32(7),
             null,
             VariantEncoder.int32(9));
         ColumnVector slice = values.subVector(1, 4);
         VariantOperationResult sliced =
             VariantUtils.castVariantValueWithStatus(slice, DType.INT32);
         ColumnVector expectedValues = ColumnVector.fromBoxedInts(7, null, 9);
         ColumnVector expectedStatus = ColumnVector.fromUnsignedBytes(
             statusId(VariantOperationStatus.SUCCESS),
             statusId(VariantOperationStatus.ROW_NULL),
             statusId(VariantOperationStatus.SUCCESS));
         ColumnVector emptyValues = ColumnVector.fromLists(BINARY_TYPE);
         ColumnVector emptyVariant = ColumnVector.fromStructs(VARIANT_TYPE);
         VariantOperationResult emptyCast =
             VariantUtils.castVariantValueWithStatus(emptyValues, DType.INT32);
         VariantOperationResult emptyGet =
             VariantUtils.getVariantFieldValueWithStatus(emptyVariant, "x");
         VariantOperationResult emptyExtract =
             VariantUtils.extractVariantFieldWithStatus(emptyVariant, "x", DType.INT32)) {
      assertColumnsAreEqual(expectedValues, sliced.getValue());
      assertStatusColumnsAreEqual(expectedStatus, sliced.getStatus());
      assertEquals(0, emptyCast.getValue().getRowCount());
      assertEquals(0, emptyCast.getStatus().getRowCount());
      assertEquals(0, emptyGet.getValue().getRowCount());
      assertEquals(0, emptyGet.getStatus().getRowCount());
      assertEquals(0, emptyExtract.getValue().getRowCount());
      assertEquals(0, emptyExtract.getStatus().getRowCount());
      assertEquals(DType.UINT8, emptyCast.getStatus().getType());
      assertEquals(DType.UINT8, emptyGet.getStatus().getType());
      assertEquals(DType.UINT8, emptyExtract.getStatus().getType());
      assertNull(emptyCast.getStatus().getValid());
      assertNull(emptyGet.getStatus().getValid());
      assertNull(emptyExtract.getStatus().getValid());
    }
  }

  @Test
  void variantStatusApisValidateArguments() {
    try (ColumnVector variant = makeXyzVariantColumn();
         ColumnVector values = VariantUtils.getVariantFieldValue(variant, "x");
         ColumnVector wrongType = ColumnVector.fromInts(0, 0, 0);
         ColumnVector wrongSize = ColumnVector.fromUnsignedBytes((byte) 0);
         ColumnVector nullableStatus =
             ColumnVector.fromBoxedUnsignedBytes((byte) 0, null, (byte) 0);
         ColumnVector nonVariant = ColumnVector.fromInts(1, 2, 3)) {
      assertThrows(NullPointerException.class,
          () -> VariantUtils.getVariantFieldValueWithStatus(null, "x"));
      assertThrows(NullPointerException.class,
          () -> VariantUtils.getVariantFieldValueWithStatus(variant, null));
      assertThrows(NullPointerException.class,
          () -> VariantUtils.castVariantValueWithStatus(null, DType.INT32));
      assertThrows(NullPointerException.class,
          () -> VariantUtils.castVariantValueWithStatus(values, null));
      assertThrows(NullPointerException.class,
          () -> VariantUtils.castVariantValueWithStatus(values, DType.INT32, null));
      assertThrows(NullPointerException.class,
          () -> VariantUtils.extractVariantFieldWithStatus(null, "x", DType.INT32));
      assertThrows(NullPointerException.class,
          () -> VariantUtils.extractVariantFieldWithStatus(variant, null, DType.INT32));
      assertThrows(NullPointerException.class,
          () -> VariantUtils.extractVariantFieldWithStatus(variant, "x", null));

      assertThrows(IllegalArgumentException.class,
          () -> VariantUtils.castVariantValueWithStatus(values, DType.UINT32));
      assertThrows(IllegalArgumentException.class,
          () -> VariantUtils.extractVariantFieldWithStatus(variant, "x", DType.UINT32));
      assertThrows(IllegalArgumentException.class,
          () -> VariantUtils.castVariantValueWithStatus(values, DType.INT32, wrongType));
      assertThrows(IllegalArgumentException.class,
          () -> VariantUtils.castVariantValueWithStatus(values, DType.INT32, wrongSize));
      assertThrows(IllegalArgumentException.class,
          () -> VariantUtils.castVariantValueWithStatus(values, DType.INT32, nullableStatus));

      assertThrows(CudfException.class,
          () -> VariantUtils.getVariantFieldValueWithStatus(variant, "$.x["));
      assertThrows(CudfException.class,
          () -> VariantUtils.extractVariantFieldWithStatus(variant, "$.x[", DType.INT32));
      assertThrows(CudfException.class,
          () -> VariantUtils.getVariantFieldValueWithStatus(nonVariant, "x"));
      assertThrows(CudfException.class,
          () -> VariantUtils.castVariantValueWithStatus(nonVariant, DType.INT32));
      assertThrows(CudfException.class,
          () -> VariantUtils.extractVariantFieldWithStatus(nonVariant, "x", DType.INT32));
    }
  }

  @Test
  void decimalStatusCoversAllWidthsAndScaleForwarding() {
    VariantEncoder encoder = new VariantEncoder("x");
    DType[] targets = {
        DType.create(DType.DTypeEnum.DECIMAL32, -2),
        DType.create(DType.DTypeEnum.DECIMAL64, -2),
        DType.create(DType.DTypeEnum.DECIMAL128, -2)
    };
    try (ColumnVector variant = ColumnVector.fromStructs(
             VARIANT_TYPE,
             variant(encoder.metadata(), encoder.object(fields(
                 field("x", VariantEncoder.decimal4(1234, 2))))),
             variant(encoder.metadata(), encoder.object(fields(
                 field("x", VariantEncoder.decimal8(-5678, 2))))),
             variant(encoder.metadata(), encoder.object(fields(
                 field("x", VariantEncoder.decimal16(BigInteger.valueOf(9012), 2))))));
         VariantOperationResult raw = VariantUtils.getVariantFieldValueWithStatus(variant, "x");
         ColumnVector expectedStatus =
             ColumnVector.fromUnsignedBytes((byte) 0, (byte) 0, (byte) 0)) {
      for (DType target : targets) {
        try (ColumnVector expected = VariantUtils.castVariantValue(raw.getValue(), target);
             VariantOperationResult direct =
                 VariantUtils.castVariantValueWithStatus(raw.getValue(), target);
             VariantOperationResult staged =
                 VariantUtils.castVariantValueWithStatus(raw.getValue(), target, raw.getStatus());
             VariantOperationResult fused =
                 VariantUtils.extractVariantFieldWithStatus(variant, "x", target)) {
          assertEquals(target, direct.getValue().getType());
          assertColumnsAreEqual(expected, direct.getValue());
          assertColumnsAreEqual(expected, staged.getValue());
          assertColumnsAreEqual(expected, fused.getValue());
          assertStatusColumnsAreEqual(expectedStatus, direct.getStatus());
          assertStatusColumnsAreEqual(expectedStatus, staged.getStatus());
          assertStatusColumnsAreEqual(expectedStatus, fused.getStatus());
          assertStatusColumnsAreEqual(expectedStatus, raw.getStatus());
        }
      }
    }
  }

  @Test
  void decimalStatusPreservesOverflowAndMalformedOutcomes() {
    DType target = DType.create(DType.DTypeEnum.DECIMAL32, -2);
    try (ColumnVector values = ColumnVector.fromLists(
             BINARY_TYPE,
             VariantEncoder.decimal4(1234, 2),
             VariantEncoder.decimal8((long) Integer.MAX_VALUE + 1, 2),
             VariantEncoder.decimal16(BigInteger.ONE, 39),
             VariantEncoder.primitiveHeader(8),
             VariantEncoder.nullValue(), null, VariantEncoder.int32(1));
         VariantOperationResult direct = VariantUtils.castVariantValueWithStatus(values, target);
         ColumnVector expectedValues = ColumnVector.decimalFromBoxedInts(
             -2, 1234, null, null, null, null, null, null);
         ColumnVector expectedStatus = ColumnVector.fromUnsignedBytes(
             statusId(VariantOperationStatus.SUCCESS),
             statusId(VariantOperationStatus.OVERFLOW),
             statusId(VariantOperationStatus.MALFORMED_VARIANT),
             statusId(VariantOperationStatus.MALFORMED_VARIANT),
             statusId(VariantOperationStatus.VARIANT_NULL),
             statusId(VariantOperationStatus.ROW_NULL),
             statusId(VariantOperationStatus.TYPE_MISMATCH))) {
      assertColumnsAreEqual(expectedValues, direct.getValue());
      assertStatusColumnsAreEqual(expectedStatus, direct.getStatus());
    }
  }

  @Test
  void variantPathsPreserveEmbeddedNulAcrossAllExtractionApis() {
    String key = "a\0b";
    VariantEncoder encoder = new VariantEncoder("a", key);
    try (ColumnVector variant = ColumnVector.fromStructs(
             VARIANT_TYPE, variant(encoder.metadata(), encoder.object(fields(
                 field("a", VariantEncoder.int32(7)),
                 field(key, VariantEncoder.int32(42))))));
         ColumnVector expectedRaw = ColumnVector.fromLists(BINARY_TYPE, VariantEncoder.int32(42));
         ColumnVector expectedValue = ColumnVector.fromInts(42);
         ColumnVector expectedStatus = ColumnVector.fromUnsignedBytes((byte) 0)) {
      for (String path : new String[] {key, "$." + key}) {
        try (ColumnVector raw = VariantUtils.getVariantFieldValue(variant, path);
             ColumnVector fused = VariantUtils.extractVariantField(variant, path, DType.INT32);
             VariantOperationResult rawStatus =
                 VariantUtils.getVariantFieldValueWithStatus(variant, path);
             VariantOperationResult fusedStatus =
                 VariantUtils.extractVariantFieldWithStatus(variant, path, DType.INT32)) {
          assertColumnsAreEqual(expectedRaw, raw);
          assertColumnsAreEqual(expectedValue, fused);
          assertColumnsAreEqual(expectedRaw, rawStatus.getValue());
          assertStatusColumnsAreEqual(expectedStatus, rawStatus.getStatus());
          assertColumnsAreEqual(expectedValue, fusedStatus.getValue());
          assertStatusColumnsAreEqual(expectedStatus, fusedStatus.getStatus());
        }
      }
    }
  }

  @Test
  void variantResultCloseAttemptsBothColumnsWhenCallbacksThrow() {
    RuntimeException shared = new IllegalStateException("shared close failure");
    // The CUDA exception below is only a Java callback failure; it does not poison the GPU.
    Throwable[][] failures = {
        {new IllegalStateException("value close"), new IllegalArgumentException("status close")},
        {new AssertionError("value close"), new AssertionError("status close")},
        {new CudaFatalException("callback failure", 719),
            new IllegalStateException("status close")},
        {shared, shared}
    };
    for (Throwable[] failure : failures) {
      try (ColumnVector values = ColumnVector.fromLists(BINARY_TYPE, VariantEncoder.int32(7))) {
        VariantOperationResult result =
            VariantUtils.castVariantValueWithStatus(values, DType.INT32);
        ColumnVector value = result.getValue();
        ColumnVector status = result.getStatus();
        try {
          ColumnVector[] columns = {value, status};
          for (int i = 0; i < columns.length; i++) {
            Throwable callbackFailure = failure[i];
            columns[i].setEventHandler((column, refCount) -> {
              if (callbackFailure instanceof Error) {
                throw (Error) callbackFailure;
              }
              throw (RuntimeException) callbackFailure;
            });
          }
          Throwable thrown = assertThrows(Throwable.class, result::close);
          assertSame(failure[0], thrown);
          assertEquals(0, value.getRefCount());
          assertEquals(0, status.getRefCount());
          if (failure[0] == failure[1]) {
            assertEquals(0, thrown.getSuppressed().length);
          } else {
            assertEquals(1, thrown.getSuppressed().length);
            assertSame(failure[1], thrown.getSuppressed()[0]);
          }
          assertDoesNotThrow(result::close);
        } finally {
          // Also clean up correctly if this regression test is run against the old implementation.
          value.setEventHandler(null);
          status.setEventHandler(null);
          if (value.getRefCount() > 0) {
            value.close();
          }
          if (status.getRefCount() > 0) {
            status.close();
          }
        }
      }
    }
  }

  @Test
  void variantResultSupportsConcurrentClose() throws Exception {
    try (ColumnVector values = ColumnVector.fromLists(BINARY_TYPE, VariantEncoder.int32(7))) {
      for (int iteration = 0; iteration < 32; iteration++) {
        try (VariantOperationResult result =
                 VariantUtils.castVariantValueWithStatus(values, DType.INT32);
             ScopedExecutor workers = new ScopedExecutor(8)) {
          ColumnVector value = result.getValue();
          ColumnVector status = result.getStatus();
          AtomicInteger valueCloses = new AtomicInteger();
          AtomicInteger statusCloses = new AtomicInteger();
          value.setEventHandler((column, refCount) -> valueCloses.incrementAndGet());
          status.setEventHandler((column, refCount) -> statusCloses.incrementAndGet());
          CountDownLatch ready = new CountDownLatch(8);
          CountDownLatch start = new CountDownLatch(1);
          List<Future<?>> closes = new ArrayList<>();
          try {
            for (int i = 0; i < 8; i++) {
              closes.add(workers.executor.submit(() -> {
                ready.countDown();
                if (!start.await(10, TimeUnit.SECONDS)) {
                  throw new AssertionError("concurrent close was not started");
                }
                result.close();
                return null;
              }));
            }
            assertTrue(ready.await(10, TimeUnit.SECONDS));
            start.countDown();
            for (Future<?> close : closes) {
              close.get(10, TimeUnit.SECONDS);
            }
            assertEquals(1, valueCloses.get());
            assertEquals(1, statusCloses.get());
            assertEquals(0, value.getRefCount());
            assertEquals(0, status.getRefCount());
          } finally {
            start.countDown();
          }
        }
      }
    }
  }

  @Test
  void variantResultClosesWithoutHoldingMonitorAcrossCallbacks() throws Exception {
    CountDownLatch enteredCallback = new CountDownLatch(1);
    CountDownLatch releaseCallback = new CountDownLatch(1);
    try (ColumnVector values = ColumnVector.fromLists(BINARY_TYPE, VariantEncoder.int32(7));
         VariantOperationResult result =
             VariantUtils.castVariantValueWithStatus(values, DType.INT32);
         ScopedExecutor workers = new ScopedExecutor(2)) {
      ColumnVector value = result.getValue();
      ColumnVector status = result.getStatus();
      AtomicInteger valueCloses = new AtomicInteger();
      AtomicInteger statusCloses = new AtomicInteger();
      value.setEventHandler((column, refCount) -> {
        valueCloses.incrementAndGet();
        enteredCallback.countDown();
        assertFalse(Thread.holdsLock(result));
        try {
          assertTrue(releaseCallback.await(10, TimeUnit.SECONDS));
        } catch (InterruptedException failure) {
          Thread.currentThread().interrupt();
          throw new AssertionError(failure);
        }
        result.close();
      });
      status.setEventHandler((column, refCount) -> statusCloses.incrementAndGet());
      Future<?> owner = workers.executor.submit(result::close);
      try {
        assertTrue(enteredCallback.await(10, TimeUnit.SECONDS));
        // This close must not wait for the first caller's callback to finish.
        workers.executor.submit(result::close).get(10, TimeUnit.SECONDS);
        assertEquals(1, valueCloses.get());
        assertEquals(0, statusCloses.get());
      } finally {
        releaseCallback.countDown();
      }
      owner.get(10, TimeUnit.SECONDS);
      assertEquals(1, valueCloses.get());
      assertEquals(1, statusCloses.get());
      assertEquals(0, value.getRefCount());
      assertEquals(0, status.getRefCount());
    } finally {
      releaseCallback.countDown();
    }
  }

  @Test
  void variantStructStatusExtractionSupportsNonzeroOffsets() {
    VariantEncoder encoder = new VariantEncoder("x");
    try (ColumnVector variant = ColumnVector.fromStructs(
             VARIANT_TYPE,
             variant(encoder.metadata(), encoder.object(fields())),
             variant(encoder.metadata(), encoder.object(fields(
                 field("x", VariantEncoder.int32(7))))),
             variant(encoder.metadata(), encoder.object(fields(
                 field("x", VariantEncoder.int8(8))))),
             variant(encoder.metadata(), encoder.object(fields(
                 field("x", VariantEncoder.nullValue())))),
             null,
             variant(encoder.metadata(), encoder.object(fields())));
         CloseableArray<ColumnView> views = CloseableArray.wrap(variant.splitAsViews(1));
         VariantOperationResult raw =
             VariantUtils.getVariantFieldValueWithStatus(views.get(1), "x");
         VariantOperationResult fused =
             VariantUtils.extractVariantFieldWithStatus(views.get(1), "x", DType.INT32);
         ColumnVector expectedRaw = ColumnVector.fromLists(BINARY_TYPE,
             VariantEncoder.int32(7), VariantEncoder.int8(8), VariantEncoder.nullValue(),
             null, null);
         ColumnVector expectedValues = ColumnVector.fromBoxedInts(7, null, null, null, null);
         ColumnVector expectedRawStatus = ColumnVector.fromUnsignedBytes(
             statusId(VariantOperationStatus.SUCCESS), statusId(VariantOperationStatus.SUCCESS),
             statusId(VariantOperationStatus.VARIANT_NULL),
             statusId(VariantOperationStatus.ROW_NULL),
             statusId(VariantOperationStatus.MISSING_PATH));
         ColumnVector expectedFusedStatus = ColumnVector.fromUnsignedBytes(
             statusId(VariantOperationStatus.SUCCESS),
             statusId(VariantOperationStatus.TYPE_MISMATCH),
             statusId(VariantOperationStatus.VARIANT_NULL),
             statusId(VariantOperationStatus.ROW_NULL),
             statusId(VariantOperationStatus.MISSING_PATH))) {
      assertColumnsAreEqual(expectedRaw, raw.getValue());
      assertStatusColumnsAreEqual(expectedRawStatus, raw.getStatus());
      assertColumnsAreEqual(expectedValues, fused.getValue());
      assertStatusColumnsAreEqual(expectedFusedStatus, fused.getStatus());
    }
  }

  @Test
  void decimalStatusUsesPositiveScaleWithExplicitExpectedValues() {
    VariantEncoder encoder = new VariantEncoder("x");
    try (ColumnVector variant = ColumnVector.fromStructs(VARIANT_TYPE,
             variant(encoder.metadata(), encoder.object(fields(
                 field("x", VariantEncoder.decimal4(12345, 0))))),
             variant(encoder.metadata(), encoder.object(fields(
                 field("x", VariantEncoder.decimal8(-12345, 0))))),
             variant(encoder.metadata(), encoder.object(fields(
                 field("x", VariantEncoder.decimal16(BigInteger.valueOf(12345), 2))))));
         VariantOperationResult raw = VariantUtils.getVariantFieldValueWithStatus(variant, "x");
         ColumnVector expected32 = ColumnVector.decimalFromInts(2, 123, -123, 1);
         ColumnVector expected64 = ColumnVector.decimalFromLongs(2, 123, -123, 1);
         ColumnVector expected128 = ColumnVector.decimalFromBigInt(
             2, BigInteger.valueOf(123), BigInteger.valueOf(-123), BigInteger.ONE);
         ColumnVector expectedStatus =
             ColumnVector.fromUnsignedBytes((byte) 0, (byte) 0, (byte) 0)) {
      for (ColumnVector expected : new ColumnVector[] {expected32, expected64, expected128}) {
        DType target = expected.getType();
        try (VariantOperationResult direct =
                 VariantUtils.castVariantValueWithStatus(raw.getValue(), target);
             VariantOperationResult staged =
                 VariantUtils.castVariantValueWithStatus(raw.getValue(), target, raw.getStatus());
             VariantOperationResult fused =
                 VariantUtils.extractVariantFieldWithStatus(variant, "x", target)) {
          assertColumnsAreEqual(expected, direct.getValue());
          assertColumnsAreEqual(expected, staged.getValue());
          assertColumnsAreEqual(expected, fused.getValue());
          assertStatusColumnsAreEqual(expectedStatus, direct.getStatus());
          assertStatusColumnsAreEqual(expectedStatus, staged.getStatus());
          assertStatusColumnsAreEqual(expectedStatus, fused.getStatus());
          assertStatusColumnsAreEqual(expectedStatus, raw.getStatus());
        }
      }
    }
  }

  @Test
  void castTimestampValuesPreservesPayloadForBothUnitsAndEncodings() {
    for (boolean nanoseconds : new boolean[] {false, true}) {
      DType target = nanoseconds ? DType.TIMESTAMP_NANOSECONDS : DType.TIMESTAMP_MICROSECONDS;
      for (boolean ntz : new boolean[] {false, true}) {
        try (ColumnVector values = ColumnVector.fromLists(
                 BINARY_TYPE,
                 VariantEncoder.timestamp(Long.MIN_VALUE, nanoseconds, ntz),
                 VariantEncoder.timestamp(-1700000000000123L, nanoseconds, ntz),
                 VariantEncoder.timestamp(-1, nanoseconds, ntz),
                 VariantEncoder.timestamp(0, nanoseconds, ntz),
                 VariantEncoder.timestamp(1, nanoseconds, ntz),
                 VariantEncoder.timestamp(1700000000000123L, nanoseconds, ntz),
                 VariantEncoder.timestamp(Long.MAX_VALUE, nanoseconds, ntz));
             ColumnVector result = VariantUtils.castVariantValue(values, target);
             ColumnVector ticks = ColumnVector.fromLongs(
                 Long.MIN_VALUE, -1700000000000123L, -1, 0, 1, 1700000000000123L, Long.MAX_VALUE);
             ColumnVector expected = ticks.castTo(target)) {
          assertColumnsAreEqual(expected, result);
        }
      }
    }
  }

  @Test
  void extractTimestampValuesPreservesPayloadForBothUnitsAndEncodings() {
    VariantEncoder encoder = new VariantEncoder("time");
    for (boolean nanoseconds : new boolean[] {false, true}) {
      DType target = nanoseconds ? DType.TIMESTAMP_NANOSECONDS : DType.TIMESTAMP_MICROSECONDS;
      for (boolean ntz : new boolean[] {false, true}) {
        List<StructData> rows = new ArrayList<>();
        for (long ticks : new long[] {
            Long.MIN_VALUE, -1700000000000123L, -1, 0, 1, 1700000000000123L, Long.MAX_VALUE}) {
          rows.add(variant(encoder.metadata(), encoder.object(fields(
              field("time", VariantEncoder.timestamp(ticks, nanoseconds, ntz))))));
        }
        try (ColumnVector values = ColumnVector.fromStructs(
                 VARIANT_TYPE, rows.toArray(new StructData[0]));
             ColumnVector result = VariantUtils.extractVariantField(values, "$.time", target);
             ColumnVector ticks = ColumnVector.fromLongs(
                 Long.MIN_VALUE, -1700000000000123L, -1, 0, 1, 1700000000000123L, Long.MAX_VALUE);
             ColumnVector expected = ticks.castTo(target)) {
          assertColumnsAreEqual(expected, result);
        }
      }
    }
  }

  @Test
  void castTimestampSliceRejectsOtherUnitsTypesAndTruncatedPayloads() {
    for (boolean nanoseconds : new boolean[] {false, true}) {
      DType target = nanoseconds ? DType.TIMESTAMP_NANOSECONDS : DType.TIMESTAMP_MICROSECONDS;
      List<Byte> truncated = new ArrayList<>(VariantEncoder.timestamp(123, nanoseconds, false));
      truncated.remove(truncated.size() - 1);
      try (ColumnVector values = ColumnVector.fromLists(
               BINARY_TYPE,
               VariantEncoder.int8(0),
               VariantEncoder.timestamp(7, nanoseconds, false),
               VariantEncoder.timestamp(-7, nanoseconds, true),
               VariantEncoder.timestamp(7, !nanoseconds, false),
               VariantEncoder.timestamp(-7, !nanoseconds, true),
               VariantEncoder.int64(7),
               VariantEncoder.string("2026-10-23"),
               VariantEncoder.nullValue(),
               VariantEncoder.primitiveHeader(nanoseconds ? 18 : 12),
               truncated,
               null);
           ColumnVector sliced = values.subVector(1, 11);
           ColumnVector result = VariantUtils.castVariantValue(sliced, target);
           ColumnVector ticks = ColumnVector.fromBoxedLongs(
               7L, -7L, null, null, null, null, null, null, null, null);
           ColumnVector expected = ticks.castTo(target)) {
        assertColumnsAreEqual(expected, result);
      }
    }
  }

  @Test
  void extractTimestampSlicePreservesNullsAndRejectsMismatches() {
    VariantEncoder encoder = new VariantEncoder("time");
    for (boolean nanoseconds : new boolean[] {false, true}) {
      DType target = nanoseconds ? DType.TIMESTAMP_NANOSECONDS : DType.TIMESTAMP_MICROSECONDS;
      List<Byte> truncated = new ArrayList<>(VariantEncoder.timestamp(123, nanoseconds, true));
      truncated.remove(truncated.size() - 1);
      try (ColumnVector values = ColumnVector.fromStructs(
               VARIANT_TYPE,
               variant(encoder.metadata(), encoder.object(fields())),
               variant(encoder.metadata(), encoder.object(fields(
                   field("time", VariantEncoder.timestamp(7, nanoseconds, false))))),
               variant(encoder.metadata(), encoder.object(fields(
                   field("time", VariantEncoder.timestamp(-7, nanoseconds, true))))),
               variant(encoder.metadata(), encoder.object(fields(
                   field("time", VariantEncoder.timestamp(7, !nanoseconds, false))))),
               variant(encoder.metadata(), encoder.object(fields(
                   field("time", VariantEncoder.timestamp(-7, !nanoseconds, true))))),
               variant(encoder.metadata(), encoder.object(fields(
                   field("time", VariantEncoder.int64(7))))),
               variant(encoder.metadata(), encoder.object(fields(
                   field("time", VariantEncoder.nullValue())))),
               variant(encoder.metadata(), encoder.object(fields(
                   field("time", VariantEncoder.primitiveHeader(nanoseconds ? 19 : 13))))),
               variant(encoder.metadata(), encoder.object(fields(field("time", truncated)))),
               variant(encoder.metadata(), encoder.object(fields())),
               null);
           ColumnVector sliced = values.subVector(1, 11);
           ColumnVector result = VariantUtils.extractVariantField(sliced, "time", target);
           ColumnVector ticks = ColumnVector.fromBoxedLongs(
               7L, -7L, null, null, null, null, null, null, null, null);
           ColumnVector expected = ticks.castTo(target)) {
        assertColumnsAreEqual(expected, result);
      }
    }
  }

  @Test
  void timestampMixedRowsCrossValidityMaskBoundaries() {
    VariantEncoder encoder = new VariantEncoder("time");
    for (boolean nanoseconds : new boolean[] {false, true}) {
      DType target = nanoseconds ? DType.TIMESTAMP_NANOSECONDS : DType.TIMESTAMP_MICROSECONDS;
      List<List<Byte>> rawRows = new ArrayList<>();
      List<StructData> variantRows = new ArrayList<>();
      // Slice away three leading nulls to exercise an unaligned input offset as well as
      // multiple 32-bit validity words, including a partially populated final word.
      for (int i = 0; i < 3; i++) {
        rawRows.add(null);
        variantRows.add(null);
      }
      Long[] expectedTicks = new Long[161];
      for (int i = 0; i < expectedTicks.length; i++) {
        List<Byte> value;
        switch (i % 8) {
          case 0:
            expectedTicks[i] = (long) i + 1;
            value = VariantEncoder.timestamp(expectedTicks[i], nanoseconds, false);
            break;
          case 1:
            expectedTicks[i] = -(long) i - 1;
            value = VariantEncoder.timestamp(expectedTicks[i], nanoseconds, true);
            break;
          case 2:
            value = VariantEncoder.timestamp(i, !nanoseconds, false);
            break;
          case 3:
            value = VariantEncoder.timestamp(i, !nanoseconds, true);
            break;
          case 4:
            rawRows.add(null);
            variantRows.add(null);
            continue;
          case 5:
            value = VariantEncoder.nullValue();
            break;
          case 6:
            value = new ArrayList<>(VariantEncoder.timestamp(i, nanoseconds, true));
            value.remove(value.size() - 1);
            break;
          default:
            value = VariantEncoder.int64(i);
            break;
        }
        rawRows.add(value);
        variantRows.add(variant(encoder.metadata(), encoder.object(fields(field("time", value)))));
      }
      @SuppressWarnings("unchecked")
      List<Byte>[] encodedRows = (List<Byte>[]) rawRows.toArray(new List<?>[0]);
      try (ColumnVector raw = ColumnVector.fromLists(BINARY_TYPE, encodedRows);
           ColumnVector structs = ColumnVector.fromStructs(
               VARIANT_TYPE, variantRows.toArray(new StructData[0]));
           CloseableArray<ColumnView> rawViews = CloseableArray.wrap(raw.splitAsViews(3));
           CloseableArray<ColumnView> structViews = CloseableArray.wrap(structs.splitAsViews(3));
           ColumnVector cast = VariantUtils.castVariantValue(rawViews.get(1), target);
           ColumnVector extracted =
               VariantUtils.extractVariantField(structViews.get(1), "time", target);
           ColumnVector ticks = ColumnVector.fromBoxedLongs(expectedTicks);
           ColumnVector expected = ticks.castTo(target)) {
        assertColumnsAreEqual(expected, cast);
        assertColumnsAreEqual(expected, extracted);
      }
    }
  }

  @Test
  void timestampTargetsSupportEmptyAndAllNullInputs() {
    for (DType target : new DType[] {
        DType.TIMESTAMP_MICROSECONDS, DType.TIMESTAMP_NANOSECONDS}) {
      try (ColumnVector emptyValues = ColumnVector.fromLists(BINARY_TYPE);
           ColumnVector emptyVariant = ColumnVector.fromStructs(VARIANT_TYPE);
           ColumnVector emptyCast = VariantUtils.castVariantValue(emptyValues, target);
           ColumnVector emptyExtract =
               VariantUtils.extractVariantField(emptyVariant, "time", target);
           ColumnVector nullValues = ColumnVector.fromLists(BINARY_TYPE, null, null);
           ColumnVector nullVariant = ColumnVector.fromStructs(VARIANT_TYPE, null, null);
           ColumnVector nullCast = VariantUtils.castVariantValue(nullValues, target);
           ColumnVector nullExtract = VariantUtils.extractVariantField(nullVariant, "time", target);
           ColumnVector nullTicks = ColumnVector.fromBoxedLongs(null, null);
           ColumnVector expectedNulls = nullTicks.castTo(target)) {
        assertEquals(target, emptyCast.getType());
        assertEquals(target, emptyExtract.getType());
        assertEquals(0, emptyCast.getRowCount());
        assertEquals(0, emptyExtract.getRowCount());
        assertColumnsAreEqual(expectedNulls, nullCast);
        assertColumnsAreEqual(expectedNulls, nullExtract);
      }
    }
  }

  @Test
  void timestampTargetsRejectUnsupportedUnits() {
    try (ColumnVector values = ColumnVector.fromLists(
             BINARY_TYPE, VariantEncoder.timestamp(7, false, false));
         ColumnVector variant = makeXyzVariantColumn();
         ColumnVector emptyValues = ColumnVector.fromLists(BINARY_TYPE);
         ColumnVector emptyVariant = ColumnVector.fromStructs(VARIANT_TYPE)) {
      for (DType target : new DType[] {
          DType.TIMESTAMP_SECONDS, DType.TIMESTAMP_MILLISECONDS, DType.TIMESTAMP_DAYS}) {
        assertThrows(IllegalArgumentException.class,
            () -> VariantUtils.castVariantValue(values, target));
        assertThrows(IllegalArgumentException.class,
            () -> VariantUtils.extractVariantField(variant, "x", target));
        assertThrows(IllegalArgumentException.class,
            () -> VariantUtils.castVariantValue(emptyValues, target));
        assertThrows(IllegalArgumentException.class,
            () -> VariantUtils.extractVariantField(emptyVariant, "x", target));
      }
    }
  }

  @Test
  void variantLogicalTypeIdsMatchNativeValues() {
    VariantLogicalType[] types = {
        VariantLogicalType.OBJECT,
        VariantLogicalType.ARRAY,
        VariantLogicalType.NULL_VALUE,
        VariantLogicalType.BOOLEAN,
        VariantLogicalType.LONG_VALUE,
        VariantLogicalType.STRING,
        VariantLogicalType.DOUBLE_VALUE,
        VariantLogicalType.DECIMAL,
        VariantLogicalType.DATE,
        VariantLogicalType.TIMESTAMP,
        VariantLogicalType.TIMESTAMP_NTZ,
        VariantLogicalType.FLOAT_VALUE,
        VariantLogicalType.BINARY,
        VariantLogicalType.UUID,
        VariantLogicalType.TIME_NTZ
    };

    for (int nativeId = 0; nativeId < types.length; nativeId++) {
      assertEquals(nativeId, types[nativeId].getNativeId());
      assertEquals(types[nativeId], VariantLogicalType.fromNative(nativeId));
    }
    assertThrows(IllegalArgumentException.class, () -> VariantLogicalType.fromNative(-1));
    assertThrows(IllegalArgumentException.class, () -> VariantLogicalType.fromNative(15));
  }

  @Test
  void getVariantTypeIdCoversLogicalTypesAndPhysicalAliases() {
    // get_variant_type_id intentionally classifies only the header byte. Supplying header-only
    // blobs here both pins every physical-to-logical mapping and verifies that truncated payloads
    // with recognized headers remain classifiable.
    try (ColumnVector values = ColumnVector.fromLists(
             BINARY_TYPE,
             VariantEncoder.containerHeader(false),       // OBJECT
             VariantEncoder.containerHeader(true),        // ARRAY
             VariantEncoder.primitiveHeader(0),            // NULL_VALUE
             VariantEncoder.primitiveHeader(1),            // BOOLEAN_TRUE
             VariantEncoder.primitiveHeader(2),            // BOOLEAN_FALSE
             VariantEncoder.primitiveHeader(3),            // INT8
             VariantEncoder.primitiveHeader(4),            // INT16
             VariantEncoder.primitiveHeader(5),            // INT32
             VariantEncoder.primitiveHeader(6),            // INT64
             VariantEncoder.shortStringHeader(0),          // SHORT_STRING
             VariantEncoder.primitiveHeader(16),           // LONG_STRING
             VariantEncoder.primitiveHeader(7),            // FLOAT64
             VariantEncoder.primitiveHeader(8),            // DECIMAL4
             VariantEncoder.primitiveHeader(9),            // DECIMAL8
             VariantEncoder.primitiveHeader(10),           // DECIMAL16
             VariantEncoder.primitiveHeader(11),           // DATE
             VariantEncoder.primitiveHeader(12),           // TIMESTAMP_MICROS
             VariantEncoder.primitiveHeader(18),           // TIMESTAMP_NANOS
             VariantEncoder.primitiveHeader(13),           // TIMESTAMP_NTZ_MICROS
             VariantEncoder.primitiveHeader(19),           // TIMESTAMP_NTZ_NANOS
             VariantEncoder.primitiveHeader(14),           // FLOAT32
             VariantEncoder.primitiveHeader(15),           // BINARY
             VariantEncoder.primitiveHeader(20),           // UUID
             VariantEncoder.primitiveHeader(17));          // TIME_NTZ_MICROS
         ColumnVector result = VariantUtils.getVariantTypeId(values);
         ColumnVector expected = ColumnVector.fromUnsignedBytes(
             (byte) VariantLogicalType.OBJECT.getNativeId(),
             (byte) VariantLogicalType.ARRAY.getNativeId(),
             (byte) VariantLogicalType.NULL_VALUE.getNativeId(),
             (byte) VariantLogicalType.BOOLEAN.getNativeId(),
             (byte) VariantLogicalType.BOOLEAN.getNativeId(),
             (byte) VariantLogicalType.LONG_VALUE.getNativeId(),
             (byte) VariantLogicalType.LONG_VALUE.getNativeId(),
             (byte) VariantLogicalType.LONG_VALUE.getNativeId(),
             (byte) VariantLogicalType.LONG_VALUE.getNativeId(),
             (byte) VariantLogicalType.STRING.getNativeId(),
             (byte) VariantLogicalType.STRING.getNativeId(),
             (byte) VariantLogicalType.DOUBLE_VALUE.getNativeId(),
             (byte) VariantLogicalType.DECIMAL.getNativeId(),
             (byte) VariantLogicalType.DECIMAL.getNativeId(),
             (byte) VariantLogicalType.DECIMAL.getNativeId(),
             (byte) VariantLogicalType.DATE.getNativeId(),
             (byte) VariantLogicalType.TIMESTAMP.getNativeId(),
             (byte) VariantLogicalType.TIMESTAMP.getNativeId(),
             (byte) VariantLogicalType.TIMESTAMP_NTZ.getNativeId(),
             (byte) VariantLogicalType.TIMESTAMP_NTZ.getNativeId(),
             (byte) VariantLogicalType.FLOAT_VALUE.getNativeId(),
             (byte) VariantLogicalType.BINARY.getNativeId(),
             (byte) VariantLogicalType.UUID.getNativeId(),
             (byte) VariantLogicalType.TIME_NTZ.getNativeId())) {
      assertEquals(DType.UINT8, result.getType());
      assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void getVariantTypeIdNullAndInvalidHeaderBehavior() {
    try (ColumnVector values = ColumnVector.fromLists(
             BINARY_TYPE,
             VariantEncoder.primitiveHeader(0),
             null,
             bytes(),
             bytes(0xfc),
             VariantEncoder.primitiveHeader(6));
         ColumnVector result = VariantUtils.getVariantTypeId(values);
         ColumnVector expected = ColumnVector.fromBoxedUnsignedBytes(
             (byte) VariantLogicalType.NULL_VALUE.getNativeId(),
             null,
             null,
             null,
             (byte) VariantLogicalType.LONG_VALUE.getNativeId())) {
      assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void getVariantTypeIdAcceptsExtractedValues() {
    try (ColumnVector variant = makeXyzVariantColumn();
         ColumnVector values = VariantUtils.getVariantFieldValue(variant, "x");
         ColumnVector result = VariantUtils.getVariantTypeId(values);
         ColumnVector expected = ColumnVector.fromBoxedUnsignedBytes(
             (byte) VariantLogicalType.LONG_VALUE.getNativeId(),
             (byte) VariantLogicalType.LONG_VALUE.getNativeId(),
             null)) {
      assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void getVariantTypeIdSupportsSlicedInput() {
    try (ColumnVector values = ColumnVector.fromLists(
             BINARY_TYPE,
             VariantEncoder.primitiveHeader(0),
             VariantEncoder.containerHeader(true),
             VariantEncoder.primitiveHeader(14),
             VariantEncoder.shortStringHeader(0),
             VariantEncoder.containerHeader(false));
         ColumnVector slice = values.subVector(1, 4);
         ColumnVector result = VariantUtils.getVariantTypeId(slice);
         ColumnVector expected = ColumnVector.fromUnsignedBytes(
             (byte) VariantLogicalType.ARRAY.getNativeId(),
             (byte) VariantLogicalType.FLOAT_VALUE.getNativeId(),
             (byte) VariantLogicalType.STRING.getNativeId())) {
      assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void getVariantTypeIdHandlesEmptyAndAllNullInput() {
    try (ColumnVector empty = ColumnVector.fromLists(BINARY_TYPE);
         ColumnVector emptyResult = VariantUtils.getVariantTypeId(empty);
         ColumnVector expectedEmpty = ColumnVector.fromUnsignedBytes();
         ColumnVector allNull = ColumnVector.fromLists(
             BINARY_TYPE, (List<Byte>) null, (List<Byte>) null);
         ColumnVector allNullResult = VariantUtils.getVariantTypeId(allNull);
         ColumnVector expectedAllNull = ColumnVector.fromBoxedUnsignedBytes(null, null)) {
      assertEquals(DType.UINT8, emptyResult.getType());
      assertColumnsAreEqual(expectedEmpty, emptyResult);
      assertColumnsAreEqual(expectedAllNull, allNullResult);
    }
  }

  @Test
  void getVariantTypeIdRejectsInvalidInput() {
    ListType listOfInt = new ListType(true, new BasicType(false, DType.INT32));
    try (ColumnVector notAList = ColumnVector.fromInts(1);
         ColumnVector wrongChildType = ColumnVector.fromLists(listOfInt, Arrays.asList(1, 2))) {
      assertThrows(CudfException.class, () -> VariantUtils.getVariantTypeId(notAList));
      assertThrows(CudfException.class, () -> VariantUtils.getVariantTypeId(wrongChildType));
    }
    assertThrows(NullPointerException.class, () -> VariantUtils.getVariantTypeId(null));
  }

  @Test
  void emptyInputUnsupportedDirectCastThrows() {
    try (ColumnVector empty = ColumnVector.fromLists(BINARY_TYPE)) {
      assertThrows(IllegalArgumentException.class,
          () -> VariantUtils.castVariantValue(empty, DType.UINT32));
    }
  }

  @Test
  void emptyInputProducesEmptyOutput() {
    try (ColumnVector variant = ColumnVector.fromStructs(VARIANT_TYPE);
         ColumnVector result = VariantUtils.extractVariantField(variant, "x", DType.INT32);
         ColumnVector expected = ColumnVector.fromBoxedInts()) {
      assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void emptyInputSupportsFloatOutput() {
    try (ColumnVector variant = ColumnVector.fromStructs(VARIANT_TYPE);
         ColumnVector result = VariantUtils.extractVariantField(variant, "x", DType.FLOAT32);
         ColumnVector expected = ColumnVector.fromBoxedFloats()) {
      assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void emptyInputSupportsBooleanOutput() {
    try (ColumnVector values = ColumnVector.fromLists(BINARY_TYPE);
         ColumnVector directResult = VariantUtils.castVariantValue(values, DType.BOOL8);
         ColumnVector variant = ColumnVector.fromStructs(VARIANT_TYPE);
         ColumnVector extractedResult = VariantUtils.extractVariantField(
             variant, "x", DType.BOOL8);
         ColumnVector expected = ColumnVector.fromBoxedBooleans()) {
      assertColumnsAreEqual(expected, directResult);
      assertColumnsAreEqual(expected, extractedResult);
    }
  }

  @Test
  void emptyPathThrows() {
    try (ColumnVector variant = makeXyzVariantColumn()) {
      assertThrows(CudfException.class, () -> VariantUtils.getVariantFieldValue(variant, ""));
      assertThrows(CudfException.class,
          () -> VariantUtils.extractVariantField(variant, "", DType.INT32));
    }
  }

  @Test
  void malformedPathThrows() {
    try (ColumnVector variant = makeXyzVariantColumn()) {
      assertThrows(CudfException.class,
          () -> VariantUtils.getVariantFieldValue(variant, "$.x["));
      assertThrows(CudfException.class,
          () -> VariantUtils.extractVariantField(variant, "$.x[", DType.INT32));
    }
  }

  @Test
  void nullPathThrows() {
    try (ColumnVector variant = makeXyzVariantColumn()) {
      assertThrows(NullPointerException.class,
          () -> VariantUtils.getVariantFieldValue(variant, null));
      assertThrows(NullPointerException.class,
          () -> VariantUtils.extractVariantField(variant, null, DType.INT32));
    }
  }

  @Test
  void nullVariantStructThrows() {
    assertThrows(NullPointerException.class,
        () -> VariantUtils.getVariantFieldValue(null, "x"));
    assertThrows(NullPointerException.class,
        () -> VariantUtils.extractVariantField(null, "x", DType.INT32));
  }

  @Test
  void unsupportedTargetTypeThrows() {
    try (ColumnVector variant = makeXyzVariantColumn();
         ColumnVector valueBytes = VariantUtils.getVariantFieldValue(variant, "x")) {
      assertThrows(IllegalArgumentException.class,
          () -> VariantUtils.castVariantValue(valueBytes, DType.UINT32));
      assertThrows(IllegalArgumentException.class,
          () -> VariantUtils.extractVariantField(variant, "x", DType.UINT32));
    }
  }

  @Test
  void nullArgumentsThrow() {
    try (ColumnVector values = ColumnVector.fromLists(BINARY_TYPE, VariantEncoder.int32(1));
         ColumnVector variant = makeXyzVariantColumn()) {
      assertThrows(NullPointerException.class, () -> VariantUtils.castVariantValue(null, null));
      assertThrows(NullPointerException.class,
          () -> VariantUtils.castVariantValue(null, DType.INT32));
      assertThrows(NullPointerException.class,
          () -> VariantUtils.castVariantValue(null, DType.FLOAT64));
      assertThrows(NullPointerException.class,
          () -> VariantUtils.castVariantValue(values, null));
      assertThrows(NullPointerException.class,
          () -> VariantUtils.extractVariantField(variant, "x", null));
    }
  }

  @Test
  void invalidInputShapesThrow() {
    try (ColumnVector nonVariant = ColumnVector.fromInts(1, 2, 3)) {
      assertThrows(CudfException.class,
          () -> VariantUtils.getVariantFieldValue(nonVariant, "x"));
      assertThrows(CudfException.class,
          () -> VariantUtils.castVariantValue(nonVariant, DType.INT32));
      assertThrows(CudfException.class,
          () -> VariantUtils.extractVariantField(nonVariant, "x", DType.INT32));
    }
  }

  @Test
  void truncatedFloatPayloadProducesNull() {
    try (ColumnVector values = ColumnVector.fromLists(
             BINARY_TYPE, bytes(VariantEncoder.simple(0x07), 0x00, 0x00));
         ColumnVector result = VariantUtils.castVariantValue(values, DType.FLOAT64);
         ColumnVector expected = ColumnVector.fromBoxedDoubles((Double) null)) {
      assertColumnsAreEqual(expected, result);
    }
  }

  @Test
  void parentStructNullIsPreserved() {
    VariantEncoder encoder = new VariantEncoder("x");
    try (ColumnVector variant = ColumnVector.fromStructs(
             VARIANT_TYPE,
             variant(encoder.metadata(), encoder.object(fields(
                 field("x", VariantEncoder.int32(7))))),
             null);
         ColumnVector result = VariantUtils.extractVariantField(variant, "x", DType.INT32);
         ColumnVector expected = ColumnVector.fromBoxedInts(7, null)) {
      assertColumnsAreEqual(expected, result);
    }
  }

  private static ColumnVector statuses(VariantOperationStatus... statuses) {
    byte[] ids = new byte[statuses.length];
    for (int i = 0; i < statuses.length; i++) {
      ids[i] = statusId(statuses[i]);
    }
    return ColumnVector.fromUnsignedBytes(ids);
  }

  /**
   * Check that the multi-path APIs agree with one single-path call per path. Both run the same
   * libcudf code, so this only verifies the binding: result count, ordering, value/status
   * pairing, and per-element target types. Pass null targetTypes to check the raw APIs.
   */
  private static void assertMultiMatchesSingle(
      ColumnView variant, String[] paths, DType[] targetTypes) {
    boolean typed = targetTypes != null;
    try (CloseableArray<ColumnVector> values = CloseableArray.wrap(typed
             ? VariantUtils.extractVariantFields(variant, paths, targetTypes)
             : VariantUtils.getVariantFieldValues(variant, paths));
         CloseableArray<VariantOperationResult> results = CloseableArray.wrap(typed
             ? VariantUtils.extractVariantFieldsWithStatus(variant, paths, targetTypes)
             : VariantUtils.getVariantFieldValuesWithStatus(variant, paths))) {
      assertEquals(paths.length, values.size());
      assertEquals(paths.length, results.size());
      for (int i = 0; i < paths.length; i++) {
        String name = "paths[" + i + "] = " + paths[i];
        try (ColumnVector expectedValue = typed
                 ? VariantUtils.extractVariantField(variant, paths[i], targetTypes[i])
                 : VariantUtils.getVariantFieldValue(variant, paths[i]);
             VariantOperationResult expectedResult = typed
                 ? VariantUtils.extractVariantFieldWithStatus(variant, paths[i], targetTypes[i])
                 : VariantUtils.getVariantFieldValueWithStatus(variant, paths[i])) {
          if (typed) {
            assertEquals(targetTypes[i], values.get(i).getType(), name);
            assertEquals(targetTypes[i], results.get(i).getValue().getType(), name);
          }
          assertColumnsAreEqual(expectedValue, values.get(i), name);
          assertColumnsAreEqual(expectedResult.getValue(), results.get(i).getValue(), name);
          assertColumnsAreEqual(expectedResult.getStatus(), results.get(i).getStatus(), name);
          assertNull(results.get(i).getStatus().getValid(), name);
          assertEquals(variant.getRowCount(), values.get(i).getRowCount(), name);
          assertEquals(variant.getRowCount(), results.get(i).getStatus().getRowCount(), name);
        }
      }
    }
  }

  @Test
  void multiFieldRawSharedPrefixesMatchExpected() {
    String[] paths = {
        "$.observation.value.temperature", "$.observation.value.humidity", "$.observation.time",
        "$.species.name", "$.missing"};
    DType[] types = {DType.INT8, DType.INT16, DType.STRING, DType.STRING, DType.INT32};
    try (ColumnVector variant = makeApacheObjectNestedVariantColumn();
         CloseableArray<ColumnVector> values =
             CloseableArray.wrap(VariantUtils.getVariantFieldValues(variant, paths));
         CloseableArray<VariantOperationResult> results =
             CloseableArray.wrap(VariantUtils.getVariantFieldValuesWithStatus(variant, paths));
         CloseableArray<ColumnVector> typed =
             CloseableArray.wrap(VariantUtils.extractVariantFields(variant, paths, types));
         CloseableArray<ColumnVector> expectedRaw = CloseableArray.wrap(new ColumnVector[] {
             ColumnVector.fromLists(BINARY_TYPE, VariantEncoder.int8(123)),
             ColumnVector.fromLists(BINARY_TYPE, VariantEncoder.int16(456)),
             ColumnVector.fromLists(BINARY_TYPE, VariantEncoder.string("12:34:56")),
             ColumnVector.fromLists(BINARY_TYPE, VariantEncoder.string("lava monster")),
             ColumnVector.fromLists(BINARY_TYPE, (List<Byte>) null)});
         CloseableArray<ColumnVector> expectedTyped = CloseableArray.wrap(new ColumnVector[] {
             ColumnVector.fromBoxedBytes((byte) 123),
             ColumnVector.fromBoxedShorts((short) 456),
             ColumnVector.fromStrings("12:34:56"),
             ColumnVector.fromStrings("lava monster"),
             ColumnVector.fromBoxedInts((Integer) null)});
         ColumnVector success = statuses(VariantOperationStatus.SUCCESS);
         ColumnVector missing = statuses(VariantOperationStatus.MISSING_PATH)) {
      assertEquals(paths.length, values.size());
      assertEquals(paths.length, results.size());
      for (int i = 0; i < paths.length; i++) {
        assertColumnsAreEqual(expectedRaw.get(i), values.get(i), paths[i]);
        assertColumnsAreEqual(expectedRaw.get(i), results.get(i).getValue(), paths[i]);
        assertStatusColumnsAreEqual(i < 4 ? success : missing, results.get(i).getStatus());
        assertColumnsAreEqual(expectedTyped.get(i), typed.get(i), paths[i]);
      }
      assertMultiMatchesSingle(variant, paths, null);
      assertMultiMatchesSingle(variant, paths, types);
    }
  }

  @Test
  void multiFieldStatusDistinguishesRowOutcomes() {
    VariantEncoder encoder = new VariantEncoder("x");
    VariantEncoder missingEncoder = new VariantEncoder("y");
    String[] paths = {"x", "$.x"};
    DType[] types = {DType.INT32, DType.INT32};
    try (ColumnVector variant = ColumnVector.fromStructs(
             VARIANT_TYPE,
             variant(encoder.metadata(), encoder.object(fields(
                 field("x", VariantEncoder.int32(7))))),
             variant(missingEncoder.metadata(), missingEncoder.object(fields(
                 field("y", VariantEncoder.int32(8))))),
             variant(encoder.metadata(), encoder.object(fields(
                 field("x", VariantEncoder.nullValue())))),
             variant(encoder.metadata(), encoder.object(fields(
                 field("x", VariantEncoder.int8(9))))),
             variant(bytes(0x02), encoder.object(fields(
                 field("x", VariantEncoder.int32(10))))),
             null);
         CloseableArray<VariantOperationResult> raw =
             CloseableArray.wrap(VariantUtils.getVariantFieldValuesWithStatus(variant, paths));
         CloseableArray<VariantOperationResult> fused = CloseableArray.wrap(
             VariantUtils.extractVariantFieldsWithStatus(variant, paths, types));
         ColumnVector expectedRaw = ColumnVector.fromLists(
             BINARY_TYPE,
             VariantEncoder.int32(7),
             null,
             VariantEncoder.nullValue(),
             VariantEncoder.int8(9),
             null,
             null);
         ColumnVector expectedRawStatus = statuses(
             VariantOperationStatus.SUCCESS,
             VariantOperationStatus.MISSING_PATH,
             VariantOperationStatus.VARIANT_NULL,
             VariantOperationStatus.SUCCESS,
             VariantOperationStatus.MALFORMED_VARIANT,
             VariantOperationStatus.ROW_NULL);
         ColumnVector expectedValues =
             ColumnVector.fromBoxedInts(7, null, null, null, null, null);
         ColumnVector expectedStatus = statuses(
             VariantOperationStatus.SUCCESS,
             VariantOperationStatus.MISSING_PATH,
             VariantOperationStatus.VARIANT_NULL,
             VariantOperationStatus.TYPE_MISMATCH,
             VariantOperationStatus.MALFORMED_VARIANT,
             VariantOperationStatus.ROW_NULL)) {
      for (int i = 0; i < paths.length; i++) {
        assertColumnsAreEqual(expectedRaw, raw.get(i).getValue(), paths[i]);
        assertStatusColumnsAreEqual(expectedRawStatus, raw.get(i).getStatus());
        assertColumnsAreEqual(expectedValues, fused.get(i).getValue(), paths[i]);
        assertStatusColumnsAreEqual(expectedStatus, fused.get(i).getStatus());
      }
      assertMultiMatchesSingle(variant, paths, null);
      assertMultiMatchesSingle(variant, paths, types);
    }
  }

  @Test
  void multiFieldPrefixAndExtensionTogether() {
    VariantEncoder encoder = new VariantEncoder("a", "b");
    List<Byte> array = VariantEncoder.array(VariantEncoder.int8(5), VariantEncoder.int8(6));
    List<Byte> objectWithArray = encoder.object(fields(field("b", array)));
    List<Byte> objectWithScalar = encoder.object(fields(field("b", VariantEncoder.int8(1))));
    String[] paths = {"$.a", "$.a.b", "$.a.b[0]"};
    try (ColumnVector variant = ColumnVector.fromStructs(
             VARIANT_TYPE,
             variant(encoder.metadata(), encoder.object(fields(field("a", objectWithArray)))),
             variant(encoder.metadata(), encoder.object(fields(
                 field("a", VariantEncoder.int32(3))))),
             variant(encoder.metadata(), encoder.object(fields(field("a", objectWithScalar)))));
         CloseableArray<VariantOperationResult> results =
             CloseableArray.wrap(VariantUtils.getVariantFieldValuesWithStatus(variant, paths));
         CloseableArray<ColumnVector> expectedValues = CloseableArray.wrap(new ColumnVector[] {
             ColumnVector.fromLists(BINARY_TYPE,
                 objectWithArray, VariantEncoder.int32(3), objectWithScalar),
             ColumnVector.fromLists(BINARY_TYPE, array, null, VariantEncoder.int8(1)),
             ColumnVector.fromLists(BINARY_TYPE, VariantEncoder.int8(5), null, null)});
         CloseableArray<ColumnVector> expectedStatuses = CloseableArray.wrap(new ColumnVector[] {
             statuses(VariantOperationStatus.SUCCESS, VariantOperationStatus.SUCCESS,
                 VariantOperationStatus.SUCCESS),
             statuses(VariantOperationStatus.SUCCESS, VariantOperationStatus.MISSING_PATH,
                 VariantOperationStatus.SUCCESS),
             statuses(VariantOperationStatus.SUCCESS, VariantOperationStatus.MISSING_PATH,
                 VariantOperationStatus.MISSING_PATH)})) {
      for (int i = 0; i < paths.length; i++) {
        assertColumnsAreEqual(expectedValues.get(i), results.get(i).getValue(), paths[i]);
        assertStatusColumnsAreEqual(expectedStatuses.get(i), results.get(i).getStatus());
      }
      assertMultiMatchesSingle(variant, paths, null);
    }
  }

  @Test
  void multiFieldArrayIndexesAndDigitNames() {
    String[] arrayPaths = {"$[0]", "$[1]", "$[99]", "$[2]"};
    VariantEncoder encoder = new VariantEncoder("a", "0");
    String[] digitPaths = {"$.a[0]", "$.a.0"};
    try (ColumnVector arrays = makeArrayVariantColumn();
         CloseableArray<VariantOperationResult> arrayResults = CloseableArray.wrap(
             VariantUtils.getVariantFieldValuesWithStatus(arrays, arrayPaths));
         CloseableArray<ColumnVector> expectedArrayValues = CloseableArray.wrap(
             new ColumnVector[] {
                 ColumnVector.fromLists(BINARY_TYPE,
                     VariantEncoder.int8(2), VariantEncoder.int8(9)),
                 ColumnVector.fromLists(BINARY_TYPE,
                     VariantEncoder.int8(1), VariantEncoder.int8(8)),
                 ColumnVector.fromLists(BINARY_TYPE, null, null),
                 ColumnVector.fromLists(BINARY_TYPE, VariantEncoder.int8(5), null)});
         CloseableArray<ColumnVector> expectedArrayStatuses = CloseableArray.wrap(
             new ColumnVector[] {
                 statuses(VariantOperationStatus.SUCCESS, VariantOperationStatus.SUCCESS),
                 statuses(VariantOperationStatus.SUCCESS, VariantOperationStatus.SUCCESS),
                 statuses(VariantOperationStatus.MISSING_PATH,
                     VariantOperationStatus.MISSING_PATH),
                 statuses(VariantOperationStatus.SUCCESS, VariantOperationStatus.MISSING_PATH)});
         ColumnVector objects = ColumnVector.fromStructs(
             VARIANT_TYPE,
             variant(encoder.metadata(), encoder.object(fields(
                 field("a", VariantEncoder.array(VariantEncoder.int8(10)))))),
             variant(encoder.metadata(), encoder.object(fields(
                 field("a", encoder.object(fields(field("0", VariantEncoder.int8(20)))))))));
         CloseableArray<VariantOperationResult> digitResults = CloseableArray.wrap(
             VariantUtils.getVariantFieldValuesWithStatus(objects, digitPaths));
         ColumnVector expectedIndexValue =
             ColumnVector.fromLists(BINARY_TYPE, VariantEncoder.int8(10), null);
         ColumnVector expectedIndexStatus =
             statuses(VariantOperationStatus.SUCCESS, VariantOperationStatus.MISSING_PATH);
         ColumnVector expectedNameValue =
             ColumnVector.fromLists(BINARY_TYPE, null, VariantEncoder.int8(20));
         ColumnVector expectedNameStatus =
             statuses(VariantOperationStatus.MISSING_PATH, VariantOperationStatus.SUCCESS)) {
      for (int i = 0; i < arrayPaths.length; i++) {
        assertColumnsAreEqual(expectedArrayValues.get(i), arrayResults.get(i).getValue(),
            arrayPaths[i]);
        assertStatusColumnsAreEqual(expectedArrayStatuses.get(i),
            arrayResults.get(i).getStatus());
      }
      assertColumnsAreEqual(expectedIndexValue, digitResults.get(0).getValue());
      assertStatusColumnsAreEqual(expectedIndexStatus, digitResults.get(0).getStatus());
      assertColumnsAreEqual(expectedNameValue, digitResults.get(1).getValue());
      assertStatusColumnsAreEqual(expectedNameStatus, digitResults.get(1).getStatus());
      assertMultiMatchesSingle(arrays, arrayPaths, null);
      assertMultiMatchesSingle(objects, digitPaths, null);
    }
  }

  private static void assertDistinctListBuffers(ColumnView first, ColumnView second) {
    assertNotEquals(first.getOffsets().getAddress(), second.getOffsets().getAddress());
    try (ColumnView firstChild = first.getChildColumnView(0);
         ColumnView secondChild = second.getChildColumnView(0)) {
      assertNotEquals(firstChild.getData().getAddress(), secondChild.getData().getAddress());
    }
  }

  @Test
  void multiFieldDuplicatePathsAreDistinctColumns() {
    String[] paths = {"$.x", "$.x", "x"};
    try (ColumnVector variant = makeXyzVariantColumn();
         ColumnVector expectedValues = ColumnVector.fromLists(
             BINARY_TYPE, VariantEncoder.int32(7), VariantEncoder.int32(42), null);
         ColumnVector expectedStatus = statuses(VariantOperationStatus.SUCCESS,
             VariantOperationStatus.SUCCESS, VariantOperationStatus.MISSING_PATH);
         CloseableArray<ColumnVector> values =
             CloseableArray.wrap(VariantUtils.getVariantFieldValues(variant, paths));
         CloseableArray<VariantOperationResult> results =
             CloseableArray.wrap(VariantUtils.getVariantFieldValuesWithStatus(variant, paths))) {
      for (int i = 0; i < paths.length; i++) {
        assertColumnsAreEqual(expectedValues, values.get(i));
        assertColumnsAreEqual(expectedValues, results.get(i).getValue());
        assertStatusColumnsAreEqual(expectedStatus, results.get(i).getStatus());
        for (int j = 0; j < i; j++) {
          assertNotSame(values.get(j), values.get(i));
          assertNotSame(results.get(j).getValue(), results.get(i).getValue());
          assertNotSame(results.get(j).getStatus(), results.get(i).getStatus());
          assertDistinctListBuffers(values.get(j), values.get(i));
          assertDistinctListBuffers(results.get(j).getValue(), results.get(i).getValue());
          assertNotEquals(results.get(j).getStatus().getData().getAddress(),
              results.get(i).getStatus().getData().getAddress());
        }
      }
      values.closeAt(0);
      results.closeAt(0);
      for (int i = 1; i < paths.length; i++) {
        assertColumnsAreEqual(expectedValues, values.get(i));
        assertColumnsAreEqual(expectedValues, results.get(i).getValue());
        assertStatusColumnsAreEqual(expectedStatus, results.get(i).getStatus());
      }
    }
  }

  @Test
  void multiFieldPreservesInputOrderAcrossManyPaths() {
    // The test encoder uses one-byte offsets, so each row holds 50 of the 300 top-level keys
    // plus a nested object "p" with 4 of that row's keys.
    final int rows = 6;
    final int keysPerRow = 50;
    final int nestedPerRow = 4;
    List<StructData> data = new ArrayList<>();
    for (int row = 0; row < rows; row++) {
      String[] keys = new String[keysPerRow + 1];
      keys[0] = "p";
      Field[] topLevel = new Field[keysPerRow + 1];
      Field[] nested = new Field[nestedPerRow];
      for (int j = 0; j < keysPerRow; j++) {
        int key = row * keysPerRow + j;
        keys[j + 1] = String.format("f%03d", key);
        topLevel[j + 1] = field(keys[j + 1], VariantEncoder.int16(key));
        if (j < nestedPerRow) {
          nested[j] = field(keys[j + 1], VariantEncoder.int16(1000 + key));
        }
      }
      VariantEncoder encoder = new VariantEncoder(keys);
      topLevel[0] = field("p", encoder.object(fields(nested)));
      data.add(variant(encoder.metadata(), encoder.object(fields(topLevel))));
    }

    List<String> pathList = new ArrayList<>();
    for (int key = 0; key < rows * keysPerRow; key++) {
      pathList.add(String.format("$.f%03d", key));
    }
    for (int row = 0; row < 5; row++) {
      for (int j = 0; j < nestedPerRow; j++) {
        pathList.add(String.format("$.p.f%03d", row * keysPerRow + j));
      }
    }
    for (int i = 0; i < 5; i++) {
      // Absent from every row.
      pathList.add(String.format("$.f%03d", 300 + i));
      // Present at top level, but never inside "p".
      pathList.add(String.format("$.p.f%03d", 10 + i));
    }
    assertEquals(330, pathList.size());
    Collections.shuffle(pathList, new Random(42));
    String[] paths = pathList.toArray(new String[0]);
    DType[] types = new DType[paths.length];
    Arrays.fill(types, DType.INT16);

    try (ColumnVector variant = ColumnVector.fromStructs(
             VARIANT_TYPE, data.toArray(new StructData[0]));
         CloseableArray<VariantOperationResult> raw =
             CloseableArray.wrap(VariantUtils.getVariantFieldValuesWithStatus(variant, paths));
         CloseableArray<ColumnVector> typed =
             CloseableArray.wrap(VariantUtils.extractVariantFields(variant, paths, types))) {
      assertEquals(paths.length, raw.size());
      assertEquals(paths.length, typed.size());
      for (int i = 0; i < paths.length; i++) {
        boolean nested = paths[i].startsWith("$.p.");
        int key = Integer.parseInt(paths[i].substring(nested ? 5 : 3));
        int row = key / keysPerRow;
        boolean present = key < rows * keysPerRow && (!nested || key % keysPerRow < nestedPerRow);
        int expected = nested ? 1000 + key : key;
        @SuppressWarnings("unchecked")
        List<Byte>[] expectedRaw = new List[rows];
        Short[] expectedTyped = new Short[rows];
        VariantOperationStatus[] expectedStatus = new VariantOperationStatus[rows];
        Arrays.fill(expectedStatus, VariantOperationStatus.MISSING_PATH);
        if (present) {
          expectedRaw[row] = VariantEncoder.int16(expected);
          expectedTyped[row] = (short) expected;
          expectedStatus[row] = VariantOperationStatus.SUCCESS;
        }
        try (ColumnVector expectedValues = ColumnVector.fromLists(BINARY_TYPE, expectedRaw);
             ColumnVector expectedValuesTyped = ColumnVector.fromBoxedShorts(expectedTyped);
             ColumnVector expectedStatuses = statuses(expectedStatus)) {
          assertColumnsAreEqual(expectedValues, raw.get(i).getValue(), paths[i]);
          assertStatusColumnsAreEqual(expectedStatuses, raw.get(i).getStatus());
          assertColumnsAreEqual(expectedValuesTyped, typed.get(i), paths[i]);
        }
      }
      assertMultiMatchesSingle(variant, paths, null);
    }
  }

  @Test
  void multiFieldPathsPreserveEmbeddedNulAndNonAscii() {
    String nul = "a\0b";
    String accent = "é";
    String emoji = "😀";
    VariantEncoder encoder = new VariantEncoder("a", nul, accent, emoji);
    String[] paths = {nul, "$." + accent, emoji, "$.a", "$." + nul, accent, "$." + emoji};
    int[] expected = {42, 43, 44, 7, 42, 43, 44};
    DType[] types = new DType[paths.length];
    Arrays.fill(types, DType.INT32);
    try (ColumnVector variant = ColumnVector.fromStructs(
             VARIANT_TYPE, variant(encoder.metadata(), encoder.object(fields(
                 field("a", VariantEncoder.int32(7)),
                 field(nul, VariantEncoder.int32(42)),
                 field(accent, VariantEncoder.int32(43)),
                 field(emoji, VariantEncoder.int32(44))))));
         CloseableArray<ColumnVector> raw =
             CloseableArray.wrap(VariantUtils.getVariantFieldValues(variant, paths));
         CloseableArray<VariantOperationResult> rawStatus =
             CloseableArray.wrap(VariantUtils.getVariantFieldValuesWithStatus(variant, paths));
         CloseableArray<ColumnVector> fused =
             CloseableArray.wrap(VariantUtils.extractVariantFields(variant, paths, types));
         CloseableArray<VariantOperationResult> fusedStatus = CloseableArray.wrap(
             VariantUtils.extractVariantFieldsWithStatus(variant, paths, types));
         ColumnVector success = statuses(VariantOperationStatus.SUCCESS)) {
      for (int i = 0; i < paths.length; i++) {
        try (ColumnVector expectedRaw =
                 ColumnVector.fromLists(BINARY_TYPE, VariantEncoder.int32(expected[i]));
             ColumnVector expectedValue = ColumnVector.fromInts(expected[i])) {
          assertColumnsAreEqual(expectedRaw, raw.get(i), paths[i]);
          assertColumnsAreEqual(expectedRaw, rawStatus.get(i).getValue(), paths[i]);
          assertStatusColumnsAreEqual(success, rawStatus.get(i).getStatus());
          assertColumnsAreEqual(expectedValue, fused.get(i), paths[i]);
          assertColumnsAreEqual(expectedValue, fusedStatus.get(i).getValue(), paths[i]);
          assertStatusColumnsAreEqual(success, fusedStatus.get(i).getStatus());
        }
      }
      assertMultiMatchesSingle(variant, paths, null);
      assertMultiMatchesSingle(variant, paths, types);
    }
  }

  @Test
  void multiFieldSupportsNonzeroOffsets() {
    VariantEncoder encoder = new VariantEncoder("x", "y");
    String[] paths = {"x", "y"};
    DType[] types = {DType.INT32, DType.STRING};
    try (ColumnVector variant = ColumnVector.fromStructs(
             VARIANT_TYPE,
             variant(encoder.metadata(), encoder.object(fields())),
             variant(encoder.metadata(), encoder.object(fields(
                 field("x", VariantEncoder.int32(7)),
                 field("y", VariantEncoder.string("a"))))),
             variant(encoder.metadata(), encoder.object(fields(
                 field("x", VariantEncoder.int8(8))))),
             variant(encoder.metadata(), encoder.object(fields(
                 field("x", VariantEncoder.nullValue()),
                 field("y", VariantEncoder.int32(5))))),
             null,
             variant(encoder.metadata(), encoder.object(fields())));
         CloseableArray<ColumnView> views = CloseableArray.wrap(variant.splitAsViews(1));
         ColumnVector copied = variant.subVector(1, 6);
         CloseableArray<VariantOperationResult> raw = CloseableArray.wrap(
             VariantUtils.getVariantFieldValuesWithStatus(views.get(1), paths));
         CloseableArray<VariantOperationResult> fused = CloseableArray.wrap(
             VariantUtils.extractVariantFieldsWithStatus(views.get(1), paths, types));
         CloseableArray<VariantOperationResult> copiedRaw = CloseableArray.wrap(
             VariantUtils.getVariantFieldValuesWithStatus(copied, paths));
         CloseableArray<VariantOperationResult> copiedFused = CloseableArray.wrap(
             VariantUtils.extractVariantFieldsWithStatus(copied, paths, types));
         CloseableArray<ColumnVector> expectedRaw = CloseableArray.wrap(new ColumnVector[] {
             ColumnVector.fromLists(BINARY_TYPE, VariantEncoder.int32(7), VariantEncoder.int8(8),
                 VariantEncoder.nullValue(), null, null),
             ColumnVector.fromLists(BINARY_TYPE, VariantEncoder.string("a"), null,
                 VariantEncoder.int32(5), null, null)});
         CloseableArray<ColumnVector> expectedRawStatus = CloseableArray.wrap(new ColumnVector[] {
             statuses(VariantOperationStatus.SUCCESS, VariantOperationStatus.SUCCESS,
                 VariantOperationStatus.VARIANT_NULL, VariantOperationStatus.ROW_NULL,
                 VariantOperationStatus.MISSING_PATH),
             statuses(VariantOperationStatus.SUCCESS, VariantOperationStatus.MISSING_PATH,
                 VariantOperationStatus.SUCCESS, VariantOperationStatus.ROW_NULL,
                 VariantOperationStatus.MISSING_PATH)});
         CloseableArray<ColumnVector> expectedFused = CloseableArray.wrap(new ColumnVector[] {
             ColumnVector.fromBoxedInts(7, null, null, null, null),
             ColumnVector.fromStrings("a", null, null, null, null)});
         CloseableArray<ColumnVector> expectedFusedStatus = CloseableArray.wrap(
             new ColumnVector[] {
                 statuses(VariantOperationStatus.SUCCESS, VariantOperationStatus.TYPE_MISMATCH,
                     VariantOperationStatus.VARIANT_NULL, VariantOperationStatus.ROW_NULL,
                     VariantOperationStatus.MISSING_PATH),
                 statuses(VariantOperationStatus.SUCCESS, VariantOperationStatus.MISSING_PATH,
                     VariantOperationStatus.TYPE_MISMATCH, VariantOperationStatus.ROW_NULL,
                     VariantOperationStatus.MISSING_PATH)})) {
      for (int i = 0; i < paths.length; i++) {
        assertColumnsAreEqual(expectedRaw.get(i), raw.get(i).getValue(), paths[i]);
        assertStatusColumnsAreEqual(expectedRawStatus.get(i), raw.get(i).getStatus());
        assertColumnsAreEqual(expectedFused.get(i), fused.get(i).getValue(), paths[i]);
        assertStatusColumnsAreEqual(expectedFusedStatus.get(i), fused.get(i).getStatus());
        assertColumnsAreEqual(expectedRaw.get(i), copiedRaw.get(i).getValue(), paths[i]);
        assertStatusColumnsAreEqual(expectedRawStatus.get(i), copiedRaw.get(i).getStatus());
        assertColumnsAreEqual(expectedFused.get(i), copiedFused.get(i).getValue(), paths[i]);
        assertStatusColumnsAreEqual(expectedFusedStatus.get(i), copiedFused.get(i).getStatus());
      }
      assertMultiMatchesSingle(views.get(1), paths, null);
      assertMultiMatchesSingle(views.get(1), paths, types);
    }
  }

  @Test
  void multiFieldEmptyAndAllNullInputs() {
    String[] paths = {"x", "$.y", "$.a[0]"};
    DType[] types = {
        DType.INT32, DType.create(DType.DTypeEnum.DECIMAL64, -2), DType.STRING};
    try (ColumnVector empty = ColumnVector.fromStructs(VARIANT_TYPE);
         CloseableArray<ColumnVector> raw =
             CloseableArray.wrap(VariantUtils.getVariantFieldValues(empty, paths));
         CloseableArray<VariantOperationResult> rawStatus =
             CloseableArray.wrap(VariantUtils.getVariantFieldValuesWithStatus(empty, paths));
         CloseableArray<ColumnVector> typed =
             CloseableArray.wrap(VariantUtils.extractVariantFields(empty, paths, types));
         CloseableArray<VariantOperationResult> typedStatus = CloseableArray.wrap(
             VariantUtils.extractVariantFieldsWithStatus(empty, paths, types))) {
      assertEquals(paths.length, raw.size());
      assertEquals(paths.length, rawStatus.size());
      assertEquals(paths.length, typed.size());
      assertEquals(paths.length, typedStatus.size());
      for (int i = 0; i < paths.length; i++) {
        assertEquals(DType.LIST, raw.get(i).getType());
        assertEquals(DType.UINT8, raw.get(i).getChildColumnView(0).getType());
        assertEquals(0, raw.get(i).getRowCount());
        assertEquals(DType.LIST, rawStatus.get(i).getValue().getType());
        assertEquals(0, rawStatus.get(i).getValue().getRowCount());
        assertEquals(types[i], typed.get(i).getType());
        assertEquals(0, typed.get(i).getRowCount());
        assertEquals(types[i], typedStatus.get(i).getValue().getType());
        assertEquals(0, typedStatus.get(i).getValue().getRowCount());
        for (VariantOperationResult result :
            new VariantOperationResult[] {rawStatus.get(i), typedStatus.get(i)}) {
          assertEquals(DType.UINT8, result.getStatus().getType());
          assertEquals(0, result.getStatus().getRowCount());
          assertNull(result.getStatus().getValid());
        }
      }
    }

    DType[] allNullTypes = {DType.INT32, DType.STRING, DType.INT64};
    try (ColumnVector allNull = ColumnVector.fromStructs(
             VARIANT_TYPE, (StructData) null, null, null, null);
         CloseableArray<VariantOperationResult> raw =
             CloseableArray.wrap(VariantUtils.getVariantFieldValuesWithStatus(allNull, paths));
         CloseableArray<VariantOperationResult> typed = CloseableArray.wrap(
             VariantUtils.extractVariantFieldsWithStatus(allNull, paths, allNullTypes));
         ColumnVector expectedRaw = ColumnVector.fromLists(BINARY_TYPE, null, null, null, null);
         CloseableArray<ColumnVector> expectedTyped = CloseableArray.wrap(new ColumnVector[] {
             ColumnVector.fromBoxedInts(null, null, null, null),
             ColumnVector.fromStrings(null, null, null, null),
             ColumnVector.fromBoxedLongs(null, null, null, null)});
         ColumnVector expectedStatus = statuses(VariantOperationStatus.ROW_NULL,
             VariantOperationStatus.ROW_NULL, VariantOperationStatus.ROW_NULL,
             VariantOperationStatus.ROW_NULL)) {
      for (int i = 0; i < paths.length; i++) {
        assertColumnsAreEqual(expectedRaw, raw.get(i).getValue(), paths[i]);
        assertStatusColumnsAreEqual(expectedStatus, raw.get(i).getStatus());
        assertColumnsAreEqual(expectedTyped.get(i), typed.get(i).getValue(), paths[i]);
        assertStatusColumnsAreEqual(expectedStatus, typed.get(i).getStatus());
      }
    }
  }

  @Test
  void multiFieldEmptyPathArray() {
    String[] noPaths = new String[0];
    DType[] noTypes = new DType[0];
    try (ColumnVector variant = makeXyzVariantColumn();
         ColumnVector nonVariant = ColumnVector.fromInts(1, 2, 3)) {
      assertEquals(0, VariantUtils.getVariantFieldValues(variant, noPaths).length);
      assertEquals(0, VariantUtils.getVariantFieldValuesWithStatus(variant, noPaths).length);
      assertEquals(0, VariantUtils.extractVariantFields(variant, noPaths, noTypes).length);
      assertEquals(0,
          VariantUtils.extractVariantFieldsWithStatus(variant, noPaths, noTypes).length);

      assertThrows(CudfException.class,
          () -> VariantUtils.getVariantFieldValues(nonVariant, noPaths));
      assertThrows(CudfException.class,
          () -> VariantUtils.getVariantFieldValuesWithStatus(nonVariant, noPaths));
      assertThrows(CudfException.class,
          () -> VariantUtils.extractVariantFields(nonVariant, noPaths, noTypes));
      assertThrows(CudfException.class,
          () -> VariantUtils.extractVariantFieldsWithStatus(nonVariant, noPaths, noTypes));
    }
  }

  @Test
  void multiFieldTypedPerElementTypesAndScales() {
    VariantEncoder encoder = new VariantEncoder("x", "y", "d", "t");
    String[] paths = {"$.x", "$.x", "$.y", "$.d", "$.d", "$.t"};
    DType[] types = {
        DType.INT32,
        DType.INT64,
        DType.STRING,
        DType.create(DType.DTypeEnum.DECIMAL32, -2),
        DType.create(DType.DTypeEnum.DECIMAL64, 2),
        DType.TIMESTAMP_MICROSECONDS};
    try (ColumnVector variant = ColumnVector.fromStructs(
             VARIANT_TYPE,
             // d = 1234.567
             variant(encoder.metadata(), encoder.object(fields(
                 field("x", VariantEncoder.int32(7)),
                 field("y", VariantEncoder.string("hi")),
                 field("d", VariantEncoder.decimal4(1234567, 3)),
                 field("t", VariantEncoder.timestamp(1700000000000123L, false, false))))),
             // d = -987.65
             variant(encoder.metadata(), encoder.object(fields(
                 field("x", VariantEncoder.int32(-3)),
                 field("y", VariantEncoder.string("yo")),
                 field("d", VariantEncoder.decimal8(-98765, 2)),
                 field("t", VariantEncoder.timestamp(-1, false, true))))),
             variant(encoder.metadata(), encoder.object(fields())),
             null);
         CloseableArray<ColumnVector> values =
             CloseableArray.wrap(VariantUtils.extractVariantFields(variant, paths, types));
         CloseableArray<VariantOperationResult> results = CloseableArray.wrap(
             VariantUtils.extractVariantFieldsWithStatus(variant, paths, types));
         CloseableArray<ColumnVector> expectedValues = CloseableArray.wrap(new ColumnVector[] {
             ColumnVector.fromBoxedInts(7, -3, null, null),
             ColumnVector.fromBoxedLongs(null, null, null, null),
             ColumnVector.fromStrings("hi", "yo", null, null),
             // Hundredths: 1234.567 -> 1234.56 and -987.65 -> -987.65.
             ColumnVector.decimalFromBoxedInts(-2, 123456, -98765, null, null),
             // Hundreds, truncated toward zero: 1234.567 -> 12 and -987.65 -> -9.
             ColumnVector.decimalFromBoxedLongs(2, 12L, -9L, null, null),
             ColumnVector.timestampMicroSecondsFromBoxedLongs(1700000000000123L, -1L, null, null)});
         ColumnVector expectedStatus = statuses(VariantOperationStatus.SUCCESS,
             VariantOperationStatus.SUCCESS, VariantOperationStatus.MISSING_PATH,
             VariantOperationStatus.ROW_NULL);
         ColumnVector expectedMismatchStatus = statuses(VariantOperationStatus.TYPE_MISMATCH,
             VariantOperationStatus.TYPE_MISMATCH, VariantOperationStatus.MISSING_PATH,
             VariantOperationStatus.ROW_NULL)) {
      for (int i = 0; i < paths.length; i++) {
        String name = "paths[" + i + "] as " + types[i];
        assertEquals(types[i], values.get(i).getType(), name);
        assertEquals(types[i], results.get(i).getValue().getType(), name);
        assertColumnsAreEqual(expectedValues.get(i), values.get(i), name);
        assertColumnsAreEqual(expectedValues.get(i), results.get(i).getValue(), name);
        assertStatusColumnsAreEqual(i == 1 ? expectedMismatchStatus : expectedStatus,
            results.get(i).getStatus());
      }
      assertMultiMatchesSingle(variant, paths, types);
    }
  }

  @Test
  void multiFieldStatusFeedsCastWithPriorStatus() {
    String[] paths = {"x", "y", "z", "$.x"};
    DType[] types = {DType.INT32, DType.STRING, DType.INT32, DType.INT64};
    try (ColumnVector variant = makeXyzVariantColumn();
         CloseableArray<VariantOperationResult> raw =
             CloseableArray.wrap(VariantUtils.getVariantFieldValuesWithStatus(variant, paths));
         CloseableArray<VariantOperationResult> fused = CloseableArray.wrap(
             VariantUtils.extractVariantFieldsWithStatus(variant, paths, types))) {
      for (int i = 0; i < paths.length; i++) {
        try (VariantOperationResult staged = VariantUtils.castVariantValueWithStatus(
                 raw.get(i).getValue(), types[i], raw.get(i).getStatus())) {
          assertColumnsAreEqual(fused.get(i).getValue(), staged.getValue(), paths[i]);
          assertStatusColumnsAreEqual(fused.get(i).getStatus(), staged.getStatus());
        }
      }
    }
  }

  @Test
  void multiFieldSingleElementMatchesSinglePathApis() {
    String[] yPath = {"y"};
    String[] xPath = {"$.x"};
    DType[] yType = {DType.STRING};
    DType[] xType = {DType.INT32};
    try (ColumnVector variant = makeXyzVariantColumn();
         CloseableArray<ColumnVector> yRaw =
             CloseableArray.wrap(VariantUtils.getVariantFieldValues(variant, yPath));
         CloseableArray<VariantOperationResult> yRawStatus =
             CloseableArray.wrap(VariantUtils.getVariantFieldValuesWithStatus(variant, yPath));
         CloseableArray<ColumnVector> yTyped =
             CloseableArray.wrap(VariantUtils.extractVariantFields(variant, yPath, yType));
         CloseableArray<VariantOperationResult> yTypedStatus = CloseableArray.wrap(
             VariantUtils.extractVariantFieldsWithStatus(variant, yPath, yType));
         CloseableArray<ColumnVector> xRaw =
             CloseableArray.wrap(VariantUtils.getVariantFieldValues(variant, xPath));
         CloseableArray<VariantOperationResult> xRawStatus =
             CloseableArray.wrap(VariantUtils.getVariantFieldValuesWithStatus(variant, xPath));
         CloseableArray<ColumnVector> xTyped =
             CloseableArray.wrap(VariantUtils.extractVariantFields(variant, xPath, xType));
         CloseableArray<VariantOperationResult> xTypedStatus = CloseableArray.wrap(
             VariantUtils.extractVariantFieldsWithStatus(variant, xPath, xType));
         ColumnVector expectedYRaw = ColumnVector.fromLists(BINARY_TYPE,
             VariantEncoder.string("hi"), null, VariantEncoder.string("zzz"));
         ColumnVector expectedYTyped = ColumnVector.fromStrings("hi", null, "zzz");
         ColumnVector expectedYStatus = statuses(VariantOperationStatus.SUCCESS,
             VariantOperationStatus.MISSING_PATH, VariantOperationStatus.SUCCESS);
         ColumnVector expectedXRaw = ColumnVector.fromLists(BINARY_TYPE,
             VariantEncoder.int32(7), VariantEncoder.int32(42), null);
         ColumnVector expectedXTyped = ColumnVector.fromBoxedInts(7, 42, null);
         ColumnVector expectedXStatus = statuses(VariantOperationStatus.SUCCESS,
             VariantOperationStatus.SUCCESS, VariantOperationStatus.MISSING_PATH)) {
      for (CloseableArray<?> result : new CloseableArray<?>[] {
          yRaw, yRawStatus, yTyped, yTypedStatus, xRaw, xRawStatus, xTyped, xTypedStatus}) {
        assertEquals(1, result.size());
      }
      assertColumnsAreEqual(expectedYRaw, yRaw.get(0));
      assertColumnsAreEqual(expectedYRaw, yRawStatus.get(0).getValue());
      assertStatusColumnsAreEqual(expectedYStatus, yRawStatus.get(0).getStatus());
      assertColumnsAreEqual(expectedYTyped, yTyped.get(0));
      assertColumnsAreEqual(expectedYTyped, yTypedStatus.get(0).getValue());
      assertStatusColumnsAreEqual(expectedYStatus, yTypedStatus.get(0).getStatus());

      assertColumnsAreEqual(expectedXRaw, xRaw.get(0));
      assertColumnsAreEqual(expectedXRaw, xRawStatus.get(0).getValue());
      assertStatusColumnsAreEqual(expectedXStatus, xRawStatus.get(0).getStatus());
      assertColumnsAreEqual(expectedXTyped, xTyped.get(0));
      assertColumnsAreEqual(expectedXTyped, xTypedStatus.get(0).getValue());
      assertStatusColumnsAreEqual(expectedXStatus, xTypedStatus.get(0).getStatus());

      // The single-path APIs run the same libcudf code; this only checks the binding.
      assertMultiMatchesSingle(variant, yPath, null);
      assertMultiMatchesSingle(variant, yPath, yType);
      assertMultiMatchesSingle(variant, xPath, null);
      assertMultiMatchesSingle(variant, xPath, xType);
    }
  }

  @Test
  void multiFieldValidatesArguments() {
    String[] paths = {"x", "y"};
    DType[] types = {DType.INT32, DType.STRING};
    String[] nullPath = {"x", null};
    DType[] nullType = {DType.INT32, null};
    DType[] shortTypes = {DType.INT32};
    DType[] unsupportedLast = {DType.INT32, DType.UINT32};
    try (ColumnVector variant = makeXyzVariantColumn()) {
      assertThrows(NullPointerException.class,
          () -> VariantUtils.getVariantFieldValues(null, paths));
      assertThrows(NullPointerException.class,
          () -> VariantUtils.getVariantFieldValuesWithStatus(null, paths));
      assertThrows(NullPointerException.class,
          () -> VariantUtils.extractVariantFields(null, paths, types));
      assertThrows(NullPointerException.class,
          () -> VariantUtils.extractVariantFieldsWithStatus(null, paths, types));

      assertThrows(NullPointerException.class,
          () -> VariantUtils.getVariantFieldValues(variant, null));
      assertThrows(NullPointerException.class,
          () -> VariantUtils.getVariantFieldValuesWithStatus(variant, null));
      assertThrows(NullPointerException.class,
          () -> VariantUtils.extractVariantFields(variant, null, types));
      assertThrows(NullPointerException.class,
          () -> VariantUtils.extractVariantFieldsWithStatus(variant, null, types));

      assertEquals("paths[1]", assertThrows(NullPointerException.class,
          () -> VariantUtils.getVariantFieldValues(variant, nullPath)).getMessage());
      assertEquals("paths[1]", assertThrows(NullPointerException.class,
          () -> VariantUtils.getVariantFieldValuesWithStatus(variant, nullPath)).getMessage());
      assertEquals("paths[1]", assertThrows(NullPointerException.class,
          () -> VariantUtils.extractVariantFields(variant, nullPath, types)).getMessage());
      assertEquals("paths[1]", assertThrows(NullPointerException.class,
          () -> VariantUtils.extractVariantFieldsWithStatus(variant, nullPath, types))
          .getMessage());

      assertThrows(NullPointerException.class,
          () -> VariantUtils.extractVariantFields(variant, paths, null));
      assertThrows(NullPointerException.class,
          () -> VariantUtils.extractVariantFieldsWithStatus(variant, paths, null));
      assertEquals("targetTypes[1]", assertThrows(NullPointerException.class,
          () -> VariantUtils.extractVariantFields(variant, paths, nullType)).getMessage());
      assertEquals("targetTypes[1]", assertThrows(NullPointerException.class,
          () -> VariantUtils.extractVariantFieldsWithStatus(variant, paths, nullType))
          .getMessage());

      assertThrows(IllegalArgumentException.class,
          () -> VariantUtils.extractVariantFields(variant, paths, shortTypes));
      assertThrows(IllegalArgumentException.class,
          () -> VariantUtils.extractVariantFieldsWithStatus(variant, paths, shortTypes));
      assertThrows(IllegalArgumentException.class,
          () -> VariantUtils.extractVariantFields(variant, paths, unsupportedLast));
      assertThrows(IllegalArgumentException.class,
          () -> VariantUtils.extractVariantFieldsWithStatus(variant, paths, unsupportedLast));
    }
  }

  @Test
  void multiFieldInvalidPathThrowsAtAnyPosition() {
    DType[] types = {DType.INT32, DType.INT32, DType.INT32};
    try (ColumnVector variant = makeXyzVariantColumn();
         ColumnVector nonVariant = ColumnVector.fromInts(1, 2, 3)) {
      for (String invalid : new String[] {"", "$", "$.x["}) {
        for (int position = 0; position < 3; position++) {
          String[] paths = {"x", "$.y", "z"};
          paths[position] = invalid;
          assertThrows(CudfException.class,
              () -> VariantUtils.getVariantFieldValues(variant, paths));
          assertThrows(CudfException.class,
              () -> VariantUtils.getVariantFieldValuesWithStatus(variant, paths));
          assertThrows(CudfException.class,
              () -> VariantUtils.extractVariantFields(variant, paths, types));
          assertThrows(CudfException.class,
              () -> VariantUtils.extractVariantFieldsWithStatus(variant, paths, types));
        }
      }
      String[] paths = {"x", "y"};
      DType[] validTypes = {DType.INT32, DType.STRING};
      assertThrows(CudfException.class,
          () -> VariantUtils.getVariantFieldValues(nonVariant, paths));
      assertThrows(CudfException.class,
          () -> VariantUtils.getVariantFieldValuesWithStatus(nonVariant, paths));
      assertThrows(CudfException.class,
          () -> VariantUtils.extractVariantFields(nonVariant, paths, validTypes));
      assertThrows(CudfException.class,
          () -> VariantUtils.extractVariantFieldsWithStatus(nonVariant, paths, validTypes));
    }
  }

  @Test
  void multiFieldResultsCloseIndependently() {
    String[] paths = {"x", "y", "z"};
    try (ColumnVector variant = makeXyzVariantColumn();
         ColumnVector expectedX = ColumnVector.fromLists(
             BINARY_TYPE, VariantEncoder.int32(7), VariantEncoder.int32(42), null);
         ColumnVector expectedY = ColumnVector.fromLists(
             BINARY_TYPE, VariantEncoder.string("hi"), null, VariantEncoder.string("zzz"));
         ColumnVector expectedXStatus = statuses(VariantOperationStatus.SUCCESS,
             VariantOperationStatus.SUCCESS, VariantOperationStatus.MISSING_PATH)) {
      VariantOperationResult[] results =
          VariantUtils.getVariantFieldValuesWithStatus(variant, paths);
      ColumnVector retainedValue = results[0].getValue().incRefCount();
      ColumnVector retainedStatus = results[0].getStatus().incRefCount();
      try {
        results[2].close();
        assertColumnsAreEqual(expectedY, results[1].getValue());
        results[1].close();
        results[1].close();
        assertColumnsAreEqual(expectedX, results[0].getValue());
        results[0].close();
        results[0].close();
        assertEquals(1, retainedValue.getRefCount());
        assertEquals(1, retainedStatus.getRefCount());
        assertColumnsAreEqual(expectedX, retainedValue);
        assertStatusColumnsAreEqual(expectedXStatus, retainedStatus);
      } finally {
        retainedValue.close();
        retainedStatus.close();
        for (VariantOperationResult result : results) {
          result.close();
        }
      }

      try (CloseableArray<ColumnVector> values =
               CloseableArray.wrap(VariantUtils.getVariantFieldValues(variant, paths))) {
        values.closeAt(2);
        assertColumnsAreEqual(expectedY, values.get(1));
        values.closeAt(1);
        assertColumnsAreEqual(expectedX, values.get(0));
      }
    }
  }

  /**
   * The source types and their counts that {@code extractTypedVariantFields} should return for a
   * path: the logical type of the raw value of each TYPE_MISMATCH row, and
   * {@link VariantOperationResult#NO_SOURCE_TYPE} elsewhere.
   */
  private static int[] expectedSourceTypes(ColumnView rawValue, ColumnView finalStatus,
      long[] counts) {
    try (ColumnVector logical = VariantUtils.getVariantTypeId(rawValue);
         HostColumnVector hostLogical = logical.copyToHost();
         HostColumnVector hostStatus = finalStatus.copyToHost()) {
      int rows = (int) finalStatus.getRowCount();
      int[] expected = new int[rows];
      for (int row = 0; row < rows; row++) {
        expected[row] = VariantOperationResult.NO_SOURCE_TYPE;
        if ((hostStatus.getByte(row) & 0xff) ==
            VariantOperationStatus.TYPE_MISMATCH.getNativeId()) {
          assertFalse(hostLogical.isNull(row));
          expected[row] = hostLogical.getByte(row) & 0xff;
          counts[expected[row]]++;
        }
      }
      return expected;
    }
  }

  private static int[] unsignedBytes(ColumnView column) {
    try (HostColumnVector host = column.copyToHost()) {
      int[] values = new int[(int) column.getRowCount()];
      for (int row = 0; row < values.length; row++) {
        values[row] = host.getByte(row) & 0xff;
      }
      return values;
    }
  }

  /**
   * Check that {@code extractTypedVariantFields} agrees with the multi-path raw extraction followed
   * by a per-path cast that propagates the extraction status, with and without returned statuses,
   * and that its status counts and null counts match the returned columns. A call with source
   * types also returns the stored type of the TYPE_MISMATCH rows, and changes nothing else.
   */
  private static void assertTypedMatchesStaged(
      ColumnView variant, String[] paths, DType[] types, boolean[] anyWidth) {
    try (CloseableArray<VariantOperationResult> raw =
             CloseableArray.wrap(VariantUtils.getVariantFieldValuesWithStatus(variant, paths));
         CloseableArray<VariantOperationResult> typed = CloseableArray.wrap(
             VariantUtils.extractTypedVariantFields(variant, paths, types, anyWidth, 0, true));
         CloseableArray<VariantOperationResult> noStatus = CloseableArray.wrap(
             VariantUtils.extractTypedVariantFields(variant, paths, types, anyWidth, 0, false));
         CloseableArray<VariantOperationResult> withSources = CloseableArray.wrap(
             VariantUtils.extractTypedVariantFields(
                 variant, paths, types, anyWidth, 0, true, true))) {
      assertEquals(paths.length, typed.size());
      assertEquals(paths.length, noStatus.size());
      assertEquals(paths.length, withSources.size());
      for (int i = 0; i < paths.length; i++) {
        String name = "paths[" + i + "] = " + paths[i] + " as " + types[i];
        boolean any = anyWidth != null && anyWidth[i];
        ColumnVector rawValue = raw.get(i).getValue();
        ColumnVector rawStatus = raw.get(i).getStatus();
        try (VariantOperationResult expected = any
                 ? VariantUtils.castVariantIntegerWithStatus(rawValue, types[i], rawStatus)
                 : VariantUtils.castVariantValueWithStatus(rawValue, types[i], rawStatus)) {
          VariantOperationResult got = typed.get(i);
          assertEquals(types[i], got.getValue().getType(), name);
          assertColumnsAreEqual(expected.getValue(), got.getValue(), name);
          assertStatusColumnsAreEqual(expected.getStatus(), got.getStatus());
          long[] counts = VariantUtils.countVariantStatuses(expected.getStatus());
          assertArrayEquals(counts, got.getStatusCounts(), name);
          assertEquals(counts[VariantOperationStatus.MISSING_PATH.getNativeId()],
              got.getStatusCount(VariantOperationStatus.MISSING_PATH), name);
          assertEquals(variant.getRowCount() - counts[VariantOperationStatus.SUCCESS.getNativeId()],
              got.getValue().getNullCount(), name);

          VariantOperationResult bare = noStatus.get(i);
          assertNull(bare.getStatus(), name);
          assertColumnsAreEqual(expected.getValue(), bare.getValue(), name);
          assertArrayEquals(counts, bare.getStatusCounts(), name);
          assertNull(got.getSourceTypes(), name);
          assertNull(got.getSourceTypeCounts(), name);

          VariantOperationResult sourced = withSources.get(i);
          assertColumnsAreEqual(expected.getValue(), sourced.getValue(), name);
          assertStatusColumnsAreEqual(expected.getStatus(), sourced.getStatus());
          assertArrayEquals(counts, sourced.getStatusCounts(), name);
          long[] typeCounts = new long[VariantLogicalType.values().length];
          int[] sources = expectedSourceTypes(rawValue, expected.getStatus(), typeCounts);
          assertEquals(DType.UINT8, sourced.getSourceTypes().getType(), name);
          assertNull(sourced.getSourceTypes().getValid(), name);
          assertArrayEquals(sources, unsignedBytes(sourced.getSourceTypes()), name);
          assertArrayEquals(typeCounts, sourced.getSourceTypeCounts(), name);
          assertEquals(Arrays.stream(typeCounts).sum(),
              sourced.getStatusCount(VariantOperationStatus.TYPE_MISMATCH), name);
        }
      }
    }
  }

  @SuppressWarnings("unchecked")
  private static ColumnVector makeTypedMixVariantColumn() {
    VariantEncoder encoder = new VariantEncoder("a", "b", "s", "o", "x");
    List<StructData> rows = new ArrayList<>();
    List<Byte>[] leaves = new List[] {
        VariantEncoder.int8(-5), VariantEncoder.int16(300), VariantEncoder.int32(-70000),
        VariantEncoder.int64(1L << 40), VariantEncoder.float32(1.5f),
        VariantEncoder.float64(-2.25), VariantEncoder.decimal4(12345, 2),
        VariantEncoder.decimal8(-987654321L, 4), VariantEncoder.bool(true),
        VariantEncoder.nullValue(), VariantEncoder.string(""), VariantEncoder.string("short"),
        VariantEncoder.string(new String(new char[40]).replace('\0', 'L')),
        VariantEncoder.timestamp(1700000000000123L, false, false),
        VariantEncoder.timestamp(17L, true, true), VariantEncoder.primitiveHeader(25)};
    Random random = new Random(7);
    for (int row = 0; row < 3000; row++) {
      int kind = random.nextInt(10);
      if (kind == 0) {
        rows.add(null);
      } else if (kind == 1) {
        rows.add(variant(encoder.metadata(), leaves[random.nextInt(leaves.length)]));
      } else {
        rows.add(variant(encoder.metadata(), encoder.object(fields(
            field("a", leaves[random.nextInt(leaves.length)]),
            field("b", leaves[random.nextInt(leaves.length)]),
            field("o", encoder.object(fields(
                field("x", leaves[random.nextInt(leaves.length)])))),
            field("s", leaves[random.nextInt(leaves.length)])))));
      }
    }
    return ColumnVector.fromStructs(VARIANT_TYPE, rows.toArray(new StructData[0]));
  }

  @Test
  void typedMultiFieldMatchesStagedExtractionForEveryType() {
    DType[] targets = {
        DType.STRING, DType.INT8, DType.INT16, DType.INT32, DType.INT64, DType.FLOAT32,
        DType.FLOAT64, DType.BOOL8, DType.create(DType.DTypeEnum.DECIMAL32, -2),
        DType.create(DType.DTypeEnum.DECIMAL64, 1),
        DType.create(DType.DTypeEnum.DECIMAL128, -10), DType.TIMESTAMP_MICROSECONDS,
        DType.TIMESTAMP_NANOSECONDS};
    String[] basePaths = {"a", "$.b", "s", "o.x", "a.x", "missing"};
    String[] paths = new String[targets.length * basePaths.length];
    DType[] types = new DType[paths.length];
    for (int t = 0; t < targets.length; t++) {
      for (int p = 0; p < basePaths.length; p++) {
        paths[t * basePaths.length + p] = basePaths[p];
        types[t * basePaths.length + p] = targets[t];
      }
    }
    try (ColumnVector variant = makeTypedMixVariantColumn()) {
      assertTypedMatchesStaged(variant, paths, types, null);
      ColumnVector[] slices = variant.slice(17, 2911);
      try (ColumnVector slice = slices[0]) {
        assertTypedMatchesStaged(slice, paths, types, null);
      }
    }
  }

  @Test
  void typedMultiFieldAnyWidthIntegerMatchesCastVariantInteger() {
    String[] paths = {"a", "a", "a", "a", "b", "s", "a"};
    DType[] types = {
        DType.INT8, DType.INT16, DType.INT32, DType.INT64, DType.INT64, DType.STRING, DType.INT64};
    boolean[] anyWidth = {true, true, true, true, true, false, false};
    try (ColumnVector variant = makeTypedMixVariantColumn()) {
      assertTypedMatchesStaged(variant, paths, types, anyWidth);
    }
  }

  @Test
  void typedMultiFieldReportsUnknownTypeOnPathSteps() {
    VariantEncoder encoder = new VariantEncoder("a", "b");
    List<Byte> uuid = concat(VariantEncoder.primitiveHeader(20), VariantEncoder.box(new byte[16]));
    String[] paths = {"a", "a.b", "$[0]"};
    DType[] types = {DType.STRING, DType.STRING, DType.INT64};
    long uuidMask = 1L << 20;
    try (ColumnVector variant = ColumnVector.fromStructs(
             VARIANT_TYPE,
             variant(encoder.metadata(), encoder.object(fields(field("a", uuid)))),
             variant(encoder.metadata(), uuid),
             variant(encoder.metadata(), encoder.object(fields(
                 field("a", VariantEncoder.int8(1))))),
             null);
         CloseableArray<VariantOperationResult> plain = CloseableArray.wrap(
             VariantUtils.extractTypedVariantFields(variant, paths, types, null, 0, true));
         CloseableArray<VariantOperationResult> masked = CloseableArray.wrap(
             VariantUtils.extractTypedVariantFields(variant, paths, types, null, uuidMask, true));
         ColumnVector leaf = statuses(VariantOperationStatus.TYPE_MISMATCH,
             VariantOperationStatus.MISSING_PATH, VariantOperationStatus.TYPE_MISMATCH,
             VariantOperationStatus.ROW_NULL);
         ColumnVector maskedLeaf = statuses(VariantOperationStatus.TYPE_MISMATCH,
             VariantOperationStatus.UNKNOWN_TYPE, VariantOperationStatus.TYPE_MISMATCH,
             VariantOperationStatus.ROW_NULL);
         ColumnVector step = statuses(VariantOperationStatus.MISSING_PATH,
             VariantOperationStatus.MISSING_PATH, VariantOperationStatus.MISSING_PATH,
             VariantOperationStatus.ROW_NULL);
         ColumnVector maskedStep = statuses(VariantOperationStatus.UNKNOWN_TYPE,
             VariantOperationStatus.UNKNOWN_TYPE, VariantOperationStatus.MISSING_PATH,
             VariantOperationStatus.ROW_NULL);
         ColumnVector maskedRoot = statuses(VariantOperationStatus.MISSING_PATH,
             VariantOperationStatus.UNKNOWN_TYPE, VariantOperationStatus.MISSING_PATH,
             VariantOperationStatus.ROW_NULL)) {
      assertStatusColumnsAreEqual(leaf, plain.get(0).getStatus());
      assertStatusColumnsAreEqual(step, plain.get(1).getStatus());
      assertStatusColumnsAreEqual(step, plain.get(2).getStatus());
      // The final value of a path is never checked against the mask
      assertStatusColumnsAreEqual(maskedLeaf, masked.get(0).getStatus());
      assertStatusColumnsAreEqual(maskedStep, masked.get(1).getStatus());
      assertStatusColumnsAreEqual(maskedRoot, masked.get(2).getStatus());
      assertEquals(2, masked.get(1).getStatusCount(VariantOperationStatus.UNKNOWN_TYPE));
      assertEquals(0, plain.get(1).getStatusCount(VariantOperationStatus.UNKNOWN_TYPE));
      for (int i = 0; i < paths.length; i++) {
        assertColumnsAreEqual(plain.get(i).getValue(), masked.get(i).getValue());
      }
    }
  }

  @Test
  void typedMultiFieldReturnsSourceTypesOfMismatchedRows() {
    VariantEncoder encoder = new VariantEncoder("a", "o", "x");
    List<Byte> uuid = concat(VariantEncoder.primitiveHeader(20), VariantEncoder.box(new byte[16]));
    // Leaves of "a" and of "o.x", with their logical types
    List<List<Byte>> leaves = Arrays.asList(
        VariantEncoder.int8(5), VariantEncoder.int64(1L << 40), VariantEncoder.float64(2.5),
        VariantEncoder.float32(1.5f), VariantEncoder.decimal4(12345, 2), VariantEncoder.bool(true),
        VariantEncoder.string("text"), uuid,
        VariantEncoder.timestamp(17L, false, false), VariantEncoder.timestamp(17L, true, true),
        encoder.object(fields(field("x", VariantEncoder.int8(1)))),
        VariantEncoder.nullValue());
    VariantLogicalType[] leafTypes = {
        VariantLogicalType.LONG_VALUE, VariantLogicalType.LONG_VALUE,
        VariantLogicalType.DOUBLE_VALUE, VariantLogicalType.FLOAT_VALUE,
        VariantLogicalType.DECIMAL, VariantLogicalType.BOOLEAN, VariantLogicalType.STRING,
        VariantLogicalType.UUID, VariantLogicalType.TIMESTAMP, VariantLogicalType.TIMESTAMP_NTZ,
        VariantLogicalType.OBJECT, VariantLogicalType.NULL_VALUE};
    List<StructData> rows = new ArrayList<>();
    for (List<Byte> leaf : leaves) {
      rows.add(variant(encoder.metadata(), encoder.object(fields(
          field("a", leaf), field("o", encoder.object(fields(field("x", leaf))))))));
    }
    rows.add(variant(encoder.metadata(), encoder.object(fields(field("x", leaves.get(0))))));
    rows.add(null);
    String[] paths = {"a", "o.x", "a"};
    DType[] types = {DType.INT64, DType.STRING, DType.FLOAT64};
    boolean[] anyWidth = {true, false, false};
    int none = VariantOperationResult.NO_SOURCE_TYPE;
    try (ColumnVector variant = ColumnVector.fromStructs(
             VARIANT_TYPE, rows.toArray(new StructData[0]));
         CloseableArray<VariantOperationResult> got = CloseableArray.wrap(
             VariantUtils.extractTypedVariantFields(
                 variant, paths, types, anyWidth, 0, true, true));
         CloseableArray<VariantOperationResult> bare = CloseableArray.wrap(
             VariantUtils.extractTypedVariantFields(
                 variant, paths, types, anyWidth, 0, false, false))) {
      VariantLogicalType[] matching = {
          VariantLogicalType.LONG_VALUE, VariantLogicalType.STRING,
          VariantLogicalType.DOUBLE_VALUE};
      for (int p = 0; p < paths.length; p++) {
        int[] expected = new int[rows.size()];
        long[] counts = new long[VariantLogicalType.values().length];
        for (int i = 0; i < leaves.size(); i++) {
          VariantLogicalType type = leafTypes[i];
          boolean mismatch = type != matching[p] && type != VariantLogicalType.NULL_VALUE;
          expected[i] = mismatch ? type.getNativeId() : none;
          if (mismatch) {
            counts[type.getNativeId()]++;
          }
        }
        // a missing path and a null row
        expected[leaves.size()] = none;
        expected[leaves.size() + 1] = none;
        VariantOperationResult result = got.get(p);
        assertArrayEquals(expected, unsignedBytes(result.getSourceTypes()), paths[p]);
        assertArrayEquals(counts, result.getSourceTypeCounts(), paths[p]);
        assertEquals(counts[VariantLogicalType.UUID.getNativeId()],
            result.getSourceTypeCount(VariantLogicalType.UUID), paths[p]);
        assertEquals(Arrays.stream(counts).sum(),
            result.getStatusCount(VariantOperationStatus.TYPE_MISMATCH), paths[p]);
        assertColumnsAreEqual(bare.get(p).getValue(), result.getValue(), paths[p]);
        assertArrayEquals(bare.get(p).getStatusCounts(), result.getStatusCounts(), paths[p]);
        assertNull(bare.get(p).getStatus());
        assertNull(bare.get(p).getSourceTypes());
        assertNull(bare.get(p).getSourceTypeCounts());
        assertThrows(IllegalStateException.class,
            () -> bare.get(0).getSourceTypeCount(VariantLogicalType.UUID));
      }
      // The long leaf as BIGINT and the timestamp leaves as STRING are the per-type counts
      assertEquals(0, got.get(0).getSourceTypeCount(VariantLogicalType.LONG_VALUE));
      assertEquals(2, got.get(1).getSourceTypeCount(VariantLogicalType.LONG_VALUE));
      assertEquals(1, got.get(1).getSourceTypeCount(VariantLogicalType.TIMESTAMP));

      // A source type column closes with its result, and a retained one outlives it
      VariantOperationResult[] again = VariantUtils.extractTypedVariantFields(
          variant, paths, types, anyWidth, 0, false, true);
      ColumnVector retained = again[0].getSourceTypes().incRefCount();
      try {
        for (VariantOperationResult result : again) {
          assertNull(result.getStatus());
          result.close();
          result.close();
        }
        assertEquals(1, retained.getRefCount());
        assertArrayEquals(unsignedBytes(got.get(0).getSourceTypes()), unsignedBytes(retained));
      } finally {
        retained.close();
      }
    }
  }

  @Test
  void typedMultiFieldSparkTryCast() {
    // Expected values follow CPU Spark 4.1.1's try_variant_get (see the SparkTryCastTest gtests)
    VariantEncoder encoder = new VariantEncoder("a", "b");
    byte[] uuidBytes = new byte[16];
    for (int i = 0; i < 16; i++) {
      uuidBytes[i] = (byte) i;
    }
    List<List<Byte>> leaves = Arrays.asList(
        VariantEncoder.int64(2147483648L),
        VariantEncoder.float64(2.5),
        VariantEncoder.float64(Double.NaN),
        VariantEncoder.decimal8(59999999999999999L, 16),
        VariantEncoder.decimal4(10, 8),
        VariantEncoder.bool(true),
        concat(VariantEncoder.primitiveHeader(20), VariantEncoder.box(uuidBytes)),
        VariantEncoder.string("12"),
        VariantEncoder.decimal4(1000000000, 0),
        VariantEncoder.float32(1.0E20f),
        VariantEncoder.decimal16(BigInteger.TEN.pow(37), 0));
    List<StructData> rows = new ArrayList<>();
    for (List<Byte> leaf : leaves) {
      rows.add(variant(encoder.metadata(), encoder.object(fields(field("a", leaf)))));
    }
    rows.add(null);
    rows.add(variant(encoder.metadata(),
        encoder.object(fields(field("b", VariantEncoder.int8(1))))));
    String[] paths = {"a", "a", "a", "a", "a", "a"};
    DType[] types = {
        DType.BOOL8, DType.INT32, DType.INT64, DType.FLOAT64, DType.FLOAT32, DType.STRING};
    boolean[] tryCast = {true, true, true, true, true, true};
    VariantOperationStatus ok = VariantOperationStatus.SUCCESS;
    VariantOperationStatus ovf = VariantOperationStatus.OVERFLOW;
    VariantOperationStatus tm = VariantOperationStatus.TYPE_MISMATCH;
    VariantOperationStatus bad = VariantOperationStatus.MALFORMED_VARIANT;
    VariantOperationStatus rowNull = VariantOperationStatus.ROW_NULL;
    VariantOperationStatus missing = VariantOperationStatus.MISSING_PATH;
    int none = VariantOperationResult.NO_SOURCE_TYPE;
    int dbl = VariantLogicalType.DOUBLE_VALUE.getNativeId();
    int flt = VariantLogicalType.FLOAT_VALUE.getNativeId();
    int dec = VariantLogicalType.DECIMAL.getNativeId();
    int uuid = VariantLogicalType.UUID.getNativeId();
    int str = VariantLogicalType.STRING.getNativeId();
    try (ColumnVector variant = ColumnVector.fromStructs(
             VARIANT_TYPE, rows.toArray(new StructData[0]));
         CloseableArray<VariantOperationResult> got = CloseableArray.wrap(
             VariantUtils.extractTypedVariantFields(
                 variant, paths, types, null, tryCast, 0, true, true));
         CloseableArray<VariantOperationResult> plain = CloseableArray.wrap(
             VariantUtils.extractTypedVariantFields(
                 variant, paths, types, null, null, 0, true, true));
         ColumnVector bools = ColumnVector.fromBoxedBooleans(
             true, true, true, true, true, true, null, null, null, true, true, null, null);
         ColumnVector ints = ColumnVector.fromBoxedInts(
             null, 2, null, 6, 0, 1, null, null, null, null, null, null, null);
         ColumnVector longs = ColumnVector.fromBoxedLongs(
             2147483648L, 2L, null, 5L, 0L, 1L, null, null, null, null, null, null, null);
         ColumnVector doubles = ColumnVector.fromBoxedDoubles(
             2147483648.0, 2.5, Double.NaN, null, 1.0E-7, 1.0, null, null, null,
             (double) 1.0E20f, null, null, null);
         ColumnVector floats = ColumnVector.fromBoxedFloats(
             2.14748365E9f, 2.5f, Float.NaN, null, 1.0E-7f, 1.0f, null, null, null, 1.0E20f,
             null, null, null);
         ColumnVector strings = ColumnVector.fromStrings(
             "2147483648", null, null, "5.9999999999999999", "0.0000001", "true",
             "00010203-0405-0607-0809-0a0b0c0d0e0f", "12", null, null,
             "10000000000000000000000000000000000000", null, null);
         ColumnVector boolStatus = statuses(
             ok, ok, ok, ok, ok, ok, tm, tm, bad, ok, ok, rowNull, missing);
         ColumnVector intStatus = statuses(
             ovf, ok, ovf, ok, ok, ok, tm, tm, bad, ovf, ovf, rowNull, missing);
         ColumnVector longStatus = statuses(
             ok, ok, ovf, ok, ok, ok, tm, tm, bad, ovf, ovf, rowNull, missing);
         ColumnVector doubleStatus = statuses(
             ok, ok, ok, tm, ok, ok, tm, tm, bad, ok, tm, rowNull, missing);
         ColumnVector floatStatus = statuses(
             ok, ok, ok, tm, ok, ok, tm, tm, bad, ok, tm, rowNull, missing);
         ColumnVector stringStatus = statuses(
             ok, tm, tm, ok, ok, ok, ok, ok, bad, tm, ok, rowNull, missing)) {
      ColumnVector[] values = {bools, ints, longs, doubles, floats, strings};
      ColumnVector[] expectedStatus = {
          boolStatus, intStatus, longStatus, doubleStatus, floatStatus, stringStatus};
      int[][] sources = {
          {none, none, none, none, none, none, uuid, str, none, none, none, none, none},
          {none, none, none, none, none, none, uuid, str, none, none, none, none, none},
          {none, none, none, none, none, none, uuid, str, none, none, none, none, none},
          {none, none, none, dec, none, none, uuid, str, none, none, dec, none, none},
          {none, none, none, dec, none, none, uuid, str, none, none, dec, none, none},
          {none, dbl, dbl, none, none, none, none, none, none, flt, none, none, none}};
      for (int p = 0; p < paths.length; p++) {
        String name = "a as " + types[p];
        VariantOperationResult result = got.get(p);
        assertColumnsAreEqual(values[p], result.getValue(), name);
        assertStatusColumnsAreEqual(expectedStatus[p], result.getStatus());
        assertArrayEquals(VariantUtils.countVariantStatuses(expectedStatus[p]),
            result.getStatusCounts(), name);
        assertArrayEquals(sources[p], unsignedBytes(result.getSourceTypes()), name);
        long[] typeCounts = new long[VariantLogicalType.values().length];
        for (int source : sources[p]) {
          if (source != none) {
            typeCounts[source]++;
          }
        }
        assertArrayEquals(typeCounts, result.getSourceTypeCounts(), name);
        // Only the rows the plain decode found to be of another type change
        int[] plainStatus = unsignedBytes(plain.get(p).getStatus());
        int[] tryStatus = unsignedBytes(result.getStatus());
        for (int row = 0; row < plainStatus.length; row++) {
          if (plainStatus[row] != tm.getNativeId()) {
            assertEquals(plainStatus[row], tryStatus[row], name + " row " + row);
          }
        }
      }
    }
  }

  @Test
  void typedMultiFieldSparkTryCastArguments() {
    String[] paths = {"x", "y"};
    try (ColumnVector variant = makeXyzVariantColumn()) {
      assertThrows(IllegalArgumentException.class, () -> VariantUtils.extractTypedVariantFields(
          variant, paths, new DType[] {DType.INT32, DType.STRING}, null, new boolean[] {true}, 0,
          true, false));
      assertThrows(IllegalArgumentException.class, () -> VariantUtils.extractTypedVariantFields(
          variant, paths, new DType[] {DType.INT32, DType.create(DType.DTypeEnum.DECIMAL64, -2)},
          null, new boolean[] {false, true}, 0, true, false));
      assertThrows(IllegalArgumentException.class, () -> VariantUtils.extractTypedVariantFields(
          variant, paths, new DType[] {DType.TIMESTAMP_MICROSECONDS, DType.STRING}, null,
          new boolean[] {true, true}, 0, true, false));
      // A flag on a decimal path that is not set is fine, and no flags is the old call
      DType[] types = {DType.INT32, DType.create(DType.DTypeEnum.DECIMAL64, -2)};
      try (CloseableArray<VariantOperationResult> flagged = CloseableArray.wrap(
               VariantUtils.extractTypedVariantFields(
                   variant, paths, types, null, new boolean[] {true, false}, 0, true, false));
           CloseableArray<VariantOperationResult> old = CloseableArray.wrap(
               VariantUtils.extractTypedVariantFields(variant, paths, types, null, 0, true))) {
        for (int i = 0; i < paths.length; i++) {
          assertColumnsAreEqual(old.get(i).getValue(), flagged.get(i).getValue());
          assertStatusColumnsAreEqual(old.get(i).getStatus(), flagged.get(i).getStatus());
        }
      }
    }
  }

  @Test
  void typedMultiFieldSparkDecimal() {
    // Expected values follow CPU Spark 4.1.1's try_variant_get(v, '$', 'decimal(p,s)') (see the
    // SparkDecimalTest gtests): HALF_UP rescaling, null (OVERFLOW) past the precision
    VariantEncoder encoder = new VariantEncoder("a", "b");
    BigInteger nines38 = BigInteger.TEN.pow(38).subtract(BigInteger.ONE);
    List<List<Byte>> leaves = Arrays.asList(
        VariantEncoder.decimal4(15, 1),
        VariantEncoder.decimal4(-25, 1),
        VariantEncoder.decimal8(999999999995L, 3),
        VariantEncoder.decimal16(nines38, 38),
        VariantEncoder.int64(Long.MAX_VALUE),
        VariantEncoder.int8(-7),
        VariantEncoder.bool(true),
        VariantEncoder.float64(1.5),
        VariantEncoder.string("12"),
        VariantEncoder.decimal4(1000000000, 0),
        VariantEncoder.decimal16(BigInteger.TEN.pow(37), 0));
    List<StructData> rows = new ArrayList<>();
    for (List<Byte> leaf : leaves) {
      rows.add(variant(encoder.metadata(), encoder.object(fields(field("a", leaf)))));
    }
    rows.add(null);
    rows.add(variant(encoder.metadata(),
        encoder.object(fields(field("b", VariantEncoder.int8(1))))));
    String[] paths = {"a", "a", "a", "a", "a", "a"};
    DType dec128 = DType.create(DType.DTypeEnum.DECIMAL128, 0);
    DType[] types = {
        DType.create(DType.DTypeEnum.DECIMAL32, 0),
        DType.create(DType.DTypeEnum.DECIMAL64, -2),
        dec128,
        DType.create(DType.DTypeEnum.DECIMAL128, -38),
        dec128,
        DType.create(DType.DTypeEnum.DECIMAL64, -2)};
    // decimal(1, 0), decimal(12, 2), decimal(19, 0), decimal(38, 38), decimal(19, 0) without the
    // TRY cast, and a decimal path decoded as before
    int[] precisions = {1, 12, 19, 38, 19, 0};
    boolean[] tryCast = {true, true, true, true, false, false};
    VariantOperationStatus ok = VariantOperationStatus.SUCCESS;
    VariantOperationStatus ovf = VariantOperationStatus.OVERFLOW;
    VariantOperationStatus tm = VariantOperationStatus.TYPE_MISMATCH;
    VariantOperationStatus bad = VariantOperationStatus.MALFORMED_VARIANT;
    VariantOperationStatus rowNull = VariantOperationStatus.ROW_NULL;
    VariantOperationStatus missing = VariantOperationStatus.MISSING_PATH;
    int none = VariantOperationResult.NO_SOURCE_TYPE;
    int dbl = VariantLogicalType.DOUBLE_VALUE.getNativeId();
    int str = VariantLogicalType.STRING.getNativeId();
    int lng = VariantLogicalType.LONG_VALUE.getNativeId();
    int bln = VariantLogicalType.BOOLEAN.getNativeId();
    String[][] values = {
        {"2", "-3", null, "1", null, "-7", "1", null, null, null, null, null, null},
        {"1.50", "-2.50", "1000000000.00", "1.00", null, "-7.00", "1.00", null, null, null, null,
            null, null},
        {"2", "-3", "1000000000", "1", "9223372036854775807", "-7", "1", null, null, null, null,
            null, null},
        {null, null, null, "0." + nines38.toString(), null, null, null, null, null, null, null,
            null, null},
        {"2", "-3", "1000000000", "1", null, null, null, null, null, null, null, null, null}};
    VariantOperationStatus[][] expectedStatus = {
        {ok, ok, ovf, ok, ovf, ok, ok, tm, tm, bad, ovf, rowNull, missing},
        {ok, ok, ok, ok, ovf, ok, ok, tm, tm, bad, ovf, rowNull, missing},
        {ok, ok, ok, ok, ok, ok, ok, tm, tm, bad, ovf, rowNull, missing},
        {ovf, ovf, ovf, ok, ovf, ovf, ovf, tm, tm, bad, ovf, rowNull, missing},
        {ok, ok, ok, ok, tm, tm, tm, tm, tm, bad, ovf, rowNull, missing}};
    int[][] sources = {
        {none, none, none, none, none, none, none, dbl, str, none, none, none, none},
        {none, none, none, none, none, none, none, dbl, str, none, none, none, none},
        {none, none, none, none, none, none, none, dbl, str, none, none, none, none},
        {none, none, none, none, none, none, none, dbl, str, none, none, none, none},
        {none, none, none, none, lng, lng, bln, dbl, str, none, none, none, none}};
    try (ColumnVector variant = ColumnVector.fromStructs(
             VARIANT_TYPE, rows.toArray(new StructData[0]));
         CloseableArray<VariantOperationResult> got = CloseableArray.wrap(
             VariantUtils.extractTypedVariantFields(
                 variant, paths, types, null, tryCast, precisions, 0, true, true));
         CloseableArray<VariantOperationResult> bare = CloseableArray.wrap(
             VariantUtils.extractTypedVariantFields(
                 variant, paths, types, null, tryCast, precisions, 0, false, false));
         CloseableArray<VariantOperationResult> old = CloseableArray.wrap(
             VariantUtils.extractTypedVariantFields(variant, paths, types, null, 0, true))) {
      for (int p = 0; p < values.length; p++) {
        String name = "a as " + types[p] + " of precision " + precisions[p];
        VariantOperationResult result = got.get(p);
        assertEquals(types[p], result.getValue().getType(), name);
        try (HostColumnVector host = result.getValue().copyToHost()) {
          for (int row = 0; row < values[p].length; row++) {
            if (values[p][row] == null) {
              assertTrue(host.isNull(row), name + " row " + row);
            } else {
              assertFalse(host.isNull(row), name + " row " + row);
              assertEquals(new java.math.BigDecimal(values[p][row]), host.getBigDecimal(row),
                  name + " row " + row);
            }
          }
        }
        try (ColumnVector expected = statuses(expectedStatus[p])) {
          assertStatusColumnsAreEqual(expected, result.getStatus());
          assertArrayEquals(VariantUtils.countVariantStatuses(expected),
              result.getStatusCounts(), name);
        }
        assertArrayEquals(sources[p], unsignedBytes(result.getSourceTypes()), name);
        long[] typeCounts = new long[VariantLogicalType.values().length];
        for (int source : sources[p]) {
          if (source != none) {
            typeCounts[source]++;
          }
        }
        assertArrayEquals(typeCounts, result.getSourceTypeCounts(), name);
        assertColumnsAreEqual(result.getValue(), bare.get(p).getValue(), name);
        assertArrayEquals(result.getStatusCounts(), bare.get(p).getStatusCounts(), name);
      }
      // Without a precision the path decodes as the overloads without one do (truncating)
      int last = paths.length - 1;
      assertColumnsAreEqual(old.get(last).getValue(), got.get(last).getValue());
      assertStatusColumnsAreEqual(old.get(last).getStatus(), got.get(last).getStatus());
    }
  }

  @Test
  void typedMultiFieldSparkDecimalArguments() {
    String[] paths = {"x", "y"};
    DType dec64 = DType.create(DType.DTypeEnum.DECIMAL64, -2);
    try (ColumnVector variant = makeXyzVariantColumn()) {
      // Not one per path, a non-decimal type, more digits than the type holds, a negative Spark
      // scale, a scale above the precision
      for (Object[] bad : new Object[][] {
          {new DType[] {DType.INT32, dec64}, new int[] {10}},
          {new DType[] {DType.INT32, dec64}, new int[] {10, 10}},
          {new DType[] {DType.create(DType.DTypeEnum.DECIMAL32, 0), dec64}, new int[] {10, 0}},
          {new DType[] {DType.create(DType.DTypeEnum.DECIMAL128, 0), dec64}, new int[] {39, 0}},
          {new DType[] {DType.create(DType.DTypeEnum.DECIMAL128, 0), dec64}, new int[] {-1, 0}},
          {new DType[] {DType.create(DType.DTypeEnum.DECIMAL64, 1), dec64}, new int[] {10, 0}},
          {new DType[] {DType.create(DType.DTypeEnum.DECIMAL64, -11), dec64}, new int[] {10, 0}}}) {
        assertThrows(IllegalArgumentException.class, () -> VariantUtils.extractTypedVariantFields(
            variant, paths, (DType[]) bad[0], null, null, (int[]) bad[1], 0, true, false));
      }
      // A TRY cast flag on a decimal path needs a precision
      assertThrows(IllegalArgumentException.class, () -> VariantUtils.extractTypedVariantFields(
          variant, paths, new DType[] {dec64, dec64}, null, new boolean[] {false, true},
          new int[] {10, 0}, 0, true, false));
      // Zero precisions, or none, decode as the overloads without them
      DType[] types = {DType.INT32, dec64};
      try (CloseableArray<VariantOperationResult> zeros = CloseableArray.wrap(
               VariantUtils.extractTypedVariantFields(
                   variant, paths, types, null, null, new int[] {0, 0}, 0, true, false));
           CloseableArray<VariantOperationResult> old = CloseableArray.wrap(
               VariantUtils.extractTypedVariantFields(variant, paths, types, null, 0, true));
           CloseableArray<VariantOperationResult> valid = CloseableArray.wrap(
               VariantUtils.extractTypedVariantFields(variant, paths,
                   new DType[] {DType.create(DType.DTypeEnum.DECIMAL32, -9),
                       DType.create(DType.DTypeEnum.DECIMAL128, -38)},
                   null, new boolean[] {true, true}, new int[] {9, 38}, 0, true, true))) {
        for (int i = 0; i < paths.length; i++) {
          assertColumnsAreEqual(old.get(i).getValue(), zeros.get(i).getValue());
          assertStatusColumnsAreEqual(old.get(i).getStatus(), zeros.get(i).getStatus());
        }
        assertEquals(2, valid.size());
      }
    }
  }

  @Test
  void typedMultiFieldEmptyInputsAndArguments() {
    String[] paths = {"x", "y"};
    DType[] types = {DType.INT32, DType.STRING};
    try (ColumnVector variant = makeXyzVariantColumn();
         ColumnVector empty = ColumnVector.fromStructs(VARIANT_TYPE);
         CloseableArray<VariantOperationResult> none = CloseableArray.wrap(
             VariantUtils.extractTypedVariantFields(
                 variant, new String[0], new DType[0], null, 0, true));
         CloseableArray<VariantOperationResult> emptyRows = CloseableArray.wrap(
             VariantUtils.extractTypedVariantFields(empty, paths, types, null, 0, true))) {
      assertEquals(0, none.size());
      assertEquals(2, emptyRows.size());
      for (int i = 0; i < 2; i++) {
        assertEquals(types[i], emptyRows.get(i).getValue().getType());
        assertEquals(0, emptyRows.get(i).getValue().getRowCount());
        assertEquals(0, emptyRows.get(i).getStatus().getRowCount());
        assertArrayEquals(new long[VariantOperationStatus.values().length],
            emptyRows.get(i).getStatusCounts());
      }
      try (CloseableArray<VariantOperationResult> emptySources = CloseableArray.wrap(
               VariantUtils.extractTypedVariantFields(empty, paths, types, null, 0, false, true))) {
        for (int i = 0; i < 2; i++) {
          assertEquals(0, emptySources.get(i).getSourceTypes().getRowCount());
          assertEquals(DType.UINT8, emptySources.get(i).getSourceTypes().getType());
          assertArrayEquals(new long[VariantLogicalType.values().length],
              emptySources.get(i).getSourceTypeCounts());
        }
      }

      assertThrows(NullPointerException.class, () -> VariantUtils.extractTypedVariantFields(
          null, paths, types, null, 0, true));
      assertThrows(NullPointerException.class, () -> VariantUtils.extractTypedVariantFields(
          variant, new String[] {"x", null}, types, null, 0, true));
      assertThrows(IllegalArgumentException.class, () -> VariantUtils.extractTypedVariantFields(
          variant, paths, new DType[] {DType.INT32}, null, 0, true));
      assertThrows(IllegalArgumentException.class, () -> VariantUtils.extractTypedVariantFields(
          variant, paths, new DType[] {DType.INT32, DType.UINT32}, null, 0, true));
      assertThrows(IllegalArgumentException.class, () -> VariantUtils.extractTypedVariantFields(
          variant, paths, types, new boolean[] {true}, 0, true));
      assertThrows(IllegalArgumentException.class, () -> VariantUtils.extractTypedVariantFields(
          variant, paths, types, new boolean[] {false, true}, 0, true));
      assertThrows(CudfException.class, () -> VariantUtils.extractTypedVariantFields(
          variant, new String[] {"x", "$.a["}, types, null, 0, true));

      // Results without counts report that, and closing a result without a status works
      try (VariantOperationResult old = VariantUtils.extractVariantFieldWithStatus(
               variant, "x", DType.INT32)) {
        assertNull(old.getStatusCounts());
        assertThrows(IllegalStateException.class,
            () -> old.getStatusCount(VariantOperationStatus.SUCCESS));
      }
      VariantOperationResult[] bare = VariantUtils.extractTypedVariantFields(
          variant, paths, types, new boolean[] {true, false}, 0, false);
      for (VariantOperationResult result : bare) {
        result.close();
        result.close();
      }
    }
  }

  @Test
  void typedMultiFieldLooksUpObjectKeysAsSpark() {
    // Below 32 fields Spark scans an object's slots in order: a field id outside the dictionary
    // that is read before the key is found, or anywhere when the key is absent, is malformed, and
    // unsorted ids still find the key. These are the customer probe bytes: dictionary ids 0 and 1
    // are "aa" and "id", and the two fields hold INT8 7 and 8
    List<Byte> meta = bytes(1, 2, 0, 2, 4, 'a', 'a', 'i', 'd');
    String[] paths = {"$.z", "$.id"};
    DType[] types = {DType.INT64, DType.INT64};
    boolean[] anyWidth = {true, true};
    try (ColumnVector variant = ColumnVector.fromStructs(
             VARIANT_TYPE,
             variant(meta, bytes(2, 2, 127, 1, 0, 2, 4, 12, 7, 12, 8)),
             variant(meta, bytes(2, 2, 0, 1, 0, 2, 4, 12, 7, 12, 8)),
             variant(meta, bytes(2, 2, 1, 0, 0, 2, 4, 12, 7, 12, 8)));
         CloseableArray<VariantOperationResult> got = CloseableArray.wrap(
             VariantUtils.extractTypedVariantFields(variant, paths, types, anyWidth, 0, true));
         ColumnVector zStatus = statuses(VariantOperationStatus.MALFORMED_VARIANT,
             VariantOperationStatus.MISSING_PATH, VariantOperationStatus.MISSING_PATH);
         ColumnVector idStatus = statuses(VariantOperationStatus.MALFORMED_VARIANT,
             VariantOperationStatus.SUCCESS, VariantOperationStatus.SUCCESS);
         ColumnVector idValue = ColumnVector.fromBoxedLongs(null, 8L, 7L)) {
      assertStatusColumnsAreEqual(zStatus, got.get(0).getStatus());
      assertStatusColumnsAreEqual(idStatus, got.get(1).getStatus());
      assertColumnsAreEqual(idValue, got.get(1).getValue());
      assertEquals(1, got.get(0).getStatusCount(VariantOperationStatus.MALFORMED_VARIANT));
      assertTypedMatchesStaged(variant, paths, types, anyWidth);
    }
  }

  @Test
  void typedMultiFieldSparkFloatToStringJava17() {
    // The texts are those of Java 17's Double.toString / Float.toString (OpenJDK 17.0.2), which
    // Spark 4.1.1 on Java 17 prints for try_variant_get(v, '$', 'string')
    VariantEncoder encoder = new VariantEncoder("a", "b");
    List<List<Byte>> leaves = Arrays.asList(
        VariantEncoder.float64(1.23456789012345664E17),
        VariantEncoder.float64(Double.MIN_VALUE),
        VariantEncoder.float64(-0.0),
        VariantEncoder.float64(Double.NaN),
        VariantEncoder.float64(Double.NEGATIVE_INFINITY),
        VariantEncoder.float64(1.0E7),
        VariantEncoder.float64(9999999.999999998),
        VariantEncoder.float64(0.001),
        VariantEncoder.float64(9.999999999999998E-4),
        VariantEncoder.float64(2.0E-3),
        VariantEncoder.float64(100.0),
        VariantEncoder.float64(Double.MAX_VALUE),
        VariantEncoder.float32(1.23456792E8f),
        VariantEncoder.float32(Float.MIN_VALUE),
        VariantEncoder.float32(1.0E10f),
        VariantEncoder.float32(0.1f),
        VariantEncoder.float32(Float.POSITIVE_INFINITY),
        VariantEncoder.float32(-1.5f),
        VariantEncoder.int64(42),
        VariantEncoder.decimal4(12345, 2),
        VariantEncoder.string("s"),
        // A DOUBLE whose payload is cut short
        VariantEncoder.float64(1.5).subList(0, 5));
    List<StructData> rows = new ArrayList<>();
    for (List<Byte> leaf : leaves) {
      rows.add(variant(encoder.metadata(), encoder.object(fields(field("a", leaf)))));
    }
    rows.add(null);
    rows.add(variant(encoder.metadata(),
        encoder.object(fields(field("b", VariantEncoder.int8(1))))));
    String[] paths = {"a", "a", "a"};
    DType[] types = {DType.STRING, DType.STRING, DType.INT64};
    VariantOperationStatus ok = VariantOperationStatus.SUCCESS;
    VariantOperationStatus tm = VariantOperationStatus.TYPE_MISMATCH;
    VariantOperationStatus bad = VariantOperationStatus.MALFORMED_VARIANT;
    VariantOperationStatus rowNull = VariantOperationStatus.ROW_NULL;
    VariantOperationStatus missing = VariantOperationStatus.MISSING_PATH;
    VariantOperationStatus ovf = VariantOperationStatus.OVERFLOW;
    int none = VariantOperationResult.NO_SOURCE_TYPE;
    int dbl = VariantLogicalType.DOUBLE_VALUE.getNativeId();
    int flt = VariantLogicalType.FLOAT_VALUE.getNativeId();
    VariantUtils.TypedExtractOptions java17 = VariantUtils.TypedExtractOptions.builder()
        .withSparkTryCast(new boolean[] {true, false, true})
        .withSparkFloatToString(VariantUtils.SparkFloatToString.JAVA17)
        .withStatus(true)
        .withSourceTypes(true)
        .build();
    try (ColumnVector variant = ColumnVector.fromStructs(
             VARIANT_TYPE, rows.toArray(new StructData[0]));
         CloseableArray<VariantOperationResult> got = CloseableArray.wrap(
             VariantUtils.extractTypedVariantFields(variant, paths, types, java17));
         CloseableArray<VariantOperationResult> old = CloseableArray.wrap(
             VariantUtils.extractTypedVariantFields(variant, paths, types, null,
                 new boolean[] {true, false, true}, null, 0, true, true));
         ColumnVector strings = ColumnVector.fromStrings(
             "1.23456789012345664E17", "4.9E-324", "-0.0", "NaN", "-Infinity", "1.0E7",
             "9999999.999999998", "0.001", "9.999999999999998E-4", "0.002", "100.0",
             "1.7976931348623157E308", "1.23456792E8", "1.4E-45", "1.0E10", "0.1", "Infinity",
             "-1.5", "42", "123.45", "s", null, null, null);
         ColumnVector stringStatus = statuses(
             ok, ok, ok, ok, ok, ok, ok, ok, ok, ok, ok, ok, ok, ok, ok, ok, ok, ok, ok, ok, ok,
             bad, rowNull, missing);
         ColumnVector oldStringStatus = statuses(
             tm, tm, tm, tm, tm, tm, tm, tm, tm, tm, tm, tm, tm, tm, tm, tm, tm, tm, ok, ok, ok,
             bad, rowNull, missing);
         ColumnVector unflaggedStatus = statuses(
             tm, tm, tm, tm, tm, tm, tm, tm, tm, tm, tm, tm, tm, tm, tm, tm, tm, tm, tm, tm, ok,
             bad, rowNull, missing)) {
      VariantOperationResult flagged = got.get(0);
      assertColumnsAreEqual(strings, flagged.getValue());
      assertStatusColumnsAreEqual(stringStatus, flagged.getStatus());
      assertArrayEquals(VariantUtils.countVariantStatuses(stringStatus),
          flagged.getStatusCounts());
      int[] noSources = new int[rows.size()];
      Arrays.fill(noSources, none);
      assertArrayEquals(noSources, unsignedBytes(flagged.getSourceTypes()));
      assertEquals(0, flagged.getSourceTypeCount(VariantLogicalType.DOUBLE_VALUE));
      // Without the option, DOUBLE and FLOAT rows stay TYPE_MISMATCH with their stored type
      assertStatusColumnsAreEqual(oldStringStatus, old.get(0).getStatus());
      int[] oldSources = unsignedBytes(old.get(0).getSourceTypes());
      for (int row = 0; row < 18; row++) {
        assertEquals(row < 12 ? dbl : flt, oldSources[row], "row " + row);
      }
      assertEquals(12, old.get(0).getSourceTypeCount(VariantLogicalType.DOUBLE_VALUE));
      assertEquals(6, old.get(0).getSourceTypeCount(VariantLogicalType.FLOAT_VALUE));
      // A path without the TRY cast flag, and a path of another type, are unaffected
      assertStatusColumnsAreEqual(unflaggedStatus, got.get(1).getStatus());
      for (int p = 1; p < paths.length; p++) {
        assertColumnsAreEqual(old.get(p).getValue(), got.get(p).getValue());
        assertStatusColumnsAreEqual(old.get(p).getStatus(), got.get(p).getStatus());
        assertArrayEquals(unsignedBytes(old.get(p).getSourceTypes()),
            unsignedBytes(got.get(p).getSourceTypes()));
      }
      assertEquals(ovf, VariantOperationStatus.fromNative(
          unsignedBytes(got.get(2).getStatus())[3]));
    }
  }

  @Test
  void typedMultiFieldSparkFloatToStringMatchesRunningJvm() {
    // On Java 17 and 18, where Spark's text is the JVM's own Double.toString / Float.toString,
    // random values of every exponent must print exactly as this JVM prints them
    int feature = Runtime.version().feature();
    if (feature < 17 || feature > 18) {
      return;
    }
    VariantEncoder encoder = new VariantEncoder("a");
    Random random = new Random(20261128);
    int n = 20000;
    List<StructData> rows = new ArrayList<>();
    String[] expected = new String[n];
    for (int i = 0; i < n; i++) {
      List<Byte> leaf;
      if (i % 2 == 0) {
        double d = Double.longBitsToDouble(random.nextLong());
        expected[i] = Double.toString(d);
        leaf = VariantEncoder.float64(d);
      } else {
        float f = Float.intBitsToFloat(random.nextInt());
        expected[i] = Float.toString(f);
        leaf = VariantEncoder.float32(f);
      }
      rows.add(variant(encoder.metadata(), encoder.object(fields(field("a", leaf)))));
    }
    VariantUtils.TypedExtractOptions options = VariantUtils.TypedExtractOptions.builder()
        .withSparkTryCast(new boolean[] {true})
        .withSparkFloatToString(VariantUtils.SparkFloatToString.JAVA17)
        .build();
    try (ColumnVector variant = ColumnVector.fromStructs(
             VARIANT_TYPE, rows.toArray(new StructData[0]));
         CloseableArray<VariantOperationResult> got = CloseableArray.wrap(
             VariantUtils.extractTypedVariantFields(
                 variant, new String[] {"a"}, new DType[] {DType.STRING}, options));
         ColumnVector want = ColumnVector.fromStrings(expected)) {
      assertNull(got.get(0).getStatus());
      assertEquals(n, got.get(0).getStatusCount(VariantOperationStatus.SUCCESS));
      assertColumnsAreEqual(want, got.get(0).getValue());
    }
  }

  @Test
  void typedMultiFieldTypedExtractOptions() {
    VariantUtils.TypedExtractOptions defaults = VariantUtils.TypedExtractOptions.DEFAULT;
    assertNull(defaults.getAnyWidthInteger());
    assertNull(defaults.getSparkTryCast());
    assertNull(defaults.getSparkDecimalPrecisions());
    assertEquals(0, defaults.getUnknownTypeMask());
    assertFalse(defaults.withStatus());
    assertFalse(defaults.withSourceTypes());
    assertEquals(VariantUtils.SparkFloatToString.NONE, defaults.getSparkFloatToString());
    assertEquals(0, VariantUtils.SparkFloatToString.NONE.getNativeId());
    assertEquals(1, VariantUtils.SparkFloatToString.JAVA17.getNativeId());
    assertThrows(NullPointerException.class,
        () -> VariantUtils.TypedExtractOptions.builder().withSparkFloatToString(null));
    // The options keep copies of the arrays
    boolean[] tryCast = {true, false};
    int[] precisions = {0, 0};
    VariantUtils.TypedExtractOptions options = VariantUtils.TypedExtractOptions.builder()
        .withAnyWidthInteger(new boolean[] {true, false})
        .withSparkTryCast(tryCast)
        .withSparkDecimalPrecisions(precisions)
        .withUnknownTypeMask(1L << 25)
        .withStatus(true)
        .withSourceTypes(true)
        .build();
    tryCast[0] = false;
    precisions[0] = 7;
    assertArrayEquals(new boolean[] {true, false}, options.getSparkTryCast());
    assertArrayEquals(new int[] {0, 0}, options.getSparkDecimalPrecisions());
    options.getAnyWidthInteger()[0] = false;
    assertArrayEquals(new boolean[] {true, false}, options.getAnyWidthInteger());
    String[] paths = {"x", "y"};
    DType[] types = {DType.INT32, DType.STRING};
    try (ColumnVector variant = makeXyzVariantColumn()) {
      assertThrows(NullPointerException.class,
          () -> VariantUtils.extractTypedVariantFields(variant, paths, types, null));
      assertThrows(NullPointerException.class,
          () -> VariantUtils.extractTypedVariantFields(null, paths, types, options));
      // The same checks as the other overloads
      assertThrows(IllegalArgumentException.class, () -> VariantUtils.extractTypedVariantFields(
          variant, paths, types, VariantUtils.TypedExtractOptions.builder()
              .withSparkTryCast(new boolean[] {true}).build()));
      assertThrows(IllegalArgumentException.class, () -> VariantUtils.extractTypedVariantFields(
          variant, paths, types, VariantUtils.TypedExtractOptions.builder()
              .withAnyWidthInteger(new boolean[] {false, true}).build()));
      assertThrows(IllegalArgumentException.class, () -> VariantUtils.extractTypedVariantFields(
          variant, paths, types, VariantUtils.TypedExtractOptions.builder()
              .withSparkDecimalPrecisions(new int[] {5, 0}).build()));
      // The options overload gives what the positional overloads give
      try (CloseableArray<VariantOperationResult> viaOptions = CloseableArray.wrap(
               VariantUtils.extractTypedVariantFields(variant, paths, types, options));
           CloseableArray<VariantOperationResult> positional = CloseableArray.wrap(
               VariantUtils.extractTypedVariantFields(variant, paths, types,
                   new boolean[] {true, false}, new boolean[] {true, false}, new int[] {0, 0},
                   1L << 25, true, true));
           CloseableArray<VariantOperationResult> plain = CloseableArray.wrap(
               VariantUtils.extractTypedVariantFields(
                   variant, paths, types, VariantUtils.TypedExtractOptions.DEFAULT));
           CloseableArray<VariantOperationResult> plainOld = CloseableArray.wrap(
               VariantUtils.extractTypedVariantFields(variant, paths, types, null, 0, false))) {
        for (int i = 0; i < paths.length; i++) {
          assertColumnsAreEqual(positional.get(i).getValue(), viaOptions.get(i).getValue());
          assertStatusColumnsAreEqual(positional.get(i).getStatus(), viaOptions.get(i).getStatus());
          assertArrayEquals(positional.get(i).getSourceTypeCounts(),
              viaOptions.get(i).getSourceTypeCounts());
          assertColumnsAreEqual(plainOld.get(i).getValue(), plain.get(i).getValue());
          assertNull(plain.get(i).getStatus());
          assertNull(plain.get(i).getSourceTypes());
          assertArrayEquals(plainOld.get(i).getStatusCounts(), plain.get(i).getStatusCounts());
        }
      }
    }
  }

  private static long utf8Bytes(String... values) {
    long length = 0;
    for (String value : values) {
      if (value != null) {
        length += value.getBytes(StandardCharsets.UTF_8).length;
      }
    }
    return length;
  }

  /**
   * The STRING columns the typed extraction returns read their data length only when asked;
   * every size, the data, host copies and slices must still be right, and results closed without
   * reading anything must not leak.
   */
  @Test
  void typedMultiFieldStringColumnsReportSizes() {
    VariantEncoder encoder = new VariantEncoder("a", "b");
    List<StructData> rows = new ArrayList<>();
    rows.add(variant(encoder.metadata(), encoder.object(fields(
        field("a", VariantEncoder.string("x")), field("b", VariantEncoder.string("bb0"))))));
    rows.add(variant(encoder.metadata(), encoder.object(fields(
        field("a", VariantEncoder.int64(7)), field("b", VariantEncoder.string("b1"))))));
    rows.add(variant(encoder.metadata(), encoder.object(fields(
        field("a", VariantEncoder.string(""))))));
    rows.add(variant(encoder.metadata(), encoder.object(fields(
        field("a", VariantEncoder.string("été")),
        field("b", VariantEncoder.string("中"))))));
    rows.add(null);
    rows.add(variant(encoder.metadata(), encoder.object(fields(
        field("a", VariantEncoder.string("a longer string value")),
        field("b", VariantEncoder.string(""))))));
    rows.add(variant(encoder.metadata(), encoder.object(fields(
        field("a", VariantEncoder.string("z")), field("b", VariantEncoder.string("last"))))));
    String[][] expected = {
        {"x", null, "", "été", null, "a longer string value", "z"},
        {"bb0", "b1", null, "中", null, "", "last"}};
    String[] paths = {"$.a", "$.b"};
    DType[] types = {DType.STRING, DType.STRING};
    try (ColumnVector variant = ColumnVector.fromStructs(
        VARIANT_TYPE, rows.toArray(new StructData[0]))) {
      VariantOperationResult[] results =
          VariantUtils.extractTypedVariantFields(variant, paths, types, null, 0L, true);
      try {
        for (int p = 0; p < paths.length; p++) {
          String[] values = expected[p];
          ColumnVector value = results[p].getValue();
          long chars = utf8Bytes(values);
          assertEquals(chars, value.getData() == null ? 0 : value.getData().getLength());
          BaseDeviceMemoryBuffer data = value.getDeviceBufferFor(BufferType.DATA);
          assertEquals(chars, data == null ? 0 : data.getLength());
          assertEquals(4L * (values.length + 1), value.getOffsets().getLength());
          long nulls = Arrays.stream(values).filter(v -> v == null).count();
          assertEquals(nulls, value.getNullCount());
          assertEquals(values.length - nulls,
              results[p].getStatusCount(VariantOperationStatus.SUCCESS));
          StringBuilder all = new StringBuilder();
          for (String v : values) {
            if (v != null) {
              all.append(v);
            }
          }
          byte[] expectedBytes = all.toString().getBytes(StandardCharsets.UTF_8);
          byte[] actualBytes = new byte[expectedBytes.length];
          try (HostMemoryBuffer host = HostMemoryBuffer.allocate(chars)) {
            host.copyFromDeviceBuffer(value.getData());
            host.getBytes(actualBytes, 0, 0, actualBytes.length);
          }
          assertArrayEquals(expectedBytes, actualBytes);
          try (HostColumnVector host = value.copyToHost()) {
            for (int i = 0; i < values.length; i++) {
              if (values[i] == null) {
                assertTrue(host.isNull(i), paths[p] + " row " + i);
              } else {
                assertEquals(values[i], host.getJavaString(i), paths[p] + " row " + i);
              }
            }
          }
          try (ColumnVector want = ColumnVector.fromStrings(values)) {
            assertColumnsAreEqual(want, value);
          }
          ColumnVector[] parts = value.slice(1, 4, 5, 7);
          try {
            String[][] wantParts = {
                Arrays.copyOfRange(values, 1, 4), Arrays.copyOfRange(values, 5, 7)};
            for (int s = 0; s < parts.length; s++) {
              assertEquals(utf8Bytes(wantParts[s]),
                  parts[s].getData() == null ? 0 : parts[s].getData().getLength());
              try (ColumnVector want = ColumnVector.fromStrings(wantParts[s])) {
                assertColumnsAreEqual(want, parts[s]);
              }
            }
          } finally {
            for (ColumnVector part : parts) {
              part.close();
            }
          }
        }
      } finally {
        for (VariantOperationResult result : results) {
          result.close();
        }
      }
      // Closed without reading any size; the leak check covers them
      for (VariantOperationResult result :
          VariantUtils.extractTypedVariantFields(variant, paths, types, null, 0L, false)) {
        result.close();
      }
    }
  }
}
