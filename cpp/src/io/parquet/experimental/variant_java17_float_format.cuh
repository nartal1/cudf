/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

/**
 * @file
 * @brief The text of a `double` or `float` exactly as Java 17's `Double.toString` and
 * `Float.toString` give it, for Spark's cast of DOUBLE and FLOAT values to STRING.
 *
 * Java 17 (and every release up to 18) converts a binary floating-point value to decimal digits
 * with `jdk.internal.math.FloatingDecimal.BinaryToASCIIBuffer.dtoa`, which does not always give the
 * shortest digits that round-trip (Java 19 replaced it, JDK-4511638): for example
 * `1.23456789012345664E17`, `1.23456792E8f` and `4.9E-324`. This file reproduces that algorithm
 * step for step, including its choice between 32-bit, 64-bit and arbitrary-precision arithmetic
 * (whose comparisons differ slightly and whose 32 and 64-bit forms wrap around as Java's `int` and
 * `long` do), and its formatting (`BinaryToASCIIBuffer.getChars`): plain notation for
 * 10^-3 <= |v| < 10^7, else `d.dddE[-]n`, at least one digit after the point, `-0.0`, `NaN`,
 * `Infinity` and `-Infinity`. A `float` is converted on its own 24-bit significand, which is why
 * `Float.toString(f)` differs from `Double.toString((double) f)`.
 *
 * The arbitrary-precision quantities of the algorithm are exact integers, so they are computed here
 * with fixed-size multiword integers of 4, 8, 16 or 26 32-bit words, the fewest that hold the
 * value's integers (26 hold those of every `double`).
 */

#include <cuda/std/bit>
#include <cuda/std/cstdint>
#include <cuda/std/type_traits>

namespace cudf::io::parquet::experimental::java17 {

// The longest text: a sign, 17 digits, the point, `E-` and three exponent digits
constexpr int max_text_length = 26;

__device__ constexpr int imax(int a, int b) { return a > b ? a : b; }
__device__ constexpr int imin(int a, int b) { return a < b ? a : b; }

// Layout of a `double` as FloatingDecimal sees it: 52 stored significand bits and the hidden bit
constexpr int exp_shift         = 52;
constexpr uint64_t fract_hob    = uint64_t{1} << exp_shift;
constexpr uint64_t signif_mask  = fract_hob - 1;
constexpr int double_exp_bias   = 1023;
constexpr int float_exp_shift   = 23;
constexpr int float_exp_bias    = 127;
constexpr int max_small_bin_exp = 62;
constexpr int min_small_bin_exp = -(63 / 3);
constexpr int num_long_5_pow    = 27;  // 5^0 .. 5^26 fit in a `long`
constexpr int num_insignificant = 64;

// 5^0 .. 5^26 (`FDBigInteger.LONG_5_POW`; its first 14 entries are `SMALL_5_POW`). Tables live in
// constant memory: a table local to a function would be built on the stack at every call
__constant__ uint64_t long_5_pow[num_long_5_pow] = {1ULL,
                                                    5ULL,
                                                    25ULL,
                                                    125ULL,
                                                    625ULL,
                                                    3125ULL,
                                                    15625ULL,
                                                    78125ULL,
                                                    390625ULL,
                                                    1953125ULL,
                                                    9765625ULL,
                                                    48828125ULL,
                                                    244140625ULL,
                                                    1220703125ULL,
                                                    6103515625ULL,
                                                    30517578125ULL,
                                                    152587890625ULL,
                                                    762939453125ULL,
                                                    3814697265625ULL,
                                                    19073486328125ULL,
                                                    95367431640625ULL,
                                                    476837158203125ULL,
                                                    2384185791015625ULL,
                                                    11920928955078125ULL,
                                                    59604644775390625ULL,
                                                    298023223876953125ULL,
                                                    1490116119384765625ULL};

// FloatingDecimal's estimate of the bits of 5^i (`N_5_BITS`)
__constant__ uint8_t n_5_bits[num_long_5_pow] = {0,  3,  5,  7,  10, 12, 14, 17, 19,
                                                 21, 24, 26, 28, 31, 33, 35, 38, 40,
                                                 42, 45, 47, 49, 52, 54, 56, 59, 61};

// The number of decimal digits of 2^i minus one, as FloatingDecimal tabulates it
// (`insignificantDigitsNumber`)
__constant__ uint8_t insignificant_digits_number[num_insignificant] = {
  0,  0,  0,  0,  1,  1,  1,  2,  2,  2,  3,  3,  3,  3,  4,  4,  4,  5,  5,  5,  6,  6,
  6,  6,  7,  7,  7,  8,  8,  8,  9,  9,  9,  9,  10, 10, 10, 11, 11, 11, 12, 12, 12, 12,
  13, 13, 13, 14, 14, 14, 15, 15, 15, 15, 16, 16, 16, 17, 17, 17, 18, 18, 18, 19};

// 10^0 .. 10^19
__constant__ uint64_t pow10_table[20] = {1ULL,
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

/**
 * @brief The decimal form FloatingDecimal produces for a finite value: the digits (as an integer
 * of exactly `count` digits, leading zeros included) and the exponent `exponent` such that the
 * value is `0.d1d2...dcount * 10^exponent` (FloatingDecimal's `decExponent`)
 */
struct decimal_form {
  uint64_t digits;
  int count;
  int exponent;
};

// The kinds of value that are printed without digits
enum class special : uint8_t { NONE, NAN_VALUE, POSITIVE_INFINITY, NEGATIVE_INFINITY };

/**
 * @brief Java's `int` or `long` arithmetic, which wraps around on overflow and uses only the low
 * 5 or 6 bits of a shift count; the 32-bit and 64-bit paths of `dtoa` rely on both
 */
template <typename T>
struct java_integer {
  using U                   = cuda::std::make_unsigned_t<T>;
  static constexpr int bits = sizeof(T) * 8;
  __device__ static T mul(T a, T b)
  {
    return static_cast<T>(static_cast<U>(a) * static_cast<U>(b));
  }
  __device__ static T add(T a, T b)
  {
    return static_cast<T>(static_cast<U>(a) + static_cast<U>(b));
  }
  __device__ static T sub(T a, T b)
  {
    return static_cast<T>(static_cast<U>(a) - static_cast<U>(b));
  }
  __device__ static T shl(T a, int n)
  {
    return static_cast<T>(static_cast<U>(a) << (n & (bits - 1)));
  }
};

/**
 * @brief Adds one to the last digit, carrying (`BinaryToASCIIBuffer.roundup`). When every digit is
 * 9 the digits become 1 followed by zeros, as many as before, and the exponent grows by one.
 */
__device__ inline void round_up(decimal_form& form)
{
  ++form.digits;
  if (form.digits == pow10_table[form.count]) {
    form.digits = pow10_table[form.count - 1];
    ++form.exponent;
  }
}

/**
 * @brief The digits of an integer value whose low `insignificant` decimal digits are rounded away
 * (`BinaryToASCIIBuffer.developLongDigits`, with a decimal exponent of 0 to start from); trailing
 * zeros are dropped
 */
__device__ inline decimal_form develop_long_digits(uint64_t value, int insignificant)
{
  int exponent = 0;
  if (insignificant != 0) {
    // At most 10^11 here: `insignificant` comes from a binary exponent of at most 62
    auto const pow10   = long_5_pow[insignificant] << insignificant;
    auto const residue = value % pow10;
    value /= pow10;
    exponent += insignificant;
    if (residue >= (pow10 >> 1)) { ++value; }
  }
  while (value % 10 == 0) {
    value /= 10;
    ++exponent;
  }
  int count = 1;
  while (count < 20 && value >= pow10_table[count]) {
    ++count;
  }
  return {value, count, exponent + count};
}

/**
 * @brief FloatingDecimal's estimate of `floor(log10(v))` (`estimateDecExp`), evaluated with the
 * same double-precision operations in the same order and without fused multiply-adds
 */
__device__ inline int estimate_dec_exp(uint64_t fract_bits, int bin_exp)
{
  auto const d2 = __longlong_as_double(
    static_cast<long long>((uint64_t{double_exp_bias} << exp_shift) | (fract_bits & signif_mask)));
  auto const d = __dadd_rn(__dadd_rn(__dmul_rn(__dsub_rn(d2, 1.5), 0.289529654), 0.176091259),
                           __dmul_rn(static_cast<double>(bin_exp), 0.301029995663981));
  // `estimateDecExp`'s bit manipulation computes the floor; |d| is far below 2^52
  return static_cast<int>(floor(d));
}

/**
 * @brief An unsigned integer of `Words` 32-bit words (least significant first), with the
 * operations FloatingDecimal's `FDBigInteger` performs on the digit generation's values
 */
template <int Words>
struct big_uint {
  // The loops over a wider integer are not unrolled: its words then live in local memory rather
  // than in registers, which would cost every row of the kernel much of its occupancy
  static constexpr bool unrolled = Words <= 8;
  uint32_t w[Words];

  __device__ void set_pow52(uint64_t factor, int p5, int p2)
  {
    // factor * 5^p5, multiplying by at most 5^13 (32 bits) at a time
    w[0] = static_cast<uint32_t>(factor);
    w[1] = static_cast<uint32_t>(factor >> 32);
#pragma unroll(unrolled ? Words : 1)
    for (int i = 2; i < Words; ++i) {
      w[i] = 0;
    }
    while (p5 > 0) {
      int const step = p5 < 13 ? p5 : 13;
      mul_small(static_cast<uint32_t>(long_5_pow[step]));
      p5 -= step;
    }
    shift_left(p2);
  }

  __device__ void mul_small(uint32_t m)
  {
    uint64_t carry = 0;
#pragma unroll(unrolled ? Words : 1)
    for (int i = 0; i < Words; ++i) {
      auto const p = static_cast<uint64_t>(w[i]) * m + carry;
      w[i]         = static_cast<uint32_t>(p);
      carry        = p >> 32;
    }
  }

  __device__ void shift_left(int n)
  {
    int const words = n / 32;
    int const bits  = n % 32;
    if (words > 0) {
      for (int i = Words - 1; i >= 0; --i) {
        w[i] = i >= words ? w[i - words] : 0;
      }
    }
    if (bits > 0) {
#pragma unroll(unrolled ? Words : 1)
      for (int i = Words - 1; i > 0; --i) {
        w[i] = (w[i] << bits) | (w[i - 1] >> (32 - bits));
      }
      w[0] <<= bits;
    }
  }

  // The number of bits up to the highest set bit
  __device__ int bit_length() const
  {
    for (int i = Words - 1; i >= 0; --i) {
      if (w[i] != 0) { return i * 32 + 32 - cuda::std::countl_zero(w[i]); }
    }
    return 0;
  }

  // -1, 0 or 1 as `*this` is below, equal to or above `o`
  __device__ int compare(big_uint const& o) const
  {
    for (int i = Words - 1; i >= 0; --i) {
      if (w[i] != o.w[i]) { return w[i] < o.w[i] ? -1 : 1; }
    }
    return 0;
  }

  // -1, 0 or 1 as `a + b` is below, equal to or above `*this`
  __device__ int compare_sum(big_uint const& a, big_uint const& b) const
  {
    // The sum's words are formed from the bottom; the comparison is decided by the highest word
    // that differs
    int result     = 0;
    uint64_t carry = 0;
#pragma unroll(unrolled ? Words : 1)
    for (int i = 0; i < Words; ++i) {
      auto const s    = static_cast<uint64_t>(a.w[i]) + b.w[i] + carry;
      auto const word = static_cast<uint32_t>(s);
      carry           = s >> 32;
      if (word != w[i]) { result = word < w[i] ? -1 : 1; }
    }
    return carry != 0 ? 1 : result;
  }

  // The 32 bits of `*this` from bit `shift` up
  __device__ uint32_t window(int shift) const
  {
    int const word = shift / 32;
    int const bit  = shift % 32;
    auto const lo  = word < Words ? w[word] : 0u;
    auto const hi  = word + 1 < Words ? w[word + 1] : 0u;
    return bit == 0 ? lo : (lo >> bit) | (hi << (32 - bit));
  }

  /**
   * @brief `q = *this / s` and `*this = 10 * (*this % s)`, for a quotient below 10
   * (`FDBigInteger.quoRemIteration`). As there, the quotient is first estimated from the top 28
   * bits of `s` (from bit `s_shift` up) and the same bits of `*this`, which never underestimates
   * it, and then corrected downward.
   */
  __device__ int quo_rem_10(big_uint const& s, int s_shift)
  {
    uint32_t q = window(s_shift) / s.window(s_shift);
    if (q != 0) {
      // *this -= q * s
      uint64_t carry  = 0;
      uint32_t borrow = 0;
#pragma unroll(unrolled ? Words : 1)
      for (int i = 0; i < Words; ++i) {
        auto const p    = static_cast<uint64_t>(s.w[i]) * q + carry;
        carry           = p >> 32;
        auto const sub  = static_cast<uint64_t>(static_cast<uint32_t>(p)) + borrow;
        auto const diff = static_cast<uint64_t>(w[i]) - sub;
        w[i]            = static_cast<uint32_t>(diff);
        borrow          = static_cast<uint32_t>(diff >> 63);
      }
      // The difference went below zero: add `s` back until that carries out
      if (borrow != 0 || carry != 0) {
        bool carried = false;
        while (!carried) {
          uint64_t sum = 0;
#pragma unroll(unrolled ? Words : 1)
          for (int i = 0; i < Words; ++i) {
            sum += static_cast<uint64_t>(w[i]) + s.w[i];
            w[i] = static_cast<uint32_t>(sum);
            sum >>= 32;
          }
          carried = sum != 0;
          --q;
        }
      }
    }
    mul_small(10);
    return static_cast<int>(q);
  }
};

/**
 * @brief The arbitrary-precision digit generation of `dtoa`, on `Words`-word integers: with
 * `B = fract * 5^b5 * 2^b2`, `S = 5^s5 * 2^s2` and `M = 5^b5 * 2^m2`, each digit is
 * `B / S`, then `B = 10 * (B % S)` and `M = 10 * M`; it stops once `B < M` (low) or
 * `B + M >= 10 * S` (high)
 */
template <int Words>
__device__ decimal_form big_digits(uint64_t fract,
                                   int b5,
                                   int b2,
                                   int s5,
                                   int s2,
                                   int m2,
                                   int& dec_exp,
                                   bool& high,
                                   bool& low,
                                   int& low_digit_difference)
{
  big_uint<Words> b, s, m, ten_s;
  s.set_pow52(1, s5, s2);
  b.set_pow52(fract, b5, b2);
  m.set_pow52(1, b5 + 1, m2 + 1);
  ten_s.set_pow52(1, s5 + 1, s2 + 1);
  // The quotient estimate uses the top 28 bits of S (all of them when it is smaller)
  int const s_shift = imax(0, s.bit_length() - 28);

  decimal_form form{0, 0, 0};
  int q = b.quo_rem_10(s, s_shift);
  low   = b.compare(m) < 0;
  high  = ten_s.compare_sum(b, m) >= 0;
  if (q == 0 && !high) {
    --dec_exp;
  } else {
    form.digits = static_cast<uint64_t>(q);
    form.count  = 1;
  }
  // Java prints a digit after the point in E notation, so that form needs two digits
  if (dec_exp < -3 || dec_exp >= 8) { high = low = false; }
  while (!low && !high) {
    q = b.quo_rem_10(s, s_shift);
    m.mul_small(10);
    low         = b.compare(m) < 0;
    high        = ten_s.compare_sum(b, m) >= 0;
    form.digits = form.digits * 10 + static_cast<uint64_t>(q);
    ++form.count;
  }
  low_digit_difference = 0;
  if (high && low) {
    b.shift_left(1);
    low_digit_difference = b.compare(ten_s);
  }
  return form;
}

/**
 * @brief The 32-bit (`int`) or 64-bit (`long`) digit generation of `dtoa`, with Java's wrapping
 * arithmetic
 */
template <typename T>
__device__ decimal_form small_digits(uint64_t fract,
                                     int b5,
                                     int b2,
                                     int s5,
                                     int s2,
                                     int m5,
                                     int m2,
                                     int& dec_exp,
                                     bool& high,
                                     bool& low,
                                     int64_t& low_digit_difference)
{
  using J      = java_integer<T>;
  T b          = J::shl(J::mul(static_cast<T>(fract), static_cast<T>(long_5_pow[b5])), b2);
  T const s    = J::shl(static_cast<T>(long_5_pow[s5]), s2);
  T m          = J::shl(static_cast<T>(long_5_pow[m5]), m2);
  T const tens = J::mul(s, 10);

  decimal_form form{0, 0, 0};
  T q  = b / s;
  b    = J::mul(10, b % s);
  m    = J::mul(m, 10);
  low  = b < m;
  high = J::add(b, m) > tens;
  if (q == 0 && !high) {
    --dec_exp;
  } else {
    form.digits = static_cast<uint64_t>(q);
    form.count  = 1;
  }
  if (dec_exp < -3 || dec_exp >= 8) { high = low = false; }
  while (!low && !high) {
    q = b / s;
    b = J::mul(10, b % s);
    m = J::mul(m, 10);
    if (m > 0) {
      low  = b < m;
      high = J::add(b, m) > tens;
    } else {
      // Java's overflow guard: m has wrapped around
      low  = true;
      high = true;
    }
    form.digits = form.digits * 10 + static_cast<uint64_t>(q);
    ++form.count;
  }
  low_digit_difference = static_cast<int64_t>(J::sub(J::shl(b, 1), tens));
  return form;
}

/**
 * @brief `BinaryToASCIIBuffer.dtoa` for a finite nonzero value: `bin_exp` is the unbiased binary
 * exponent, `fract_bits` the significand with its leading one at bit 52, and
 * `significant_bits` the number of significant bits of the type (53, 24, or fewer for a subnormal)
 */
__device__ inline decimal_form dtoa(int bin_exp, uint64_t fract_bits, int significant_bits)
{
  int const tail_zeros  = cuda::std::countr_zero(fract_bits);
  int const fract_count = exp_shift + 1 - tail_zeros;  // nFractBits
  int const tiny_bits   = imax(0, fract_count - bin_exp - 1);
  if (bin_exp <= max_small_bin_exp && bin_exp >= min_small_bin_exp) {
    // An integer whose digits fit in 64 bits
    if (tiny_bits < num_long_5_pow && fract_count + n_5_bits[tiny_bits] < 64 && tiny_bits == 0) {
      int const insignificant = bin_exp > significant_bits
                                  ? (bin_exp - significant_bits - 1 > 1 &&
                                         bin_exp - significant_bits - 1 < num_insignificant
                                       ? insignificant_digits_number[bin_exp - significant_bits - 1]
                                       : 0)
                                  : 0;
      auto const value        = bin_exp >= exp_shift ? fract_bits << (bin_exp - exp_shift)
                                                     : fract_bits >> (exp_shift - bin_exp);
      return develop_long_digits(value, insignificant);
    }
  }
  int dec_exp  = estimate_dec_exp(fract_bits, bin_exp);
  int const b5 = imax(0, -dec_exp);
  int b2       = b5 + tiny_bits + bin_exp;
  int const s5 = imax(0, dec_exp);
  int s2       = s5 + tiny_bits;
  int const m5 = b5;
  int m2       = b2 - significant_bits;

  auto const fract = fract_bits >> tail_zeros;
  b2 -= fract_count - 1;
  int const common = imin(b2, s2);
  b2 -= common;
  s2 -= common;
  m2 -= common;
  // The next smaller value is half as far away below a power of two
  if (fract_count == 1) { --m2; }
  if (m2 < 0) {
    b2 -= m2;
    s2 -= m2;
    m2 = 0;
  }

  int const b_bits     = fract_count + b2 + (b5 < num_long_5_pow ? n_5_bits[b5] : b5 * 3);
  int const ten_s_bits = s2 + 1 + (s5 + 1 < num_long_5_pow ? n_5_bits[s5 + 1] : (s5 + 1) * 3);

  bool high = false;
  bool low  = false;
  decimal_form form;
  int64_t low_digit_difference = 0;
  if (b_bits < 64 && ten_s_bits < 64) {
    if (b_bits < 32 && ten_s_bits < 32) {
      form = small_digits<int32_t>(
        fract, b5, b2, s5, s2, m5, m2, dec_exp, high, low, low_digit_difference);
    } else {
      form = small_digits<int64_t>(
        fract, b5, b2, s5, s2, m5, m2, dec_exp, high, low, low_digit_difference);
    }
  } else {
    // The integers are sized from the bits of B and 10 * S at the start: B stays below 10 * S,
    // q * S below 32 * S, and M below 100 times the larger of them, so 16 more bits suffice
    // (5^k has at most floor(k * 2378 / 1024) + 1 bits, as 2378 / 1024 > log2(5))
    auto const pow5_bits = [](int k) { return ((k * 2378) >> 10) + 1; };
    int const bits       = imax(fract_count + b2 + pow5_bits(b5), s2 + 1 + pow5_bits(s5 + 1)) + 16;
    int difference       = 0;
    if (bits <= 4 * 32) {
      form = big_digits<4>(fract, b5, b2, s5, s2, m2, dec_exp, high, low, difference);
    } else if (bits <= 8 * 32) {
      form = big_digits<8>(fract, b5, b2, s5, s2, m2, dec_exp, high, low, difference);
    } else if (bits <= 16 * 32) {
      form = big_digits<16>(fract, b5, b2, s5, s2, m2, dec_exp, high, low, difference);
    } else {
      // Every double needs at most about 780 bits
      form = big_digits<26>(fract, b5, b2, s5, s2, m2, dec_exp, high, low, difference);
    }
    low_digit_difference = difference;
  }
  form.exponent = dec_exp + 1;
  // The last digit is rounded by the stopping condition
  if (high) {
    if (low) {
      if (low_digit_difference == 0) {
        // A tie goes to the even digit
        if ((form.digits & 1) != 0) { round_up(form); }
      } else if (low_digit_difference > 0) {
        round_up(form);
      }
    } else {
      round_up(form);
    }
  }
  return form;
}

/**
 * @brief Writes `form` as `BinaryToASCIIBuffer.getChars` does, or only measures it when `out` is
 * null; returns the length
 */
__device__ inline int format_decimal_form(bool negative, decimal_form const& form, char* out)
{
  int const count    = form.count;
  int const exponent = form.exponent;
  // The i-th digit (0-based) of the `count` digits
  auto const digit = [&](int i) {
    return static_cast<char>('0' + (form.digits / pow10_table[count - 1 - i]) % 10);
  };
  int length = negative ? 1 : 0;
  if (exponent > 0 && exponent < 8) {
    int const integer_digits = imin(count, exponent);
    if (integer_digits < exponent) {
      length += exponent + 2;
    } else {
      length += integer_digits + 1 + (integer_digits < count ? count - integer_digits : 1);
    }
    if (out == nullptr) { return length; }
    char* p = out;
    if (negative) { *p++ = '-'; }
    for (int i = 0; i < integer_digits; ++i) {
      *p++ = digit(i);
    }
    if (integer_digits < exponent) {
      for (int i = integer_digits; i < exponent; ++i) {
        *p++ = '0';
      }
      *p++ = '.';
      *p++ = '0';
    } else {
      *p++ = '.';
      if (integer_digits < count) {
        for (int i = integer_digits; i < count; ++i) {
          *p++ = digit(i);
        }
      } else {
        *p++ = '0';
      }
    }
    return length;
  }
  if (exponent <= 0 && exponent > -3) {
    length += 2 - exponent + count;
    if (out == nullptr) { return length; }
    char* p = out;
    if (negative) { *p++ = '-'; }
    *p++ = '0';
    *p++ = '.';
    for (int i = 0; i < -exponent; ++i) {
      *p++ = '0';
    }
    for (int i = 0; i < count; ++i) {
      *p++ = digit(i);
    }
    return length;
  }
  int const e         = exponent <= 0 ? -exponent + 1 : exponent - 1;
  int const exp_chars = (exponent <= 0 ? 1 : 0) + (e <= 9 ? 1 : (e <= 99 ? 2 : 3));
  length += 2 + (count > 1 ? count - 1 : 1) + 1 + exp_chars;
  if (out == nullptr) { return length; }
  char* p = out;
  if (negative) { *p++ = '-'; }
  *p++ = digit(0);
  *p++ = '.';
  if (count > 1) {
    for (int i = 1; i < count; ++i) {
      *p++ = digit(i);
    }
  } else {
    *p++ = '0';
  }
  *p++ = 'E';
  if (exponent <= 0) { *p++ = '-'; }
  if (e > 99) { *p++ = static_cast<char>('0' + e / 100); }
  if (e > 9) { *p++ = static_cast<char>('0' + (e / 10) % 10); }
  *p++ = static_cast<char>('0' + e % 10);
  return length;
}

// Writes the text of a value without digits, or measures it when `out` is null
__device__ inline int format_special(special kind, char* out)
{
  char const* text = kind == special::NAN_VALUE           ? "NaN"
                     : kind == special::POSITIVE_INFINITY ? "Infinity"
                                                          : "-Infinity";
  int const length = kind == special::NAN_VALUE ? 3 : (kind == special::POSITIVE_INFINITY ? 8 : 9);
  if (out != nullptr) {
    for (int i = 0; i < length; ++i) {
      out[i] = text[i];
    }
  }
  return length;
}

/**
 * @brief `Double.toString(value)` of Java 17: writes the text to `out` unless it is null, and
 * returns its length (at most `max_text_length`)
 */
__device__ inline int double_to_string(double value, char* out)
{
  auto const bits     = static_cast<uint64_t>(__double_as_longlong(value));
  bool const negative = (bits >> 63) != 0;
  auto fract_bits     = bits & signif_mask;
  int bin_exp         = static_cast<int>((bits >> exp_shift) & 0x7ff);
  if (bin_exp == 0x7ff) {
    return format_special(fract_bits != 0 ? special::NAN_VALUE
                          : negative      ? special::NEGATIVE_INFINITY
                                          : special::POSITIVE_INFINITY,
                          out);
  }
  int significant_bits = 0;
  if (bin_exp == 0) {
    // Zero prints one digit, 0, with exponent 0; a subnormal is normalized
    if (fract_bits == 0) { return format_decimal_form(negative, {0, 1, 0}, out); }
    int const leading_zeros = cuda::std::countl_zero(fract_bits);
    int const shift         = leading_zeros - (63 - exp_shift);
    fract_bits <<= shift;
    bin_exp          = 1 - shift;
    significant_bits = 64 - leading_zeros;
  } else {
    fract_bits |= fract_hob;
    significant_bits = exp_shift + 1;
  }
  bin_exp -= double_exp_bias;
  return format_decimal_form(negative, dtoa(bin_exp, fract_bits, significant_bits), out);
}

/**
 * @brief `Float.toString(value)` of Java 17: writes the text to `out` unless it is null, and
 * returns its length (at most `max_text_length`)
 */
__device__ inline int float_to_string(float value, char* out)
{
  auto const bits     = static_cast<uint32_t>(__float_as_int(value));
  bool const negative = (bits >> 31) != 0;
  auto fract_bits     = bits & ((uint32_t{1} << float_exp_shift) - 1);
  int bin_exp         = static_cast<int>((bits >> float_exp_shift) & 0xff);
  if (bin_exp == 0xff) {
    return format_special(fract_bits != 0 ? special::NAN_VALUE
                          : negative      ? special::NEGATIVE_INFINITY
                                          : special::POSITIVE_INFINITY,
                          out);
  }
  int significant_bits = 0;
  if (bin_exp == 0) {
    if (fract_bits == 0) { return format_decimal_form(negative, {0, 1, 0}, out); }
    int const leading_zeros = cuda::std::countl_zero(fract_bits);
    int const shift         = leading_zeros - (31 - float_exp_shift);
    fract_bits <<= shift;
    bin_exp          = 1 - shift;
    significant_bits = 32 - leading_zeros;
  } else {
    fract_bits |= uint32_t{1} << float_exp_shift;
    significant_bits = float_exp_shift + 1;
  }
  bin_exp -= float_exp_bias;
  return format_decimal_form(
    negative,
    dtoa(bin_exp,
         static_cast<uint64_t>(fract_bits) << (exp_shift - float_exp_shift),
         significant_bits),
    out);
}

}  // namespace cudf::io::parquet::experimental::java17
