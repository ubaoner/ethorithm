#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>

#include "ethorithm/rng.hpp"

namespace {

// Reference splitmix64 and xoshiro256** (public domain, https://prng.di.unimi.it/).
std::uint64_t reference_splitmix64(std::uint64_t& x) {
  std::uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

std::uint64_t reference_rotl(std::uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

class ReferenceXoshiro {
 public:
  explicit ReferenceXoshiro(std::uint64_t seed) {
    for (auto& word : s_) word = reference_splitmix64(seed);
  }
  std::uint64_t next() {
    const std::uint64_t result = reference_rotl(s_[1] * 5, 7) * 9;
    const std::uint64_t t = s_[1] << 17;
    s_[2] ^= s_[0];
    s_[3] ^= s_[1];
    s_[1] ^= s_[2];
    s_[0] ^= s_[3];
    s_[2] ^= t;
    s_[3] = reference_rotl(s_[3], 45);
    return result;
  }

 private:
  std::array<std::uint64_t, 4> s_{};
};

}  // namespace

TEST(Rng, MatchesReferenceXoshiro) {
  ethorithm::Rng rng(42);
  ReferenceXoshiro ref(42);
  for (int i = 0; i < 1000; ++i) ASSERT_EQ(rng.next_u64(), ref.next());
}

TEST(Rng, SameSeedSameSequence) {
  ethorithm::Rng a(7), b(7);
  for (int i = 0; i < 100; ++i) ASSERT_EQ(a.uniform(), b.uniform());
}

TEST(Rng, DifferentSeedsDiffer) {
  ethorithm::Rng a(1), b(2);
  EXPECT_NE(a.next_u64(), b.next_u64());
}

TEST(Rng, UniformInRangeAndMean) {
  ethorithm::Rng rng(123);
  double sum = 0.0;
  for (int i = 0; i < 100000; ++i) {
    const double u = rng.uniform();
    ASSERT_GE(u, 0.0);
    ASSERT_LT(u, 1.0);
    sum += u;
  }
  EXPECT_NEAR(sum / 100000.0, 0.5, 0.01);
}

TEST(Rng, UniformRangeBounds) {
  ethorithm::Rng rng(5);
  for (int i = 0; i < 10000; ++i) {
    const double u = rng.uniform(-2.0, 3.0);
    ASSERT_GE(u, -2.0);
    ASSERT_LT(u, 3.0);
  }
}

TEST(Rng, UniformIndexCoversRange) {
  ethorithm::Rng rng(99);
  std::array<int, 7> counts{};
  for (int i = 0; i < 70000; ++i) {
    const std::size_t k = rng.uniform_index(7);
    ASSERT_LT(k, 7u);
    ++counts[k];
  }
  for (int c : counts) EXPECT_NEAR(c, 10000, 500);
}

TEST(Rng, UniformIndexZeroThrows) {
  EXPECT_THROW(ethorithm::Rng(1).uniform_index(0), std::invalid_argument);
}

TEST(Rng, NormalMoments) {
  ethorithm::Rng rng(2024);
  const int n = 100000;
  double sum = 0.0, sum_sq = 0.0;
  for (int i = 0; i < n; ++i) {
    const double x = rng.normal();
    sum += x;
    sum_sq += x * x;
  }
  const double mean = sum / n;
  const double stddev = std::sqrt(sum_sq / n - mean * mean);
  EXPECT_NEAR(mean, 0.0, 0.02);
  EXPECT_NEAR(stddev, 1.0, 0.02);
}

TEST(Rng, KnownAnswerVectors) {
  std::uint64_t sm_state = 0;
  EXPECT_EQ(ethorithm::detail::splitmix64(sm_state), 0xe220a8397b1dcdafULL);

  std::array<std::uint64_t, 4> s{1, 2, 3, 4};
  EXPECT_EQ(ethorithm::detail::xoshiro256ss_next(s), 11520ULL);

  ethorithm::Rng rng(42);
  EXPECT_EQ(rng.next_u64(), 0x15780b2e0c2ec716ULL);
}
