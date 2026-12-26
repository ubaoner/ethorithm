#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "ethorithm/exact/knapsack_exact.hpp"
#include "ethorithm/problems/knapsack.hpp"
#include "ethorithm/rng.hpp"
#include "support/van.hpp"

using namespace ethorithm;
using ethorithm_test::VAN_BEST;
using ethorithm_test::VAN_LIMIT;
using ethorithm_test::VAN_VALUES;
using ethorithm_test::VAN_WEIGHTS;

namespace {

#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
constexpr bool kSlowBuild = true;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || \
    __has_feature(undefined_behavior_sanitizer)
constexpr bool kSlowBuild = true;
#else
constexpr bool kSlowBuild = false;
#endif
#elif !defined(NDEBUG)
constexpr bool kSlowBuild = true;
#else
constexpr bool kSlowBuild = false;
#endif

// The message must name the field that is wrong.
void expect_refused(const std::string& field, const std::vector<std::int64_t>& weights,
                    const std::vector<double>& values, std::int64_t limit) {
  try {
    exact::solve_knapsack(weights, values, limit);
    ADD_FAILURE() << "accepted bad " << field;
  } catch (const std::invalid_argument& e) {
    EXPECT_NE(std::string(e.what()).find(field), std::string::npos) << e.what();
  }
}

}  // namespace

TEST(KnapsackExact, VanUsesTheWholeLimit) {
  const auto best = exact::solve_knapsack(VAN_WEIGHTS, VAN_VALUES, VAN_LIMIT);
  EXPECT_EQ(best.picks, VAN_BEST);
  EXPECT_EQ(best.value, 102.0);
  EXPECT_EQ(best.weight, 50);
  EXPECT_TRUE(best.proven);
}

TEST(KnapsackExact, MatchesBruteForce) {
  // 50 random vans of 10 parcels: weights 0 to 9, values 0 to 4.75 in quarters, limits 0 to 29. Try all 1024 loads.
  constexpr std::size_t PARCELS = 10;
  Rng rng(7);
  for (int van = 0; van < 50; ++van) {
    std::vector<std::int64_t> weights(PARCELS);
    std::vector<double> values(PARCELS);
    for (std::size_t i = 0; i < PARCELS; ++i) {
      weights[i] = static_cast<std::int64_t>(rng.uniform_index(10));
      values[i] = 0.25 * static_cast<double>(rng.uniform_index(20));
    }
    const std::int64_t limit = static_cast<std::int64_t>(rng.uniform_index(30));
    double most = 0.0;
    for (unsigned load = 0; load < (1u << PARCELS); ++load) {
      std::int64_t weight = 0;
      double value = 0.0;
      for (std::size_t i = 0; i < PARCELS; ++i) {
        if (!((load >> i) & 1u)) continue;
        weight += weights[i];
        value += values[i];
      }
      if (weight <= limit) most = std::max(most, value);
    }
    const auto best = exact::solve_knapsack(weights, values, limit);
    EXPECT_EQ(best.value, most) << "van " << van;
    EXPECT_LE(best.weight, limit) << "van " << van;
    EXPECT_EQ(knapsack_problem(weights, values, limit).evaluate(best.picks), 0.0 - best.value) << "van " << van;
  }
}

TEST(KnapsackExact, NothingFits) {
  const auto best = exact::solve_knapsack({5, 6}, {1.0, 2.0}, 4);
  EXPECT_EQ(best.picks, (std::vector<std::uint8_t>{0, 0}));
  EXPECT_EQ(best.value, 0.0);
  EXPECT_EQ(best.weight, 0);
  EXPECT_TRUE(best.proven);
}

TEST(KnapsackExact, EverythingFits) {
  // A huge limit must neither throw nor allocate: only the parcels' total weight is worked through.
  const auto best = exact::solve_knapsack(VAN_WEIGHTS, VAN_VALUES, std::numeric_limits<std::int64_t>::max());
  EXPECT_EQ(best.picks, std::vector<std::uint8_t>(12, 1));
  EXPECT_EQ(best.value, 197.0);
  EXPECT_EQ(best.weight, 102);
}

TEST(KnapsackExact, Limits) {
  const auto most = exact::solve_knapsack(std::vector<std::int64_t>(exact::MAX_EXACT_ITEMS, 1),
                                          std::vector<double>(exact::MAX_EXACT_ITEMS, 1.0), 64);
  EXPECT_EQ(most.picks, std::vector<std::uint8_t>(exact::MAX_EXACT_ITEMS, 1));
  expect_refused("weights", std::vector<std::int64_t>(exact::MAX_EXACT_ITEMS + 1, 1),
                 std::vector<double>(exact::MAX_EXACT_ITEMS + 1, 1.0), 64);

  const std::vector<std::int64_t> heavy(2, exact::MAX_EXACT_LIMIT);
  EXPECT_EQ(exact::solve_knapsack(heavy, {1.0, 2.0}, exact::MAX_EXACT_LIMIT).value, 2.0);
  expect_refused("limit", heavy, {1.0, 2.0}, exact::MAX_EXACT_LIMIT + 1);

  // What knapsack_problem refuses is refused here too.
  expect_refused("weights", {}, {}, 1);
  expect_refused("values", {1, 2}, {1.0}, 1);
  expect_refused("weights", {-1}, {1.0}, 1);
  expect_refused("weights", {MAX_PARCEL_WEIGHT + 1}, {1.0}, 1);
  expect_refused("values", {1}, {-1.0}, 1);
  expect_refused("values", {1}, {std::numeric_limits<double>::quiet_NaN()}, 1);
  expect_refused("values", {1}, {std::numeric_limits<double>::infinity()}, 1);
  expect_refused("values", {1, 1}, {std::numeric_limits<double>::max(), std::numeric_limits<double>::max()}, 1);
  expect_refused("limit", {1}, {1.0}, -1);
}

TEST(KnapsackExact, LargestVanFinishesQuickly) {
  // Always solve the largest van; only the timing bound needs an optimized build.
  Rng rng(1);
  std::vector<std::int64_t> weights(exact::MAX_EXACT_ITEMS);
  std::vector<double> values(exact::MAX_EXACT_ITEMS);
  for (std::size_t i = 0; i < weights.size(); ++i) {
    weights[i] = 10000 + static_cast<std::int64_t>(rng.uniform_index(50000));
    values[i] = 1.0 + static_cast<double>(rng.uniform_index(1000));
  }
  const auto t0 = std::chrono::steady_clock::now();
  const auto best = exact::solve_knapsack(weights, values, exact::MAX_EXACT_LIMIT);
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (!kSlowBuild) {
    EXPECT_LT(secs, 3.0);
  }
  EXPECT_LE(best.weight, exact::MAX_EXACT_LIMIT);
  EXPECT_EQ(knapsack_problem(weights, values, exact::MAX_EXACT_LIMIT).evaluate(best.picks), 0.0 - best.value);
  RecordProperty("largest_van_seconds", std::to_string(secs));
  std::cout << "largest van solve time: " << secs << " s\n";
}
