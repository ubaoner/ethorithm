#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "ethorithm/algorithms/ga_binary.hpp"
#include "ethorithm/problems/knapsack.hpp"
#include "ethorithm/rng.hpp"
#include "support/van.hpp"

using namespace ethorithm;
using ethorithm_test::VAN_BEST;
using ethorithm_test::VAN_LIMIT;
using ethorithm_test::VAN_VALUES;
using ethorithm_test::VAN_WEIGHTS;

TEST(Knapsack, LoadAtTheLimitIsLegal) {
  for (Overweight rule : {Overweight::Worthless, Overweight::PenaltyPerUnit}) {
    EXPECT_EQ(knapsack_problem(VAN_WEIGHTS, VAN_VALUES, VAN_LIMIT, rule).evaluate(VAN_BEST), -102.0);
  }
  // One unit less room, and the same load is overweight by 1. The default penalty is 2 * 28.
  EXPECT_EQ(knapsack_problem(VAN_WEIGHTS, VAN_VALUES, 49).evaluate(VAN_BEST), 1.0);
  EXPECT_EQ(knapsack_problem(VAN_WEIGHTS, VAN_VALUES, 49, Overweight::PenaltyPerUnit).evaluate(VAN_BEST), -46.0);
  EXPECT_EQ(knapsack_problem(VAN_WEIGHTS, VAN_VALUES, 49, Overweight::PenaltyPerUnit, 200.0).evaluate(VAN_BEST), 98.0);
}

TEST(Knapsack, EmptyVanCostsPlainZero) {
  const double cost = knapsack_problem({5}, {1.0}, 4).evaluate({0});
  EXPECT_EQ(cost, 0.0);
  EXPECT_FALSE(std::signbit(cost));  // would print as -0
}

TEST(Knapsack, DefaultPenaltyKeepsOverweightLoadsWorse) {
  // The tightest case: one unit too heavy, and the most valuable parcel is the whole load.
  EXPECT_GT(knapsack_problem({2}, {10.0}, 1, Overweight::PenaltyPerUnit).evaluate({1}), 0.0);
  EXPECT_GT(knapsack_problem({2}, {0.0}, 1, Overweight::PenaltyPerUnit).evaluate({1}), 0.0);
  // 50 random vans of 10 parcels: weights 0 to 9, values 0 to 4.75 in quarters, limits 0 to 29. Try all 1024 loads.
  // Every overweight load must cost strictly more than the cheapest legal one, under both rules.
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
    for (Overweight rule : {Overweight::Worthless, Overweight::PenaltyPerUnit}) {
      const BinaryProblem p = knapsack_problem(weights, values, limit, rule);
      double cheapest_legal = std::numeric_limits<double>::infinity();
      double cheapest_overweight = std::numeric_limits<double>::infinity();
      for (unsigned load = 0; load < (1u << PARCELS); ++load) {
        BinaryProblem::Choices x(PARCELS);
        std::int64_t weight = 0;
        for (std::size_t i = 0; i < PARCELS; ++i) {
          x[i] = static_cast<std::uint8_t>((load >> i) & 1u);
          if (x[i]) weight += weights[i];
        }
        double& cheapest = weight <= limit ? cheapest_legal : cheapest_overweight;
        cheapest = std::min(cheapest, p.evaluate(x));
      }
      EXPECT_GT(cheapest_overweight, cheapest_legal) << "van " << van << ", rule " << static_cast<int>(rule);
    }
  }
}

TEST(Knapsack, LegalLoadReplacesOverweightBest) {
  // Every parcel alone is too heavy, so only the empty van is legal.
  const auto p = knapsack_problem(std::vector<std::int64_t>(12, 5), std::vector<double>(12, 1.0), 4);
  GaBinary ga;
  ga.initialize(p, {}, 1);
  EXPECT_EQ(ga.best().fitness, 1.0);
  for (int i = 0; i < 200; ++i) ga.step();
  EXPECT_EQ(ga.best().fitness, 0.0);
  EXPECT_EQ(ga.best().position, std::vector<double>(12, 0.0));
}

TEST(Knapsack, PenaltyLeadsBackToLegalLoads) {
  GaBinary ga;
  ga.initialize(knapsack_problem(VAN_WEIGHTS, VAN_VALUES, VAN_LIMIT, Overweight::PenaltyPerUnit), {}, 4);
  for (int i = 0; i < 100; ++i) ga.step();
  EXPECT_EQ(ga.best().fitness, -102.0);
}

namespace {

// The message must start with the name of the field that is wrong.
void expect_refused(const std::string& field, const std::vector<std::int64_t>& weights,
                    const std::vector<double>& values, std::int64_t limit,
                    Overweight rule = Overweight::Worthless, std::optional<double> penalty = std::nullopt) {
  try {
    knapsack_problem(weights, values, limit, rule, penalty);
    ADD_FAILURE() << "accepted bad " << field;
  } catch (const std::invalid_argument& e) {
    EXPECT_EQ(std::string(e.what()).rfind(field, 0), 0u) << e.what();
  }
}

}  // namespace

TEST(Knapsack, BadInput) {
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double huge = std::numeric_limits<double>::max();
  const std::size_t too_many = BinaryProblem::MAX_SIZE + 1;

  expect_refused("weights", {}, {}, 1);
  expect_refused("weights", std::vector<std::int64_t>(too_many, 1), std::vector<double>(too_many, 1.0), 1);
  expect_refused("values", {1, 2}, {1.0}, 1);
  expect_refused("weights", {-1}, {1.0}, 1);
  expect_refused("weights", {MAX_PARCEL_WEIGHT + 1}, {1.0}, 1);
  expect_refused("values", {1}, {-1.0}, 1);
  expect_refused("values", {1}, {nan}, 1);
  expect_refused("values", {1}, {inf}, 1);
  expect_refused("values", {1, 1}, {huge, huge}, 1);
  expect_refused("limit", {1}, {1.0}, -1);
  for (const double penalty : {0.0, -1.0, nan, inf}) {
    expect_refused("penalty", {1}, {1.0}, 1, Overweight::PenaltyPerUnit, penalty);
  }
  // Worthless has no use for a penalty, so one would be ignored silently.
  expect_refused("penalty", {1}, {1.0}, 1, Overweight::Worthless, 2.0);

  // The ends of the ranges are still accepted.
  EXPECT_NO_THROW(knapsack_problem({0, MAX_PARCEL_WEIGHT}, {0.0, huge}, 0));
}

// The most parcels of the largest weight: their sum needs far more than 32 bits and must still be exact.
TEST(Knapsack, LargestVanSumsExactly) {
  const std::vector<std::int64_t> weights(BinaryProblem::MAX_SIZE, MAX_PARCEL_WEIGHT);
  const std::vector<double> values(BinaryProblem::MAX_SIZE, 1.0);
  const std::int64_t total = static_cast<std::int64_t>(BinaryProblem::MAX_SIZE) * MAX_PARCEL_WEIGHT;
  const BinaryProblem::Choices all(BinaryProblem::MAX_SIZE, 1);
  EXPECT_EQ(knapsack_problem(weights, values, total).evaluate(all), -static_cast<double>(BinaryProblem::MAX_SIZE));
  EXPECT_EQ(knapsack_problem(weights, values, total - 1).evaluate(all), 1.0);  // one unit over
}
