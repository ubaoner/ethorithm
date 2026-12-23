#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "ethorithm/algorithms/aco.hpp"
#include "ethorithm/algorithms/mmas.hpp"
#include "ethorithm/problems/tsp.hpp"

using namespace ethorithm;

namespace {
constexpr double PI = 3.14159265358979323846;

struct Limits {
  double min;
  double max;
};

// The trail limits the library should derive from a tour of length `length`.
Limits limits_for(double length, std::size_t n, double evaporation = 0.1) {
  const double r = std::pow(0.05, 1.0 / static_cast<double>(n));
  const double hi = 1.0 / (evaporation * std::max(length, 1e-9));
  return {std::min(hi, hi * (1.0 - r) / ((static_cast<double>(n) / 2.0 - 1.0) * r)), hi};
}

// Replays one round's evaporation, deposit and clamp, given the tour that lays trail, in the library's order of
// operations, so the result can be compared bit for bit.
std::vector<double> replay_pheromone(std::vector<double> pheromone, const std::vector<double>& tour, double length,
                                     const std::vector<double>& limits, bool both_directions,
                                     double evaporation = 0.1) {
  const std::size_t n = tour.size();
  for (double& t : pheromone) t *= 1.0 - evaporation;
  const double amount = 1.0 / std::max(length, 1e-9);
  for (std::size_t k = 0; k < n; ++k) {
    const auto i = static_cast<std::size_t>(tour[k]);
    const auto j = static_cast<std::size_t>(tour[(k + 1) % n]);
    pheromone[i * n + j] += amount;
    if (both_directions) pheromone[j * n + i] += amount;
  }
  for (double& t : pheromone) t = std::clamp(t, limits[0], limits[1]);
  return pheromone;
}

std::size_t round_best(const Population& pop) {
  return static_cast<std::size_t>(std::min_element(pop.fitness.begin(), pop.fitness.end()) - pop.fitness.begin());
}

std::vector<double> tour_of(const Population& pop, std::size_t ant) {
  const Channel* tour = pop.channel("tour");
  const auto first = tour->data.begin() + static_cast<std::ptrdiff_t>(ant * tour->stride);
  return {first, first + static_cast<std::ptrdiff_t>(tour->stride)};
}

void expect_valid_tours(const Population& pop) {
  for (std::size_t a = 0; a < pop.size(); ++a) {
    std::vector<double> t = tour_of(pop, a);
    std::sort(t.begin(), t.end());
    for (std::size_t k = 0; k < t.size(); ++k) EXPECT_EQ(t[k], static_cast<double>(k));
  }
}

void expect_finite_trails(const Population& pop) {
  for (double v : pop.channel("pheromone")->data) EXPECT_TRUE(std::isfinite(v));
  for (double v : pop.channel("trail_limits")->data) EXPECT_TRUE(std::isfinite(v));
}

// Cheap only along 0 -> 1 -> ... -> n-1 -> 0.
GraphProblem one_way_ring(std::size_t n) {
  std::vector<Point2> points;
  std::vector<double> cost(n * n, 9.0);
  for (std::size_t i = 0; i < n; ++i) {
    points.push_back({static_cast<double>(i), 0.0});
    cost[i * n + i] = 0.0;
    cost[i * n + (i + 1) % n] = 1.0;
  }
  return GraphProblem("asym", points, cost);
}
}  // namespace

TEST(Mmas, FindsOptimalCircleTour) {
  Mmas mmas;
  mmas.initialize(tsp::circle(12, 5.0), {}, 1);
  for (int i = 0; i < 50; ++i) mmas.step();
  EXPECT_NEAR(mmas.best().fitness, 120.0 * std::sin(PI / 12), 1e-9);
}

TEST(Mmas, TrailsStartAtTheNearestNeighbourLimit) {
  // Nearest neighbour from stop 0 follows the ring, although the costs are asymmetric: length 6.
  Mmas mmas;
  mmas.initialize(one_way_ring(6), {}, 1);
  const Population pop = mmas.population();
  const Limits expected = limits_for(6.0, 6);
  for (double t : pop.channel("pheromone")->data) EXPECT_DOUBLE_EQ(t, expected.max);
  EXPECT_DOUBLE_EQ(pop.channel("trail_limits")->data[0], expected.min);
  EXPECT_DOUBLE_EQ(pop.channel("trail_limits")->data[1], expected.max);
  // That tour only sets the scale.
  EXPECT_EQ(mmas.evaluations(), 0u);
  EXPECT_TRUE(mmas.best().position.empty());
  EXPECT_EQ(mmas.best().fitness, std::numeric_limits<double>::infinity());
}

TEST(Mmas, TrailsStayWithinLimits) {
  const std::size_t n = 30;
  Mmas mmas;
  mmas.initialize(tsp::random(n, 3), {}, 1);
  for (int s = 0; s < 50; ++s) {
    mmas.step();
    const Population pop = mmas.population();
    const Channel* limits = pop.channel("trail_limits");
    ASSERT_NE(limits, nullptr);
    ASSERT_EQ(limits->scope, ChannelScope::Global);
    ASSERT_EQ(limits->stride, 2u);
    const double lo = limits->data[0];
    const double hi = limits->data[1];
    EXPECT_GT(lo, 0.0);
    EXPECT_LT(lo, hi);
    const Limits expected = limits_for(mmas.best().fitness, n);
    EXPECT_DOUBLE_EQ(lo, expected.min);
    EXPECT_DOUBLE_EQ(hi, expected.max);
    const auto& ph = pop.channel("pheromone")->data;
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        if (i == j) continue;
        EXPECT_GE(ph[i * n + j], lo);
        EXPECT_LE(ph[i * n + j], hi);
      }
    }
  }
}

TEST(Mmas, OnlyOneTourDeposits) {
  Mmas mmas;
  mmas.set_explain(true);
  mmas.initialize(tsp::random(20, 3), {}, 1);
  for (int round = 1; round <= 10; ++round) {
    SCOPED_TRACE(testing::Message() << "round " << round);
    mmas.step();
    const Population pop = mmas.population();
    const auto& deposit = pop.channel("explain_deposit")->data;
    const auto& source = pop.channel("explain_deposit_source")->data;
    ASSERT_EQ(deposit.size(), pop.size());
    ASSERT_EQ(source.size(), 1u);
    const auto non_zero = deposit.size() - static_cast<std::size_t>(std::count(deposit.begin(), deposit.end(), 0.0));
    if (round % 5 == 0) {
      EXPECT_EQ(non_zero, 0u);
      EXPECT_EQ(source[0], 1.0);
    } else {
      EXPECT_EQ(non_zero, 1u);
      EXPECT_EQ(source[0], 0.0);
      const std::size_t ant = round_best(pop);
      EXPECT_DOUBLE_EQ(deposit[ant], 1.0 / pop.fitness[ant]);
    }
  }
}

// Every round, bit for bit: the round's best ant lays trail, or the best tour so far in rounds 5 and 10.
TEST(Mmas, DepositFollowsTheSchedule) {
  Mmas mmas;
  mmas.initialize(tsp::random(20, 3), {}, 1);
  bool sources_differ = false;
  for (int round = 1; round <= 40; ++round) {
    const auto before = mmas.population().channel("pheromone")->data;
    mmas.step();
    const Population pop = mmas.population();
    const std::size_t ant = round_best(pop);
    const bool from_best = round % 5 == 0;
    sources_differ = sources_differ || (from_best && pop.fitness[ant] > mmas.best().fitness);
    EXPECT_EQ(pop.channel("pheromone")->data,
              replay_pheromone(before, from_best ? mmas.best().position : tour_of(pop, ant),
                               from_best ? mmas.best().fitness : pop.fitness[ant],
                               pop.channel("trail_limits")->data, true))
        << "round " << round;
  }
  EXPECT_TRUE(sources_differ);  // otherwise this test could not tell the two sources apart
}

TEST(Mmas, ScheduleAndEvaporationFollowTheParams) {
  const std::size_t n = 20;
  Params params;
  params.set("global_best_every", 3);
  params.set("evaporation", 0.3);
  Mmas mmas;
  mmas.initialize(tsp::random(n, 3), params, 1);
  bool sources_differ = false;
  for (int round = 1; round <= 12; ++round) {
    SCOPED_TRACE(testing::Message() << "round " << round);
    const auto before = mmas.population().channel("pheromone")->data;
    mmas.step();
    const Population pop = mmas.population();
    const std::size_t ant = round_best(pop);
    const bool from_best = round % 3 == 0;
    sources_differ = sources_differ || (from_best && pop.fitness[ant] > mmas.best().fitness);
    const auto& limits = pop.channel("trail_limits")->data;
    const Limits expected = limits_for(mmas.best().fitness, n, 0.3);
    EXPECT_DOUBLE_EQ(limits[0], expected.min);
    EXPECT_DOUBLE_EQ(limits[1], expected.max);
    EXPECT_EQ(pop.channel("pheromone")->data,
              replay_pheromone(before, from_best ? mmas.best().position : tour_of(pop, ant),
                               from_best ? mmas.best().fitness : pop.fitness[ant], limits, true, 0.3));
  }
  EXPECT_TRUE(sources_differ);  // otherwise this test could not tell the two sources apart
}

// An observer sees this round's depositor from `evaporate` on, not the previous round's.
TEST(Mmas, ExplainNamesTheDepositorDuringTheDepositPhases) {
  struct Obs : Observer {
    std::vector<Population> seen;
    void on_phase(std::string_view phase, const OptimizerBase& o) override {
      if (phase != "construct_tours") seen.push_back(o.population());
    }
  } obs;
  Mmas mmas;
  mmas.set_explain(true);
  mmas.initialize(tsp::random(20, 3), {}, 1);
  mmas.set_observer(&obs);
  for (int round = 1; round <= 10; ++round) {
    SCOPED_TRACE(testing::Message() << "round " << round);
    obs.seen.clear();
    mmas.step();
    ASSERT_EQ(obs.seen.size(), 3u);  // evaporate, deposit, clamp
    for (const Population& pop : obs.seen) {
      std::vector<double> expected(pop.size(), 0.0);
      const std::size_t ant = round_best(pop);
      if (round % 5 != 0) expected[ant] = 1.0 / pop.fitness[ant];
      EXPECT_EQ(pop.channel("explain_deposit")->data, expected);
      EXPECT_EQ(pop.channel("explain_deposit_source")->data[0], round % 5 == 0 ? 1.0 : 0.0);
    }
  }
}

// Six stops, not four as in the Aco test: with four or fewer the limits meet, so every trail stays equal.
TEST(Mmas, AsymmetricDepositIsDirected) {
  const std::size_t n = 6;
  Mmas mmas;
  mmas.initialize(one_way_ring(n), {}, 1);
  const auto before = mmas.population().channel("pheromone")->data;
  mmas.step();
  const Population pop = mmas.population();
  const auto& ph = pop.channel("pheromone")->data;
  bool directed = false;
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) directed = directed || ph[i * n + j] != ph[j * n + i];
  EXPECT_TRUE(directed);
  const std::size_t ant = round_best(pop);
  EXPECT_EQ(ph, replay_pheromone(before, tour_of(pop, ant), pop.fitness[ant], pop.channel("trail_limits")->data, false));
}

TEST(Mmas, CoincidentStopsStayFinite) {
  Mmas mmas;
  mmas.initialize(GraphProblem::from_points("same", std::vector<Point2>(6, Point2{0, 0})), {}, 5);
  for (int i = 0; i < 20; ++i) mmas.step();
  EXPECT_EQ(mmas.best().fitness, 0.0);
  const Population pop = mmas.population();
  expect_finite_trails(pop);
  expect_valid_tours(pop);
}

TEST(Mmas, ThreeStopsAndFullEvaporation) {
  Params p;
  p.set("evaporation", 1.0);
  Mmas mmas;
  mmas.initialize(tsp::random(3, 1), p, 1);
  for (int i = 0; i < 20; ++i) mmas.step();
  EXPECT_TRUE(std::isfinite(mmas.best().fitness));
  const Population pop = mmas.population();
  expect_finite_trails(pop);
  expect_valid_tours(pop);
}

// Finite costs whose sum overflows: no tour is ever best, so a best-so-far round has nothing to lay.
TEST(Mmas, OverflowingLengthsStillStep) {
  std::vector<double> cost(16, 1e308);
  const GraphProblem g("huge", {{0, 0}, {1, 0}, {1, 1}, {0, 1}}, cost);
  Mmas mmas;
  mmas.set_explain(true);
  mmas.initialize(g, {}, 1);
  for (int round = 1; round <= 10; ++round) {
    mmas.step();
    const Population pop = mmas.population();
    EXPECT_EQ(pop.channel("explain_deposit")->data, std::vector<double>(pop.size(), 0.0)) << "round " << round;
    EXPECT_EQ(pop.channel("explain_deposit_source")->data[0], 0.0) << "round " << round;
  }
  EXPECT_TRUE(mmas.best().position.empty());
  const Population pop = mmas.population();
  expect_finite_trails(pop);
  expect_valid_tours(pop);
}

TEST(Mmas, EvaluationCount) {
  Mmas mmas;
  mmas.initialize(tsp::random(8, 1), {}, 1);
  EXPECT_EQ(mmas.evaluations(), 0u);
  for (int i = 0; i < 10; ++i) mmas.step();
  EXPECT_EQ(mmas.evaluations(), 200u);
}

TEST(Mmas, Deterministic) {
  const auto g = tsp::random(15, 2);
  Mmas a, b;
  b.set_explain(true);  // explain recording must not change the run either
  a.initialize(g, {}, 9);
  b.initialize(g, {}, 9);
  for (int i = 0; i < 20; ++i) {
    a.step();
    b.step();
  }
  EXPECT_EQ(a.best().position, b.best().position);
  EXPECT_EQ(a.best().fitness, b.best().fitness);
  const Population pa = a.population(), pb = b.population();
  EXPECT_EQ(pa.channel("pheromone")->data, pb.channel("pheromone")->data);
}

TEST(Mmas, LocalSearchPolishesAndNeedsSymmetricCosts) {
  Params on;
  on.set("local_search", 1);
  const auto g = tsp::random(40, 3);
  Mmas plain, polished;
  plain.initialize(g, {}, 1);
  polished.initialize(g, on, 1);
  // Same seed: the first round builds the same walks; polishing can only shorten each of them.
  plain.step();
  polished.step();
  const auto a = plain.population().fitness;
  const auto b = polished.population().fitness;
  for (std::size_t k = 0; k < a.size(); ++k) EXPECT_LE(b[k], a[k] + 1e-9);
  EXPECT_LT(*std::min_element(b.begin(), b.end()), *std::min_element(a.begin(), a.end()));

  Mmas asymmetric;
  EXPECT_THROW(asymmetric.initialize(one_way_ring(6), on, 1), std::invalid_argument);
}

TEST(Mmas, UseBeforeInitializeThrows) {
  Mmas mmas;
  EXPECT_THROW(mmas.best(), std::logic_error);
  EXPECT_THROW(mmas.population(), std::logic_error);
  EXPECT_THROW(mmas.step(), std::logic_error);
}

TEST(Mmas, BeatsAntSystemAt100Stops) {
  double mmas_total = 0.0;
  double aco_total = 0.0;
  for (Seed s = 1; s <= 5; ++s) {
    const auto g = tsp::random(100, s);
    Mmas mmas;
    Aco aco;
    mmas.initialize(g, {}, s);
    aco.initialize(g, {}, s);
    for (int round = 0; round < 200; ++round) {
      mmas.step();
      aco.step();
    }
    mmas_total += mmas.best().fitness;
    aco_total += aco.best().fitness;
  }
  RecordProperty("mmas_mean", std::to_string(mmas_total / 5));
  RecordProperty("aco_mean", std::to_string(aco_total / 5));
  EXPECT_LT(mmas_total / 5, 0.97 * (aco_total / 5));
}
