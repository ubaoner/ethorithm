#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "ethorithm/algorithms/aco.hpp"
#include "ethorithm/exact/tsp_exact.hpp"
#include "ethorithm/problems/road_network.hpp"
#include "ethorithm/problems/tsp.hpp"
#include "ethorithm/rng.hpp"

using namespace ethorithm;

namespace {
double brute_force(const GraphProblem& p) {
  Tour t(p.size());
  std::iota(t.begin(), t.end(), 0);
  double best = std::numeric_limits<double>::infinity();
  do {
    best = std::min(best, p.tour_length(t));
  } while (std::next_permutation(t.begin() + 1, t.end()));
  return best;
}

GraphProblem random_asymmetric(std::size_t n, Seed seed) {
  Rng rng(seed);
  std::vector<Point2> pts;
  for (std::size_t i = 0; i < n; ++i) pts.push_back({rng.uniform(0, 10), rng.uniform(0, 10)});
  std::vector<double> cost(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j)
      if (i != j) cost[i * n + j] = rng.uniform(1.0, 20.0);
  return GraphProblem("asym", pts, cost);
}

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
}  // namespace

TEST(ExactTsp, MatchesBruteForceOnRandomProblems) {
  for (std::size_t n = 6; n <= 9; ++n)
    for (Seed seed = 1; seed <= 4; ++seed) {
      GraphProblem p = tsp::random(n, seed * 100 + n);
      EXPECT_NEAR(exact::solve_tsp(p).length, brute_force(p), 1e-9) << "n=" << n;
    }
}

TEST(ExactTsp, HandlesAsymmetricCosts) {
  for (std::size_t n = 4; n <= 8; ++n) {
    GraphProblem p = random_asymmetric(n, n);
    exact::ExactTour r = exact::solve_tsp(p);
    EXPECT_NEAR(r.length, brute_force(p), 1e-9);
    EXPECT_NEAR(p.tour_length(r.tour), r.length, 1e-9);
  }
}

TEST(ExactTsp, TourIsConsistentPermutationFromZero) {
  GraphProblem p = tsp::random(10, 7);
  exact::ExactTour r = exact::solve_tsp(p);
  ASSERT_EQ(r.tour.size(), 10u);
  EXPECT_EQ(r.tour.front(), 0u);
  Tour sorted = r.tour;
  std::sort(sorted.begin(), sorted.end());
  for (std::size_t i = 0; i < sorted.size(); ++i) EXPECT_EQ(sorted[i], i);
  EXPECT_NEAR(p.tour_length(r.tour), r.length, 1e-9);
}

TEST(ExactTsp, RejectsFewerThanThreeStops) {
  // GraphProblem cannot be built with fewer than 3 points, so the solver's own n < 3 guard
  // is a backstop; the public path rejects such problems at construction.
  EXPECT_THROW(GraphProblem::from_points("two", {{0, 0}, {1, 1}}), std::invalid_argument);
}

TEST(ExactTsp, ThrowsOnTooManyStops) {
  EXPECT_THROW(exact::solve_tsp(tsp::random(exact::MAX_EXACT_STOPS + 1, 1)),
               std::invalid_argument);
}

TEST(ExactTsp, SmallestProblemWorks) {
  GraphProblem p = tsp::random(3, 1);
  EXPECT_NEAR(exact::solve_tsp(p).length, brute_force(p), 1e-12);
}

TEST(ExactTsp, EstimateMatchesFormula) {
  exact::ExactCost c = exact::estimate(15);
  EXPECT_NEAR(c.steps, 15.0 * 15.0 * 32768.0, 1e-6);
  EXPECT_NEAR(c.memory_bytes, 15.0 * 32768.0 * 8.0, 1e-6);
  EXPECT_GT(exact::estimate(100).steps, 1e30);
  EXPECT_GT(exact::estimate(1).steps, 0.0);
}

TEST(ExactTsp, EstimateStaysFiniteForHugeProblems) {
  const exact::ExactCost c = exact::estimate(5000);
  EXPECT_TRUE(std::isfinite(c.steps));
  EXPECT_TRUE(std::isfinite(c.memory_bytes));
}

TEST(ExactTsp, N18FinishesQuickly) {
  // Always solve the MAX_EXACT_STOPS boundary; only the timing bound needs an optimized build.
  GraphProblem p = tsp::random(exact::MAX_EXACT_STOPS, 42);
  const auto t0 = std::chrono::steady_clock::now();
  exact::ExactTour r = exact::solve_tsp(p);
  const double secs =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (!kSlowBuild) {
    EXPECT_LT(secs, 3.0);
  }
  ASSERT_EQ(r.tour.size(), exact::MAX_EXACT_STOPS);
  EXPECT_NEAR(p.tour_length(r.tour), r.length, 1e-9);
  // The optimum can never be beaten by a good heuristic tour.
  Aco aco;
  aco.initialize(p, {}, 7);
  for (int i = 0; i < 30; ++i) aco.step();
  EXPECT_LE(r.length, aco.best().fitness + 1e-9);
  RecordProperty("n18_seconds", std::to_string(secs));
  std::cout << "n=18 solve time: " << secs << " s\n";
}

TEST(ExactTsp, AcoWithinFivePercentOnGridRoadNetwork) {
  const std::size_t side = 6;
  std::vector<Point2> nodes;
  std::vector<RoadEdge> edges;
  for (std::size_t r = 0; r < side; ++r)
    for (std::size_t c = 0; c < side; ++c) {
      nodes.push_back({static_cast<double>(c), static_cast<double>(r)});
      if (c + 1 < side) edges.push_back({r * side + c, r * side + c + 1, 1.0});
      if (r + 1 < side) edges.push_back({r * side + c, (r + 1) * side + c, 1.0});
    }
  RoadNetwork net(nodes, edges);
  GraphProblem p = net.tour_problem("grid", {0, 5, 7, 12, 17, 20, 23, 29, 30, 35});
  const double optimal = exact::solve_tsp(p).length;
  Aco aco;
  aco.initialize(p, {}, 1);
  for (int i = 0; i < 60; ++i) aco.step();
  EXPECT_GE(aco.best().fitness, optimal - 1e-9);
  EXPECT_LE(aco.best().fitness, optimal * 1.05);
}

// It returned a list that visited one stop three times.
TEST(ExactTsp, RefusesCostsWhoseEveryTourOverflows) {
  const std::vector<Point2> square = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
  EXPECT_THROW(exact::solve_tsp(GraphProblem("huge", square, std::vector<double>(16, 1e308))), std::invalid_argument);

  // One tour of finite length is enough: here 0, 1, 2, 3.
  std::vector<double> cost(16, 1e308);
  for (std::size_t i = 0; i < 4; ++i) cost[i * 4 + (i + 1) % 4] = 1.0;
  const exact::ExactTour best = exact::solve_tsp(GraphProblem("ring", square, cost));
  EXPECT_EQ(best.tour, (Tour{0, 1, 2, 3}));
  EXPECT_EQ(best.length, 4.0);
}
