#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include "ethorithm/bounds/held_karp_bound.hpp"
#include "ethorithm/exact/tsp_exact.hpp"
#include "ethorithm/heuristics/tsp_heuristics.hpp"
#include "ethorithm/problems/tsp.hpp"
#include "support/fixtures.hpp"

using namespace ethorithm;

TEST(HeldKarpBound, BoundNeverAboveOptimum) {
  for (Seed s = 1; s <= 30; ++s) {
    const std::size_t n = 8 + (s % 9);  // 8..16
    const GraphProblem p = tsp::random(n, s);
    const double opt = exact::solve_tsp(p).length;
    const auto b = bounds::held_karp_bound(p);
    EXPECT_LE(b.lower_bound, opt * (1 + 1e-9)) << "seed " << s;
    EXPECT_GT(b.iterations, 0u);
  }
}

TEST(HeldKarpBound, BoundIsTight) {
  double ratio = 0.0;
  for (Seed s = 1; s <= 30; ++s) {
    const GraphProblem p = tsp::random(8 + (s % 9), s + 300);
    ratio += bounds::held_karp_bound(p).lower_bound / exact::solve_tsp(p).length;
  }
  EXPECT_GE(ratio / 30.0, 0.97);
}

TEST(HeldKarpBound, TourFoundGivesOptimum) {
  const GraphProblem p = tsp::circle(12);  // convex polygon: the hull is the optimal tour
  const auto b = bounds::held_karp_bound(p);
  ASSERT_TRUE(b.tour_found);
  const double opt = exact::solve_tsp(p).length;
  EXPECT_NEAR(b.lower_bound, opt, 1e-9 * opt);
  ASSERT_EQ(b.tour.size(), 12u);
  EXPECT_EQ(b.tour[0], 0u);
  EXPECT_NEAR(p.tour_length(b.tour), opt, 1e-9 * opt);
}

TEST(HeldKarpBound, BerlinFixtureBelowProvenOptimum) {
  const GraphProblem p = ethorithm_test::load_matrix_fixture("berlin_random_60_1060.txt");
  heuristics::MultiStart ms(p, 1);
  ms.run(8);
  const auto b = bounds::held_karp_bound(p, 1000, ms.best_length());
  EXPECT_LE(b.lower_bound, 36854.9 + 1e-6);
  EXPECT_GE(b.lower_bound, 36854.9 * 0.97);
}

TEST(HeldKarpBound, Deterministic) {
  const GraphProblem p = tsp::random(40, 8);
  const auto a = bounds::held_karp_bound(p, 300);
  const auto b = bounds::held_karp_bound(p, 300);
  EXPECT_EQ(a.lower_bound, b.lower_bound);
  EXPECT_EQ(a.iterations, b.iterations);
}

TEST(HeldKarpBound, RejectsAsymmetric) {
  const GraphProblem p("asym", {{0, 0}, {1, 0}, {0, 1}}, {0, 1, 2, 5, 0, 1, 2, 1, 0});
  EXPECT_THROW(bounds::held_karp_bound(p), std::invalid_argument);
}

TEST(HeldKarpBound, RunsFastAt150) {
  if (std::getenv("ETHORITHM_PERF_TESTS") == nullptr) GTEST_SKIP() << "set ETHORITHM_PERF_TESTS=1";
  const GraphProblem p = tsp::random(150, 4);
  const auto t0 = std::chrono::steady_clock::now();
  bounds::held_karp_bound(p);
  const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  EXPECT_LT(s, 0.5);
}
