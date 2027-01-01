#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "detail/tour_search.hpp"
#include "ethorithm/bounds/held_karp_bound.hpp"
#include "ethorithm/exact/tsp_exact.hpp"
#include "ethorithm/heuristics/tsp_heuristics.hpp"
#include "ethorithm/problems/tsp.hpp"
#include "ethorithm/rng.hpp"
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

// Forced edges must be in the 1-tree however large the weights are.
TEST(HeldKarpBound, OneTreeKeepsForcedEdgeAtHugeWeights) {
  const std::size_t n = 5;
  std::vector<double> cost(n * n, 1e13);
  for (std::size_t i = 0; i < n; ++i) cost[i * n + i] = 0.0;
  for (std::size_t a = 0; a < n; ++a) {
    for (std::size_t b = a + 1; b < n; ++b) {
      std::vector<double> c = cost;
      c[a * n + b] = c[b * n + a] = 3e13;  // the dearest edge
      detail::Fixings fix(n * n, 0);
      fix[a * n + b] = fix[b * n + a] = 1;
      const detail::OneTree tree = detail::one_tree({n, c.data()}, std::vector<double>(n, 0.0), &fix);
      const bool found = std::any_of(tree.edges.begin(), tree.edges.end(), [&](const auto& e) {
        return (e.first == a && e.second == b) || (e.first == b && e.second == a);
      });
      EXPECT_TRUE(found) << "forced " << a << "-" << b;
      EXPECT_EQ(tree.edges.size(), n);
      EXPECT_EQ(tree.cost, 4 * 1e13 + 3e13) << "forced " << a << "-" << b;  // the real weights, exactly
    }
  }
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

namespace {

// A map with some legs so dear that no good tour uses them, as people write for "there is no road here".
GraphProblem with_forbidden_legs(std::size_t n, Seed seed, double price) {
  const GraphProblem base = tsp::random(n, seed);
  std::vector<double> cost = base.costs();
  Rng rng(seed);
  for (int k = 0; k < 2; ++k) {
    const std::size_t i = rng.uniform_index(n);
    const std::size_t j = (i + 1) % n;  // a leg of the tour 0, 1, 2, ...
    cost[i * n + j] = cost[j * n + i] = price;
  }
  return GraphProblem("forbidden legs", base.points(), cost);
}

}  // namespace

// The length of a tour over such a leg used to drive the penalties so high that rounding ate the real costs.
TEST(HeldKarpBound, ForbiddenLegsNeverLiftTheBoundAboveTheOptimum) {
  for (const double price : {1e6, 1e13, 1e14, 1e16, 1e54, 1e200, 1e307, 1e308}) {
    for (Seed s = 1; s <= 60; ++s) {
      SCOPED_TRACE(testing::Message() << "price " << price << " seed " << s);
      const std::size_t n = 6 + s % 6;
      const GraphProblem p = with_forbidden_legs(n, s, price);
      Tour around(n);
      std::iota(around.begin(), around.end(), std::size_t{0});
      const double opt = exact::solve_tsp(p).length;
      ASSERT_LT(opt, 1e3);
      const double known = p.tour_length(around);
      EXPECT_LE(bounds::held_karp_bound(p, 1000, known).lower_bound, opt * (1 + 1e-9));
      EXPECT_LE(bounds::held_karp_bound(p).lower_bound, opt * (1 + 1e-9));
      // Still a useful bound, not just any that is low enough.
      EXPECT_GT(bounds::held_karp_bound(p, 1000, known).lower_bound, 0.8 * opt);
    }
  }
}

TEST(HeldKarpBound, AnyUpperBoundGivesAValidBound) {
  const double max = std::numeric_limits<double>::max();
  for (Seed s = 1; s <= 40; ++s) {
    const GraphProblem p = tsp::random(5 + s % 7, s);
    const double opt = exact::solve_tsp(p).length;
    for (const double upper : {-max, -1.0, 0.0, 5e-324, 1e6, 1e13, 1e15, 1e100, 1e300, max}) {
      const double bound = bounds::held_karp_bound(p, 300, upper).lower_bound;
      EXPECT_LE(bound, opt * (1 + 1e-9)) << "seed " << s << " upper " << upper;
      EXPECT_GT(bound, 0.0) << "seed " << s << " upper " << upper;
    }
  }
}

TEST(HeldKarpBound, NoBoundAboveATourThatCostsNothing) {
  // Rounding gave some of these maps a bound just above 0.
  Rng rng(1);
  int free_tours = 0;
  for (int round = 0; round < 6000; ++round) {
    const double unit = round % 2 ? 1.0 : 1e150;
    const std::size_t n = 5 + rng.uniform_index(3);
    std::vector<double> cost(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = i + 1; j < n; ++j) {
        cost[i * n + j] = cost[j * n + i] = rng.uniform() < 0.5 ? 0.0 : unit * rng.uniform();
      }
    }
    const GraphProblem p("some legs are free", tsp::circle(n).points(), cost);
    if (exact::solve_tsp(p).length > 0.0) continue;
    ++free_tours;
    ASSERT_LE(bounds::held_karp_bound(p, 300).lower_bound, 0.0) << round;
  }
  EXPECT_GT(free_tours, 1000);
}

TEST(HeldKarpBound, RefusesCostsWhoseSumOverflows) {
  const GraphProblem p("huge", {{0, 0}, {1, 0}, {1, 1}, {0, 1}}, std::vector<double>(16, 1e308));
  EXPECT_THROW(bounds::held_karp_bound(p), std::invalid_argument);
}

TEST(HeldKarpBound, ZeroCosts) {
  const GraphProblem p("one place", std::vector<Point2>(6, Point2{1, 1}), std::vector<double>(36, 0.0));
  EXPECT_EQ(bounds::held_karp_bound(p).lower_bound, 0.0);
  EXPECT_EQ(bounds::held_karp_bound(p, 100, 5.0).lower_bound, 0.0);
}
