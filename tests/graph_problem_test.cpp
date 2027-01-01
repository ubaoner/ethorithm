#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "ethorithm/algorithms/nearest_untangle.hpp"
#include "ethorithm/exact/branch_and_bound.hpp"
#include "ethorithm/heuristics/tsp_heuristics.hpp"
#include "ethorithm/problems/graph_problem.hpp"
#include "ethorithm/problems/tsp.hpp"
#include "support/failing_allocation.hpp"

using namespace ethorithm;

namespace {
constexpr double PI = 3.14159265358979323846;

// Costs drawn from [0, scale): one draw per pair of cities, or one per direction.
GraphProblem random_costs(std::size_t n, Seed seed, double scale, bool symmetric) {
  Rng rng(seed);
  std::vector<double> cost(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < i; ++j) {
      cost[i * n + j] = scale * rng.uniform();
      cost[j * n + i] = symmetric ? cost[i * n + j] : scale * rng.uniform();
    }
  }
  return GraphProblem("random costs", std::vector<Point2>(n, Point2{0, 0}), cost);
}

GraphProblem scaled(const GraphProblem& p, double factor) {
  std::vector<double> cost = p.costs();
  for (double& c : cost) c *= factor;
  return GraphProblem("scaled", p.points(), cost);
}
}  // namespace

TEST(GraphProblem, FewerThanThreeCitiesThrows) {
  EXPECT_THROW(GraphProblem::from_points("x", {{0, 0}, {1, 1}}), std::invalid_argument);
}

TEST(GraphProblem, CoincidentCitiesAllowed) {
  auto g = GraphProblem::from_points("x", {{0, 0}, {0, 0}, {1, 0}});
  EXPECT_DOUBLE_EQ(g.cost(0, 1), 0.0);
  Tour t{0, 1, 2};
  EXPECT_TRUE(std::isfinite(g.tour_length(t)));
}

TEST(GraphProblem, BadCostMatrixThrows) {
  std::vector<Point2> p{{0, 0}, {1, 0}, {0, 1}};
  EXPECT_THROW(GraphProblem("x", p, std::vector<double>(8, 1.0)), std::invalid_argument);
  std::vector<double> neg(9, 1.0);
  neg[1] = -1.0;
  EXPECT_THROW(GraphProblem("x", p, neg), std::invalid_argument);
  std::vector<double> nan(9, 1.0);
  nan[2] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(GraphProblem("x", p, nan), std::invalid_argument);
  std::vector<double> inf(9, 1.0);
  inf[3] = std::numeric_limits<double>::infinity();
  EXPECT_THROW(GraphProblem("x", p, inf), std::invalid_argument);
}

TEST(GraphProblem, NonFinitePointsThrow) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(GraphProblem::from_points("x", {{0, 0}, {1, 0}, {nan, 1}}),
               std::invalid_argument);
  EXPECT_THROW(
      GraphProblem::from_points("x", {{0, 0}, {1, 0}, {1, std::numeric_limits<double>::infinity()}}),
      std::invalid_argument);
}

TEST(GraphProblem, CostOutOfRangeThrows) {
  auto g = GraphProblem::from_points("x", {{0, 0}, {1, 0}, {0, 1}});
  EXPECT_THROW(g.cost(3, 0), std::out_of_range);
  EXPECT_THROW(g.cost(0, 3), std::out_of_range);
}

TEST(GraphProblem, TourLengthClosed) {
  auto g = GraphProblem::from_points("sq", {{0, 0}, {1, 0}, {1, 1}, {0, 1}});
  EXPECT_DOUBLE_EQ(g.tour_length({0, 1, 2, 3}), 4.0);
  EXPECT_EQ(g.name(), "sq");
  EXPECT_EQ(g.size(), 4u);
}

TEST(GraphProblem, TourLengthRejectsNonPermutation) {
  auto g = GraphProblem::from_points("sq", {{0, 0}, {1, 0}, {1, 1}, {0, 1}});
  EXPECT_THROW(g.tour_length({0, 0, 1, 2}), std::invalid_argument);
  EXPECT_THROW(g.tour_length({0, 1, 2}), std::invalid_argument);
  EXPECT_THROW(g.tour_length({0, 1, 2, 9}), std::invalid_argument);
}

// The full local search can go round in circles on such costs, so they must not pass for symmetric.
TEST(GraphProblem, TinyCostsThatDependOnDirectionAreNotSymmetric) {
  const std::size_t n = 12;
  Tour t(n);
  std::iota(t.begin(), t.end(), std::size_t{0});
  for (Seed s = 1; s <= 20; ++s) {
    const GraphProblem p = random_costs(n, s, 1e-10, false);
    ASSERT_FALSE(p.is_symmetric()) << "seed " << s;
    EXPECT_THROW(heuristics::local_search(p, t), std::invalid_argument);
    EXPECT_THROW(NearestUntangle().initialize(p, Params{}, 1), std::invalid_argument);
    EXPECT_THROW(exact::BranchAndBound(p, t), std::invalid_argument);
  }
}

TEST(GraphProblem, TinySymmetricCostsCanBePolished) {
  const std::size_t n = 12;
  for (Seed s = 1; s <= 20; ++s) {
    const GraphProblem p = random_costs(n, s, 1e-10, true);
    ASSERT_TRUE(p.is_symmetric()) << "seed " << s;
    Tour t(n);
    std::iota(t.begin(), t.end(), std::size_t{0});
    const double before = p.tour_length(t);
    heuristics::local_search(p, t);
    EXPECT_LT(p.tour_length(t), before);
    EXPECT_NO_THROW(NearestUntangle().initialize(p, Params{}, 1));
    EXPECT_NO_THROW(exact::BranchAndBound(p, t));
  }
}

TEST(GraphProblem, SymmetryDoesNotDependOnTheScale) {
  for (const double factor : {1e-12, 1.0, 1e12}) {
    SCOPED_TRACE(factor);
    EXPECT_TRUE(scaled(random_costs(8, 1, 1.0, true), factor).is_symmetric());
    EXPECT_FALSE(scaled(random_costs(8, 1, 1.0, false), factor).is_symmetric());
    // On either side of the tolerance, 1e-9 of the larger cost.
    const std::vector<Point2> points(3, Point2{0, 0});
    const GraphProblem close("close", points, {0, 1, 1, 1 + 1e-10, 0, 1, 1, 1, 0});
    const GraphProblem apart("apart", points, {0, 1, 1, 1 + 1e-8, 0, 1, 1, 1, 0});
    EXPECT_TRUE(scaled(close, factor).is_symmetric());
    EXPECT_FALSE(scaled(apart, factor).is_symmetric());
  }
}

TEST(GraphProblem, ZeroCostsAreSymmetricOnlyInBothDirections) {
  const std::vector<Point2> points(3, Point2{0, 0});
  EXPECT_TRUE(GraphProblem("zero", points, std::vector<double>(9, 0.0)).is_symmetric());
  EXPECT_FALSE(GraphProblem("one way", points, {0, 1e-300, 0, 0, 0, 0, 0, 0, 0}).is_symmetric());
}

TEST(Tsp, CircleOptimalLength) {
  auto g = tsp::circle(12, 5.0);
  Tour t(12);
  std::iota(t.begin(), t.end(), 0);
  EXPECT_NEAR(g.tour_length(t), 2 * 12 * 5.0 * std::sin(PI / 12), 1e-9);
}

TEST(Tsp, RandomIsSeededAndInBounds) {
  auto a = tsp::random(20, 7, 4.0, 6.0);
  auto b = tsp::random(20, 7, 4.0, 6.0);
  auto c = tsp::random(20, 8, 4.0, 6.0);
  bool differs = false;
  for (std::size_t i = 0; i < 20; ++i) {
    EXPECT_EQ(a.points()[i].x, b.points()[i].x);
    EXPECT_EQ(a.points()[i].y, b.points()[i].y);
    EXPECT_GE(a.points()[i].x, 0.0);
    EXPECT_LE(a.points()[i].x, 4.0);
    EXPECT_GE(a.points()[i].y, 0.0);
    EXPECT_LE(a.points()[i].y, 6.0);
    if (a.points()[i].x != c.points()[i].x) differs = true;
  }
  EXPECT_TRUE(differs);
}

TEST(Tsp, GridSize) {
  EXPECT_EQ(tsp::grid(3, 4).size(), 12u);
}

TEST(Tsp, BadParametersThrow) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(tsp::random(2, 1), std::invalid_argument);
  EXPECT_THROW(tsp::random(5, 1, 0.0, 1.0), std::invalid_argument);
  EXPECT_THROW(tsp::random(5, 1, 1.0, -1.0), std::invalid_argument);
  EXPECT_THROW(tsp::random(5, 1, nan, 1.0), std::invalid_argument);
  EXPECT_THROW(tsp::circle(2), std::invalid_argument);
  EXPECT_THROW(tsp::circle(5, 0.0), std::invalid_argument);
  EXPECT_THROW(tsp::circle(5, nan), std::invalid_argument);
  EXPECT_THROW(tsp::grid(1, 2), std::invalid_argument);
  EXPECT_THROW(tsp::grid(2, 2, 0.0), std::invalid_argument);
  EXPECT_THROW(tsp::grid(0, 5), std::invalid_argument);
}

namespace {

void expect_refused(const char* field, const std::function<void()>& make) {
  SCOPED_TRACE(field);
  ethorithm::testing::largest_allocation = 0;
  try {
    make();
    ADD_FAILURE() << "expected std::invalid_argument";
  } catch (const std::invalid_argument& e) {
    EXPECT_EQ(std::string(e.what()).rfind(field, 0), 0u) << e.what();
  }
  EXPECT_LT(ethorithm::testing::largest_allocation, 10'000'000u) << "it allocated before it refused";
}

}  // namespace

// n * n costs: without a limit, a mistyped size takes all memory there is.
TEST(GraphProblem, RefusesToComputeTooManyCosts) {
  const std::size_t most = GraphProblem::MAX_COMPUTED_SIZE;
  const std::size_t huge = std::numeric_limits<std::size_t>::max();
  for (const std::size_t n : {most + 1, huge / 2, huge}) {
    expect_refused("n:", [n] { tsp::random(n, 1); });
    expect_refused("n:", [n] { tsp::circle(n); });
  }
  expect_refused("rows/cols:", [&] { tsp::grid(most / 2 + 1, 2); });
  expect_refused("rows/cols:", [&] { tsp::grid(1000000, 1000000); });
  expect_refused("rows/cols:", [&] { tsp::grid(huge, huge); });
  const std::vector<Point2> points(most + 1, Point2{0, 0});
  expect_refused("points:", [&] { GraphProblem::from_points("x", points); });
}

TEST(GraphProblem, SaysWhenPointsAreTooFarApart) {
  expect_refused("points:", [] { GraphProblem::from_points("x", {{1e308, 0}, {-1e308, 0}, {0, 0}}); });
  expect_refused("points:", [] { tsp::circle(5, 1.5e308); });
}
