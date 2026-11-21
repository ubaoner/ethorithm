#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "ethorithm/problems/graph_problem.hpp"
#include "ethorithm/problems/tsp.hpp"

using namespace ethorithm;

namespace {
constexpr double PI = 3.14159265358979323846;
}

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
