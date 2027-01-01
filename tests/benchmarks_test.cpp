#include <gtest/gtest.h>

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "ethorithm/problems/benchmarks.hpp"
#include "ethorithm/problems/continuous_problem.hpp"
#include "ethorithm/registry.hpp"
#include "support/failing_allocation.hpp"

using namespace ethorithm;

TEST(Benchmarks, KnownValues) {
  EXPECT_DOUBLE_EQ(benchmarks::sphere().evaluate({1, 2}), 5.0);
  EXPECT_NEAR(benchmarks::rastrigin().evaluate({1, 1}), 2.0, 1e-12);
  EXPECT_DOUBLE_EQ(benchmarks::rosenbrock().evaluate({0, 0}), 1.0);
  EXPECT_DOUBLE_EQ(benchmarks::himmelblau().evaluate({0, 0}), 170.0);
}

TEST(Benchmarks, MinimumIsZeroAtKnownMinimizer) {
  for (const auto& n : benchmarks::names()) {
    auto p = benchmarks::by_name(n);
    EXPECT_NEAR(p.evaluate(p.known_minimizer()), 0.0, 1e-3) << n;
  }
}

TEST(Benchmarks, MinimumIsZeroInHigherDims) {
  for (const auto& n : benchmarks::names()) {
    if (n == "himmelblau") continue;
    auto p = benchmarks::by_name(n, 5);
    EXPECT_EQ(p.known_minimizer().size(), 5u) << n;
    EXPECT_NEAR(p.evaluate(p.known_minimizer()), 0.0, 1e-3) << n;
  }
}

TEST(Benchmarks, MinimizerInsideBounds) {
  for (const auto& n : benchmarks::names()) {
    auto p = benchmarks::by_name(n);
    ASSERT_EQ(p.known_minimizer().size(), p.dimensions()) << n;
    for (std::size_t i = 0; i < p.dimensions(); ++i) {
      EXPECT_GE(p.known_minimizer()[i], p.lower()[i]) << n;
      EXPECT_LE(p.known_minimizer()[i], p.upper()[i]) << n;
    }
  }
}

TEST(Benchmarks, NamesMatchProblems) {
  const std::vector<std::string> expected{"sphere",     "rastrigin",  "ackley",
                                          "rosenbrock", "himmelblau", "schwefel"};
  EXPECT_EQ(benchmarks::names(), expected);
  for (const auto& n : expected) EXPECT_EQ(benchmarks::by_name(n).name(), n);
}

TEST(Benchmarks, HigherDimensions) {
  EXPECT_EQ(benchmarks::rastrigin(5).dimensions(), 5u);
  EXPECT_EQ(benchmarks::rastrigin(5).lower().size(), 5u);
}

TEST(Benchmarks, HimmelblauRejectsOtherDims) {
  EXPECT_THROW(benchmarks::by_name("himmelblau", 3), std::invalid_argument);
}

TEST(Benchmarks, ZeroDimsThrows) {
  for (const auto& n : benchmarks::names())
    EXPECT_THROW(benchmarks::by_name(n, 0), std::invalid_argument) << n;
}

TEST(Benchmarks, UnknownNameThrows) {
  EXPECT_THROW(benchmarks::by_name("nope"), std::invalid_argument);
}

TEST(ContinuousProblem, ConstructorValidates) {
  auto obj = [](const std::vector<double>&) { return 0.0; };
  using P = ContinuousProblem;
  EXPECT_THROW(P("p", {0, 0}, {1}, obj), std::invalid_argument);
  EXPECT_THROW(P("p", {}, {}, obj), std::invalid_argument);
  EXPECT_THROW(P("p", {1}, {1}, obj), std::invalid_argument);
  EXPECT_THROW(P("p", {2}, {1}, obj), std::invalid_argument);
  EXPECT_THROW(P("p", {0}, {1}, P::Objective{}), std::invalid_argument);
  EXPECT_THROW(P("p", {0}, {1}, obj, {0.0, 0.0}), std::invalid_argument);
  EXPECT_NO_THROW(P("p", {0}, {1}, obj, {0.5}));
}

TEST(ContinuousProblem, NonFiniteOrOverflowingBoundsThrow) {
  auto obj = [](const std::vector<double>&) { return 0.0; };
  using P = ContinuousProblem;
  const double inf = std::numeric_limits<double>::infinity();
  EXPECT_THROW(P("p", {-inf}, {inf}, obj), std::invalid_argument);
  EXPECT_THROW(P("p", {0}, {inf}, obj), std::invalid_argument);
  EXPECT_THROW(P("p", {-1e308}, {1e308}, obj), std::invalid_argument);
  try {
    P("p", {0, -1e308}, {1, 1e308}, obj);
    FAIL() << "expected invalid_argument";
  } catch (const std::invalid_argument& e) {
    EXPECT_NE(std::string(e.what()).find("dimension 1"), std::string::npos);
  }
}

TEST(ContinuousProblem, WrongSizeInputThrows) {
  EXPECT_THROW(benchmarks::sphere().evaluate({1}), std::invalid_argument);
}

TEST(ContinuousProblem, CustomFromData) {
  ContinuousProblem p("custom", {0, 0}, {10, 10},
                      [](const std::vector<double>& x) { return 3 * x[0] + x[1]; });
  EXPECT_EQ(p.name(), "custom");
  EXPECT_EQ(p.dimensions(), 2u);
  EXPECT_DOUBLE_EQ(p.evaluate({2, 1}), 7.0);
  EXPECT_TRUE(p.known_minimizer().empty());
}

TEST(ContinuousProblem, NonFiniteKnownMinimizerThrows) {
  auto obj = [](const std::vector<double>&) { return 0.0; };
  using P = ContinuousProblem;
  EXPECT_THROW(P("p", {0}, {1}, obj, {std::numeric_limits<double>::quiet_NaN()}), std::invalid_argument);
  EXPECT_THROW(P("p", {0}, {1}, obj, {std::numeric_limits<double>::infinity()}), std::invalid_argument);
}

TEST(Benchmarks, RefusesTooManyDimensions) {
  const std::size_t huge = std::numeric_limits<std::size_t>::max();
  ethorithm::testing::largest_allocation = 0;
  for (const auto& name : benchmarks::names()) {
    for (const std::size_t dims : {benchmarks::MAX_DIMS + 1, huge}) {
      EXPECT_THROW(benchmarks::by_name(name, dims), std::invalid_argument) << name << " " << dims;
    }
  }
  EXPECT_LT(ethorithm::testing::largest_allocation, 1'000'000u);
}

// Agents times dimensions: each is allowed, but not both at their largest.
TEST(ContinuousProblem, OptimizersRefusePopulationsThatAreTooLarge) {
  const ContinuousProblem problem = benchmarks::sphere(150'000);
  for (const char* id : {"pso", "ga", "abc"}) {
    SCOPED_TRACE(id);
    auto optimizer = make_continuous(id);
    const Params many = Params().set(id == std::string("abc") ? "food_sources" : "population_size",
                                     id == std::string("abc") ? 500 : 1000);
    ethorithm::testing::largest_allocation = 0;
    EXPECT_THROW(optimizer->initialize(problem, many, 1), std::invalid_argument);
    EXPECT_FALSE(optimizer->initialized());
    EXPECT_LT(ethorithm::testing::largest_allocation, 10'000'000u);
  }
}
