#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ethorithm/heuristics/search_heuristics.hpp"
#include "ethorithm/problems/benchmarks.hpp"
#include "ethorithm/problems/signal_search.hpp"
#include "ethorithm/rng.hpp"

using namespace ethorithm;
using heuristics::lane_sweep;
using heuristics::MAX_MEASUREMENTS;
using heuristics::random_search;
using heuristics::SearchTrace;

namespace {

constexpr double INF = std::numeric_limits<double>::infinity();
constexpr double NOT_A_NUMBER = std::numeric_limits<double>::quiet_NaN();

// A box of 6 x 4, and a value that tells places apart.
ContinuousProblem box(ContinuousProblem::Objective f = [](const std::vector<double>& x) { return x[0] + 10 * x[1]; }) {
  return ContinuousProblem("box", {0.0, 10.0}, {6.0, 14.0}, std::move(f));
}

std::vector<double> as_numbers(const std::vector<Point2>& points) {
  std::vector<double> numbers;
  for (const Point2& p : points) numbers.insert(numbers.end(), {p.x, p.y});
  return numbers;
}

// Everything that must hold for any trace.
void check_trace(const ContinuousProblem& problem, const SearchTrace& trace, std::size_t count) {
  ASSERT_EQ(trace.points.size(), count);
  ASSERT_EQ(trace.values.size(), count);
  ASSERT_EQ(trace.best_values.size(), count);
  ASSERT_EQ(trace.best_index.size(), count);
  double best = INF;
  std::size_t index = 0;
  for (std::size_t i = 0; i < count; ++i) {
    const Point2& p = trace.points[i];
    ASSERT_TRUE(p.x >= problem.lower()[0] && p.x <= problem.upper()[0]);
    ASSERT_TRUE(p.y >= problem.lower()[1] && p.y <= problem.upper()[1]);
    const double value = problem.evaluate({p.x, p.y});
    ASSERT_TRUE(std::isnan(value) ? std::isnan(trace.values[i]) : trace.values[i] == value);
    if (value < best) {
      best = value;
      index = i;
    }
    ASSERT_EQ(trace.best_values[i], best);
    ASSERT_EQ(trace.best_index[i], index);
    ASSERT_LE(trace.best_values[i], trace.best_values[i > 0 ? i - 1 : 0]);
  }
}

// The call throws std::invalid_argument, and the message starts with the field's name.
void expect_refused(const std::string& field, const std::function<void()>& call) {
  try {
    call();
    ADD_FAILURE() << "accepted a bad " << field;
  } catch (const std::invalid_argument& error) {
    EXPECT_EQ(std::string(error.what()).rfind(field + " ", 0), 0u) << error.what();
  }
}

}  // namespace

TEST(LaneSweep, GoesBackAndForth) {
  const SearchTrace trace = lane_sweep(box(), 2, 3);
  EXPECT_EQ(as_numbers(trace.points), (std::vector<double>{1, 11, 3, 11, 5, 11, 5, 13, 3, 13, 1, 13}));
  EXPECT_EQ(trace.values, (std::vector<double>{111, 113, 115, 135, 133, 131}));
  EXPECT_EQ(trace.best_values, std::vector<double>(6, 111.0));
  EXPECT_EQ(trace.best_index, std::vector<std::size_t>(6, 0));
}

TEST(LaneSweep, OneLaneOrOnePointPerLane) {
  EXPECT_EQ(as_numbers(lane_sweep(box(), 1, 3).points), (std::vector<double>{1, 12, 3, 12, 5, 12}));
  EXPECT_EQ(as_numbers(lane_sweep(box(), 4, 1).points), (std::vector<double>{3, 10.5, 3, 11.5, 3, 12.5, 3, 13.5}));
  EXPECT_EQ(as_numbers(lane_sweep(box(), 1, 1).points), (std::vector<double>{3, 12}));
}

TEST(LaneSweep, TraceIsConsistent) {
  const ContinuousProblem problem = signal_search_problem(make_terrain(1), 1.3, 2.9);
  for (const std::size_t lanes : {1, 2, 7, 30}) {
    for (const std::size_t per_lane : {1, 2, 9, 40})
      check_trace(problem, lane_sweep(problem, lanes, per_lane), lanes * per_lane);
  }
}

// Every place on the map is at most half a rectangle's diagonal from a measured one.
TEST(LaneSweep, LeavesNoGaps) {
  const SearchTrace trace = lane_sweep(signal_search_problem(make_terrain(1), 1.0, 1.0), 40, 40);  // 100 m apart
  Rng rng(1);
  for (int i = 0; i < 200; ++i) {
    const double x = rng.uniform(0.0, 4.0), y = rng.uniform(0.0, 4.0);
    double nearest = INF;
    for (const Point2& p : trace.points) nearest = std::min(nearest, std::hypot(p.x - x, p.y - y));
    ASSERT_LE(nearest, 0.0708);
  }
}

TEST(RandomSearch, TraceIsConsistentAndRepeats) {
  const ContinuousProblem problem = signal_search_problem(make_terrain(1), 1.3, 2.9);
  const SearchTrace trace = random_search(problem, 1000, 5);
  check_trace(problem, trace, 1000);
  const SearchTrace again = random_search(problem, 1000, 5);
  EXPECT_EQ(as_numbers(again.points), as_numbers(trace.points));
  EXPECT_EQ(again.values, trace.values);
  EXPECT_NE(as_numbers(random_search(problem, 1000, 6).points), as_numbers(trace.points));
  const std::vector<double> numbers = as_numbers(trace.points);
  EXPECT_EQ(as_numbers(random_search(problem, 10, 5).points),
            std::vector<double>(numbers.begin(), numbers.begin() + 20));
  check_trace(problem, random_search(problem, 1, 5), 1);
}

TEST(RandomSearch, EveryPartOfTheBoxIsAsLikely) {
  std::vector<int> parts(24, 0);  // 1 x 1 each
  for (const Point2& p : random_search(box(), 24000, 1).points)
    ++parts[static_cast<std::size_t>(p.x) + 6 * static_cast<std::size_t>(p.y - 10.0)];
  for (const int count : parts) EXPECT_NEAR(count, 1000, 150);
}

TEST(SearchTrace, NanNeverBecomesTheBest) {
  const ContinuousProblem problem = box([](const std::vector<double>& x) {
    if (x[0] < 2.0) return NOT_A_NUMBER;
    return x[0] < 4.0 ? INF : x[1];
  });
  const SearchTrace trace = lane_sweep(problem, 2, 3);
  check_trace(problem, trace, 6);
  EXPECT_EQ(trace.best_values, (std::vector<double>{INF, INF, 11, 11, 11, 11}));
  EXPECT_EQ(trace.best_index, (std::vector<std::size_t>{0, 0, 2, 2, 2, 2}));
  check_trace(problem, random_search(problem, 100, 1), 100);
}

TEST(SearchTrace, WhatTheProblemThrowsComesOut) {
  const ContinuousProblem problem = box([](const std::vector<double>&) -> double { throw std::runtime_error("no"); });
  EXPECT_THROW(lane_sweep(problem, 2, 2), std::runtime_error);
  EXPECT_THROW(random_search(problem, 2, 1), std::runtime_error);
}

TEST(SearchHeuristics, BadInputNamesTheField) {
  for (const std::size_t dims : {1, 3}) {
    expect_refused("problem", [dims] { lane_sweep(benchmarks::sphere(dims), 2, 2); });
    expect_refused("problem", [dims] { random_search(benchmarks::sphere(dims), 2, 1); });
  }
  for (const std::size_t bad : {std::size_t{0}, MAX_MEASUREMENTS + 1, SIZE_MAX}) {
    expect_refused("lanes", [bad] { lane_sweep(box(), bad, 1); });
    expect_refused("per_lane", [bad] { lane_sweep(box(), 1, bad); });
    expect_refused("count", [bad] { random_search(box(), bad, 1); });
  }
  expect_refused("lanes", [] { lane_sweep(box(), 1001, 1000); });
  expect_refused("lanes", [] { lane_sweep(box(), MAX_MEASUREMENTS, MAX_MEASUREMENTS); });
  EXPECT_EQ(lane_sweep(box(), 1000, 1000).points.size(), MAX_MEASUREMENTS);
  EXPECT_EQ(random_search(box(), MAX_MEASUREMENTS, 1).points.size(), MAX_MEASUREMENTS);
}
