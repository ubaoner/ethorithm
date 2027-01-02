#include "ethorithm/detail/checkpoint.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <stdexcept>

#include "ethorithm/exact/branch_and_bound.hpp"
#include "ethorithm/heuristics/tsp_heuristics.hpp"
#include "ethorithm/problems/tsp.hpp"

using namespace ethorithm;

namespace {
struct Stop : std::runtime_error {
  Stop() : std::runtime_error("stop") {}
};
}  // namespace

TEST(Checkpoint, TheFirstNodeOfTheExactSolverCanBeEnded) {
  const GraphProblem problem = tsp::random(40, 1);
  exact::BranchAndBound solver(problem, heuristics::nearest_neighbour(problem));
  std::size_t calls = 0;
  {
    const detail::AtCheckpoints at([&] {
      if (++calls == 5) throw Stop();
    });
    EXPECT_THROW(solver.run(1), Stop);
  }
  EXPECT_EQ(calls, 5u);

  // The hook is gone with the object that set it.
  exact::BranchAndBound second(problem, heuristics::nearest_neighbour(problem));
  second.run(1);
  EXPECT_EQ(calls, 5u);
}

// solve_exact of the Python package ends the first node when its time is up, and then reads what the solver has.
TEST(Checkpoint, ASolverEndedInItsFirstNodeStillHasItsStartingTour) {
  const GraphProblem problem = tsp::random(40, 1);
  const Tour start = heuristics::nearest_neighbour(problem);
  exact::BranchAndBound solver(problem, start);
  const double length = solver.best_length();
  std::size_t calls = 0;
  const detail::AtCheckpoints at([&] {
    if (++calls == 5) throw Stop();
  });
  EXPECT_THROW(solver.run(1), Stop);
  EXPECT_FALSE(solver.done());
  EXPECT_EQ(solver.best_tour(), start);
  EXPECT_EQ(solver.best_length(), length);
}

TEST(Checkpoint, ASolverEndedInALaterNodeStillHasTheBestTourItFound) {
  const GraphProblem problem = tsp::random(60, 3);
  Tour start(problem.size());  // a poor tour, so that the search finds better ones
  for (std::size_t i = 0; i < start.size(); ++i) start[i] = i;
  exact::BranchAndBound solver(problem, start);
  solver.run(1);
  ASSERT_FALSE(solver.done());
  const double length = solver.best_length();
  std::size_t calls = 0;
  const detail::AtCheckpoints at([&] {
    if (++calls == 200) throw Stop();
  });
  EXPECT_THROW(solver.run(1000000), Stop);
  EXPECT_FALSE(solver.done());
  EXPECT_LE(solver.best_length(), length);
  EXPECT_DOUBLE_EQ(problem.tour_length(solver.best_tour()), solver.best_length());
}

TEST(Checkpoint, LocalSearchCanBeEnded) {
  const GraphProblem problem = tsp::random(60, 2);
  const heuristics::NeighbourLists near(problem);
  Tour tour(problem.size());
  for (std::size_t i = 0; i < tour.size(); ++i) tour[i] = i;
  const Tour start = tour;
  const detail::AtCheckpoints at([] { throw Stop(); });
  EXPECT_THROW(heuristics::local_search(problem, tour), Stop);
  tour = start;
  EXPECT_THROW(heuristics::local_search(problem, near, tour), Stop);
  EXPECT_THROW(heuristics::NeighbourLists{problem}, Stop);
}

TEST(Checkpoint, TheInnerHookReplacesTheOuterOneForAWhile) {
  int outer = 0;
  int inner = 0;
  const detail::AtCheckpoints first([&] { ++outer; });
  {
    const detail::AtCheckpoints second([&] { ++inner; });
    detail::checkpoint();
  }
  detail::checkpoint();
  EXPECT_EQ(outer, 1);
  EXPECT_EQ(inner, 1);
}
