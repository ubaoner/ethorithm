#include <gtest/gtest.h>

#include <cstddef>
#include <stdexcept>
#include <vector>

#include "ethorithm/algorithms/nearest_untangle.hpp"
#include "ethorithm/heuristics/tsp_heuristics.hpp"
#include "ethorithm/problems/tsp.hpp"
#include "ethorithm/registry.hpp"

using namespace ethorithm;

TEST(NearestUntangle, StartsWithNearestNeighbourAndEndsAtLocalSearch) {
  const GraphProblem p = tsp::random(60, 4);
  NearestUntangle opt;
  opt.initialize(p, Params{}, 1);
  const Tour nn = heuristics::nearest_neighbour(p, 0);
  EXPECT_DOUBLE_EQ(opt.best().fitness, p.tour_length(nn));
  double last = opt.best().fitness;
  std::size_t steps = 0;
  while (!opt.converged() && steps < 10000) {
    opt.step();
    ++steps;
    EXPECT_LE(opt.best().fitness, last);
    last = opt.best().fitness;
  }
  ASSERT_TRUE(opt.converged());
  Tour polished = nn;
  heuristics::local_search(p, polished);
  const auto best = opt.best().position;
  EXPECT_EQ(Tour(best.begin(), best.end()), polished);
  EXPECT_EQ(opt.best().fitness, p.tour_length(polished));
}

TEST(NearestUntangle, MovesPerIterationBatchesTheSameSequence) {
  const GraphProblem p = tsp::random(40, 9);
  NearestUntangle one;
  NearestUntangle many;
  Params batch;
  batch.set("moves_per_iteration", 1000);
  one.initialize(p, Params{}, 1);
  many.initialize(p, batch, 1);
  many.step();
  while (!one.converged()) one.step();
  EXPECT_TRUE(many.converged());
  EXPECT_EQ(one.best().position, many.best().position);
}

TEST(NearestUntangle, PopulationIsOneWalkerWithItsTour) {
  const GraphProblem p = tsp::random(12, 2);
  NearestUntangle opt;
  Params params;
  params.set("start", 5);
  opt.initialize(p, params, 1);
  const auto pop = opt.population();
  EXPECT_EQ(pop.size(), 1u);
  ASSERT_EQ(pop.channels.size(), 1u);
  EXPECT_EQ(pop.channels[0].name, "tour");
  EXPECT_EQ(pop.channels[0].data.size(), 12u);
  EXPECT_EQ(pop.channels[0].data[0], 5.0);
  EXPECT_DOUBLE_EQ(pop.positions[0], p.points()[5].x);
}

TEST(NearestUntangle, Registered) {
  auto opt = make_graph("nearest_untangle");
  EXPECT_EQ(opt->id(), "nearest_untangle");
  EXPECT_THROW(make_continuous("nearest_untangle"), std::invalid_argument);
}
