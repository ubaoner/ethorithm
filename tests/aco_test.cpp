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
#include "ethorithm/heuristics/tsp_heuristics.hpp"
#include "ethorithm/observer.hpp"
#include "ethorithm/problems/tsp.hpp"

using namespace ethorithm;

namespace {
constexpr double PI = 3.14159265358979323846;

class PhaseRecorder : public Observer {
 public:
  void on_phase(std::string_view phase, const OptimizerBase&) override {
    phases.emplace_back(phase);
  }
  void on_iteration_end(const OptimizerBase&) override {}
  std::vector<std::string> phases;
};

// Replays evaporation and deposit with the default params (evaporation 0.5, deposit 1) from the published
// tours, in the library's order of operations, so the result can be compared bit for bit.
std::vector<double> replay_pheromone(std::vector<double> pheromone, const Population& pop, std::size_t n,
                                     bool both_directions) {
  for (double& t : pheromone) t = std::max((1.0 - 0.5) * t, 1e-12);
  const Channel* tour = pop.channel("tour");
  for (std::size_t a = 0; a < pop.size(); ++a) {
    const double amount = 1.0 / std::max(pop.fitness[a], 1e-9);
    for (std::size_t k = 0; k < n; ++k) {
      const auto i = static_cast<std::size_t>(tour->data[a * n + k]);
      const auto j = static_cast<std::size_t>(tour->data[a * n + (k + 1) % n]);
      pheromone[i * n + j] += amount;
      if (both_directions) pheromone[j * n + i] += amount;
    }
  }
  return pheromone;
}
}  // namespace

TEST(Aco, FindsOptimalCircleTour) {
  auto g = tsp::circle(12, 5.0);
  Aco aco;
  aco.initialize(g, {}, 1);
  for (int i = 0; i < 50; ++i) aco.step();
  EXPECT_NEAR(aco.best().fitness, 2 * 12 * 5.0 * std::sin(PI / 12), 1e-9);
}

TEST(Aco, ToursArePermutations) {
  auto g = tsp::random(20, 3);
  Aco aco;
  aco.initialize(g, {}, 1);
  for (int i = 0; i < 10; ++i) aco.step();
  const Population pop = aco.population();
  const Channel* tour = pop.channel("tour");
  ASSERT_NE(tour, nullptr);
  EXPECT_EQ(tour->stride, 20u);
  ASSERT_EQ(pop.size(), 20u);
  for (std::size_t a = 0; a < pop.size(); ++a) {
    std::vector<double> t(tour->data.begin() + static_cast<std::ptrdiff_t>(a * 20),
                          tour->data.begin() + static_cast<std::ptrdiff_t>((a + 1) * 20));
    std::sort(t.begin(), t.end());
    for (std::size_t k = 0; k < 20; ++k) EXPECT_EQ(t[k], static_cast<double>(k));
  }
}

TEST(Aco, PheromoneSymmetricAndPositive) {
  auto g = tsp::random(10, 4);
  Aco aco;
  aco.initialize(g, {}, 2);
  for (int i = 0; i < 30; ++i) aco.step();
  const Population pop = aco.population();
  const Channel* ph = pop.channel("pheromone");
  ASSERT_NE(ph, nullptr);
  ASSERT_EQ(ph->scope, ChannelScope::Global);
  ASSERT_EQ(ph->data.size(), 100u);
  for (std::size_t i = 0; i < 10; ++i) {
    for (std::size_t j = 0; j < 10; ++j) {
      EXPECT_EQ(ph->data[i * 10 + j], ph->data[j * 10 + i]);
      EXPECT_GT(ph->data[i * 10 + j], 0.0);
      EXPECT_TRUE(std::isfinite(ph->data[i * 10 + j]));
    }
  }
}

TEST(Aco, AsymmetricDepositIsDirected) {
  const std::size_t n = 4;
  const GraphProblem g("asym", {{0, 0}, {1, 0}, {1, 1}, {0, 1}},
                       {0, 1, 9, 9, 9, 0, 1, 9, 9, 9, 0, 1, 1, 9, 9, 0});  // cheap only along 0 -> 1 -> 2 -> 3
  Aco aco;
  aco.initialize(g, {}, 1);
  const auto before = aco.population().channel("pheromone")->data;
  aco.step();
  const Population pop = aco.population();
  const auto& ph = pop.channel("pheromone")->data;
  bool directed = false;
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) directed = directed || ph[i * n + j] != ph[j * n + i];
  EXPECT_TRUE(directed);
  EXPECT_EQ(ph, replay_pheromone(before, pop, n, false));
}

// Symmetric problems keep the v0.4.0 rule, bit for bit: every leg is deposited in both directions.
TEST(Aco, SymmetricDepositUnchanged) {
  const std::size_t n = 10;
  Aco aco;
  aco.initialize(tsp::random(n, 4), {}, 2);
  for (int s = 0; s < 10; ++s) {
    const auto before = aco.population().channel("pheromone")->data;
    aco.step();
    const Population pop = aco.population();
    EXPECT_EQ(pop.channel("pheromone")->data, replay_pheromone(before, pop, n, true)) << "step " << s;
  }
}

TEST(Aco, CoincidentCitiesStayFinite) {
  auto g = GraphProblem::from_points("coincident", {{0, 0}, {0, 0}, {1, 0}, {0, 1}});
  Aco aco;
  aco.initialize(g, {}, 5);
  for (int i = 0; i < 20; ++i) aco.step();
  EXPECT_TRUE(std::isfinite(aco.best().fitness));
  const Population pop = aco.population();
  for (double v : pop.channel("pheromone")->data) EXPECT_TRUE(std::isfinite(v));
}

TEST(Aco, EvaluationCount) {
  auto g = tsp::random(8, 1);
  Aco aco;
  aco.initialize(g, {}, 1);
  EXPECT_EQ(aco.evaluations(), 0u);
  for (int i = 0; i < 10; ++i) aco.step();
  EXPECT_EQ(aco.evaluations(), 200u);
}

TEST(Aco, Deterministic) {
  auto g = tsp::random(15, 2);
  Aco a, b;
  a.initialize(g, {}, 9);
  b.initialize(g, {}, 9);
  for (int i = 0; i < 20; ++i) {
    a.step();
    b.step();
  }
  EXPECT_EQ(a.best().position, b.best().position);
  EXPECT_EQ(a.best().fitness, b.best().fitness);
}

TEST(Aco, BestBeforeFirstStep) {
  Aco aco;
  EXPECT_THROW(aco.best(), std::logic_error);
  EXPECT_THROW(aco.population(), std::logic_error);
  aco.initialize(tsp::circle(6, 1.0), {}, 1);
  EXPECT_TRUE(aco.best().position.empty());
  EXPECT_EQ(aco.best().fitness, std::numeric_limits<double>::infinity());
  const Population pop = aco.population();
  EXPECT_EQ(pop.dimensions, 2u);
  for (double f : pop.fitness) EXPECT_EQ(f, std::numeric_limits<double>::infinity());
}

TEST(Aco, AnnouncesEachPhaseOncePerStepInOrder) {
  Aco aco;
  PhaseRecorder rec;
  aco.set_observer(&rec);
  aco.initialize(tsp::circle(6, 1.0), {}, 1);
  EXPECT_TRUE(rec.phases.empty());
  aco.step();
  aco.step();
  const std::vector<std::string> expected = {"construct_tours", "evaporate", "deposit",
                                             "construct_tours", "evaporate", "deposit"};
  EXPECT_EQ(rec.phases, expected);
}

TEST(Aco, ReinitializeEqualsFresh) {
  auto g = tsp::random(12, 6);
  Aco reused, fresh;
  reused.initialize(g, {}, 3);
  for (int i = 0; i < 7; ++i) reused.step();
  reused.initialize(g, {}, 4);
  fresh.initialize(g, {}, 4);
  EXPECT_EQ(reused.evaluations(), 0u);
  for (int i = 0; i < 10; ++i) {
    reused.step();
    fresh.step();
  }
  EXPECT_EQ(reused.best().position, fresh.best().position);
  const Population pr = reused.population(), pf = fresh.population();
  EXPECT_EQ(pr.channel("pheromone")->data, pf.channel("pheromone")->data);
}

TEST(Aco, SchemaMinimumsRun) {
  Params p;
  p.set("ant_count", 1).set("alpha", 0).set("beta", 0);
  Aco aco;
  aco.initialize(tsp::random(10, 1), p, 1);
  for (int i = 0; i < 10; ++i) aco.step();
  EXPECT_TRUE(std::isfinite(aco.best().fitness));
}

TEST(Aco, ExtremeWeightsFallBackToUniform) {
  Params p;
  p.set("alpha", 5).set("beta", 10).set("deposit", 1000);
  Aco aco;
  aco.initialize(GraphProblem::from_points("same", {{0, 0}, {0, 0}, {0, 0}, {0, 0}}), p, 1);
  for (int i = 0; i < 20; ++i) aco.step();
  EXPECT_TRUE(std::isfinite(aco.best().fitness));
}

TEST(Aco, TrailsStartFromANearestNeighbourTour) {
  const GraphProblem g = tsp::random(12, 6);
  const double length = g.tour_length(heuristics::nearest_neighbour(g));
  const auto start = [&g](const Params& params) {
    Aco aco;
    aco.initialize(g, params, 1);
    EXPECT_EQ(aco.evaluations(), 0u);
    EXPECT_TRUE(aco.best().position.empty());
    const Population pop = aco.population();
    const auto& trails = pop.channel("pheromone")->data;
    for (double t : trails) EXPECT_EQ(t, trails[0]);
    return trails[0];
  };
  EXPECT_DOUBLE_EQ(start({}), 20.0 / length);
  EXPECT_DOUBLE_EQ(start(Params().set("initial_pheromone", 0)), 20.0 / length);
  EXPECT_DOUBLE_EQ(start(Params().set("ant_count", 7)), 7.0 / length);
  for (double fixed : {0.001, 1.0, 10.0}) EXPECT_EQ(start(Params().set("initial_pheromone", fixed)), fixed);
}

TEST(Aco, RefusesStartsBetweenAutomaticAndTheSmallest) {
  Aco aco;
  for (double start : {1e-300, 0.0005}) {
    try {
      aco.initialize(tsp::circle(6, 1.0), Params().set("initial_pheromone", start), 1);
      FAIL() << "initial_pheromone " << start << " was accepted";
    } catch (const std::invalid_argument& e) {
      EXPECT_EQ(std::string(e.what()).rfind("initial_pheromone", 0), 0u) << e.what();
    }
  }
}

// Only the scale of the trails may depend on the unit: the ants must walk the same way, in every round.
TEST(Aco, TheUnitOfTheMapDoesNotMatter) {
  const GraphProblem kilometres = tsp::random(50, 1);
  Aco reference;
  for (const double scale : {0.001, 1000.0, 1e12}) {
    SCOPED_TRACE(testing::Message() << "scale " << scale);
    std::vector<Point2> points = kilometres.points();
    for (Point2& p : points) p = {p.x * scale, p.y * scale};
    Aco scaled;
    reference.initialize(kilometres, {}, 1);
    scaled.initialize(GraphProblem::from_points("scaled", points), {}, 1);
    for (int round = 1; round <= 200; ++round) {
      reference.step();
      scaled.step();
      const Population a = reference.population(), b = scaled.population();
      ASSERT_EQ(a.channel("tour")->data, b.channel("tour")->data) << "round " << round;
      ASSERT_NEAR(scaled.best().fitness / scale, reference.best().fitness, 1e-9) << "round " << round;
    }
  }
}

// The floor keeps its distance from an automatic start: at a fixed 1e-12 the trails of an enormous map would all drown
// in it. With a fixed start everything stays as it was in v0.10.0, the floor too.
TEST(Aco, EvaporationStopsAtAShareOfTheAutomaticStart) {
  const auto lowest_share = [](const GraphProblem& g, const Params& params) {
    Aco aco;
    aco.initialize(g, params, 1);
    const double start = aco.population().channels[1].data[0];
    for (int i = 0; i < 100; ++i) aco.step();
    const Population pop = aco.population();
    EXPECT_EQ(pop.channels[1].name, "pheromone");
    const auto& trails = pop.channels[1].data;
    return *std::min_element(trails.begin(), trails.end()) / start;
  };
  EXPECT_DOUBLE_EQ(lowest_share(tsp::random(30, 1), {}), 1e-12);
  EXPECT_DOUBLE_EQ(lowest_share(tsp::random(30, 1, 1e13, 1e13), {}), 1e-12);
  EXPECT_DOUBLE_EQ(lowest_share(tsp::random(30, 1), Params().set("initial_pheromone", 1)), 1e-12);
  EXPECT_DOUBLE_EQ(lowest_share(tsp::random(30, 1), Params().set("initial_pheromone", 0.001)), 1e-9);
}

// The nearest-neighbour tour from stop 0 is 0, 1, 2, with two enormous legs: its length overflows.
TEST(Aco, StartsAtOneWhenTheFirstTourOverflows) {
  const double huge = std::numeric_limits<double>::max();
  const GraphProblem g("dead end", {{0, 0}, {1, 0}, {1, 1}}, {0, 1, 2, 2, 0, huge, huge, 1, 0});
  ASSERT_EQ(g.tour_length({0, 1, 2}), std::numeric_limits<double>::infinity());
  Aco aco;
  aco.initialize(g, {}, 1);
  EXPECT_EQ(aco.population().channels[1].data, std::vector<double>(9, 1.0));
  for (int i = 0; i < 20; ++i) aco.step();
  EXPECT_EQ(aco.best().fitness, 5.0);
}
