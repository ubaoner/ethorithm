#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string_view>
#include <vector>

#include "ethorithm/algorithms/aco.hpp"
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
