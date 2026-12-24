// The walk shared by the ant algorithms: each step's probabilities, and nothing left over from an earlier run.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "ethorithm/problems/tsp.hpp"
#include "ethorithm/registry.hpp"

using namespace ethorithm;

namespace {
constexpr const char* ANT_ALGORITHMS[] = {"aco", "mmas"};

Params weights(double alpha, double beta) {
  Params params;
  params.set("alpha", alpha).set("beta", beta);
  return params;
}

void expect_same_run(GraphOptimizer& a, GraphOptimizer& b) {
  for (int round = 0; round < 10; ++round) {
    a.step();
    b.step();
  }
  EXPECT_EQ(a.best().fitness, b.best().fitness);
  EXPECT_EQ(a.best().position, b.best().position);
  const Population pa = a.population(), pb = b.population();
  EXPECT_EQ(pa.fitness, pb.fitness);
  EXPECT_EQ(pa.channel("tour")->data, pb.channel("tour")->data);
  EXPECT_EQ(pa.channel("pheromone")->data, pb.channel("pheromone")->data);
}
}  // namespace

TEST(AntWalk, ReinitializedRunMatchesAFreshOne) {
  const GraphProblem map = tsp::random(25, 3);
  const GraphProblem other_map = tsp::random(25, 4);  // same size, other distances
  struct Run {
    const char* label;
    const GraphProblem& map;
    Params params;
  };
  const Run runs[] = {
      {"first", map, weights(1.0, 2.0)},
      {"other beta", map, weights(1.0, 6.0)},
      {"other alpha", map, weights(1.5, 6.0)},
      {"other map", other_map, weights(1.5, 6.0)},
      {"defaults", other_map, Params{}},
  };
  for (const char* id : ANT_ALGORITHMS) {
    const auto reused = make_graph(id);
    for (const Run& run : runs) {
      SCOPED_TRACE(testing::Message() << id << ", " << run.label);
      reused->initialize(run.map, run.params, 5);
      const auto fresh = make_graph(id);
      fresh->initialize(run.map, run.params, 5);
      expect_same_run(*reused, *fresh);
    }
  }
}

// Every decision's probabilities against pheromone^alpha * (1 / cost)^beta, computed here from the trails the
// ants saw. Costs differ by direction, so mixing up rows and columns would show. The second map has two stops in
// the same place: the leg between them costs nothing and counts as 1e-9.
TEST(AntWalk, ProbabilitiesFollowAlphaAndBeta) {
  const std::size_t n = 12;
  const GraphProblem map = tsp::random(n, 3);
  std::vector<double> costs = map.costs();
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = i + 1; j < n; ++j) costs[i * n + j] *= 1.5;
  const GraphProblem one_way("one way", map.points(), costs);
  std::vector<Point2> points = map.points();
  points[1] = points[0];
  std::vector<double> costs_with_free_leg = costs;
  costs_with_free_leg[1] = costs_with_free_leg[n] = 0.0;
  const GraphProblem coincident("coincident stops", points, costs_with_free_leg);

  struct Weights {
    double alpha;
    double beta;
  };
  for (const GraphProblem* problem : {&one_way, &coincident}) {
    SCOPED_TRACE(problem->name());
    for (const char* id : ANT_ALGORITHMS) {
      for (const Weights w : {Weights{1.0, 3.0}, Weights{1.5, 2.5}, Weights{0.0, 1.0}, Weights{2.0, 0.0}}) {
        SCOPED_TRACE(testing::Message() << id << ", alpha " << w.alpha << ", beta " << w.beta);
        const auto ants = make_graph(id);
        ants->set_explain(true);
        ants->initialize(*problem, weights(w.alpha, w.beta), 1);
        for (int round = 0; round < 3; ++round) {
          const std::vector<double> trails = ants->population().channel("pheromone")->data;
          ants->step();
          const Population pop = ants->population();
          const auto& walks = pop.channel("explain_raw_tours")->data;
          const auto& choices = pop.channel("explain_choices")->data;
          for (std::size_t a = 0; a < pop.size(); ++a) {
            std::vector<bool> visited(n, false);
            for (std::size_t k = 0; k + 1 < n; ++k) {
              const auto i = static_cast<std::size_t>(walks[a * n + k]);
              visited[i] = true;
              std::vector<double> expected(n, 0.0);
              double total = 0.0;
              for (std::size_t j = 0; j < n; ++j) {
                if (visited[j]) continue;
                const double cost = std::max(problem->costs()[i * n + j], 1e-9);
                expected[j] = std::pow(trails[i * n + j], w.alpha) * std::pow(1.0 / cost, w.beta);
                total += expected[j];
              }
              for (std::size_t j = 0; j < n; ++j)
                ASSERT_NEAR(choices[(a * (n - 1) + k) * n + j], expected[j] / total, 1e-12);
            }
          }
        }
      }
    }
  }
}
