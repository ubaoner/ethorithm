#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ethorithm/algorithms/aco.hpp"
#include "ethorithm/algorithms/pso.hpp"
#include "ethorithm/problems/benchmarks.hpp"
#include "ethorithm/problems/tsp.hpp"
#include "ethorithm/registry.hpp"
#include "ethorithm/version.hpp"
#include "support/failing_allocation.hpp"

using namespace ethorithm;
using ethorithm::testing::allocations_before_failure;

namespace {
Params P(std::initializer_list<std::pair<const char*, double>> kv) {
  Params p;
  for (const auto& e : kv) p.set(e.first, e.second);
  return p;
}
bool has_explain_channel(const Population& pop) {
  for (const auto& c : pop.channels) {
    if (c.name.rfind("explain_", 0) == 0) return true;
  }
  return false;
}
Channel need(const Population& pop, const std::string& name) {
  const Channel* c = pop.channel(name);
  EXPECT_NE(c, nullptr) << name;
  return c ? *c : Channel{};
}
}  // namespace

TEST(Explain, OffByDefaultAndNoExtraChannels) {
  Pso pso;
  pso.initialize(benchmarks::sphere(), {}, 1);
  pso.step();
  EXPECT_FALSE(pso.explain());
  EXPECT_FALSE(has_explain_channel(pso.population()));

  Aco aco;
  aco.initialize(tsp::circle(8, 5.0), {}, 1);
  aco.step();
  EXPECT_FALSE(aco.explain());
  EXPECT_FALSE(has_explain_channel(aco.population()));
}

TEST(Explain, DoesNotChangeTrajectory) {
  Pso a, b;
  b.set_explain(true);
  a.initialize(benchmarks::rastrigin(), {}, 7);
  b.initialize(benchmarks::rastrigin(), {}, 7);
  for (int i = 0; i < 10; ++i) {
    a.step();
    b.step();
  }
  EXPECT_EQ(a.population().positions, b.population().positions);
  EXPECT_EQ(a.best().position, b.best().position);
  EXPECT_EQ(a.best().fitness, b.best().fitness);

  Aco c, d;
  d.set_explain(true);
  c.initialize(tsp::circle(12, 5.0), {}, 7);
  d.initialize(tsp::circle(12, 5.0), {}, 7);
  for (int i = 0; i < 10; ++i) {
    c.step();
    d.step();
  }
  EXPECT_EQ(c.population().positions, d.population().positions);
  EXPECT_EQ(c.population().channel("pheromone")->data, d.population().channel("pheromone")->data);
  EXPECT_EQ(c.best().position, d.best().position);
  EXPECT_EQ(c.best().fitness, d.best().fitness);
}

TEST(Explain, EnablingAfterInitializeWorks) {
  Pso pso;
  pso.initialize(benchmarks::sphere(), {}, 3);
  pso.set_explain(true);
  EXPECT_TRUE(pso.explain());
  EXPECT_EQ(need(pso.population(), "explain_momentum").data.size(), 30u * 2u);
  pso.step();
  pso.set_explain(false);
  EXPECT_FALSE(has_explain_channel(pso.population()));
}

TEST(Explain, PsoTermsSumToUnclampedVelocity) {
  Pso pso;
  pso.set_explain(true);
  const double vfrac = 0.2;
  Params params;
  params.set("max_velocity_fraction", vfrac);
  pso.initialize(benchmarks::rastrigin(), params, 7);
  const auto& prob = pso.problem();
  std::size_t total_clamped = 0;
  for (int s = 0; s < 5; ++s) {
    // Capture the velocities produced by velocity_update itself: inspect the
    // explain channels against the velocity right after that phase.
    struct Obs : Observer {
      Population after_velocity;
      bool captured = false;
      void on_phase(std::string_view phase, const OptimizerBase& o) override {
        if (phase == "position_update" && !captured) {
          after_velocity = o.population();
          captured = true;
        }
      }
      void on_iteration_end(const OptimizerBase&) override {}
    } obs;
    pso.set_observer(&obs);
    pso.step();
    pso.set_observer(nullptr);
    ASSERT_TRUE(obs.captured);
    const auto& pop = obs.after_velocity;
    const auto mom = need(pop, "explain_momentum").data;
    const auto cog = need(pop, "explain_cognitive").data;
    const auto soc = need(pop, "explain_social").data;
    const auto clamped = need(pop, "explain_clamped").data;
    const auto vel = need(pop, "velocity").data;
    const std::size_t dims = pop.dimensions;
    std::size_t n_clamped = 0;
    for (std::size_t k = 0; k < vel.size(); ++k) {
      const std::size_t d = k % dims;
      const double vmax = vfrac * (prob.upper()[d] - prob.lower()[d]);
      if (clamped[k] == 0.0) {
        EXPECT_NEAR(mom[k] + cog[k] + soc[k], vel[k], 1e-12);
      } else {
        EXPECT_EQ(clamped[k], 1.0);
        EXPECT_NEAR(std::fabs(vel[k]), vmax, 1e-12);
        ++n_clamped;
      }
    }
    total_clamped += n_clamped;
  }
  EXPECT_GT(total_clamped, 0u);
}

TEST(Explain, PsoChannelsZeroBeforeFirstStep) {
  Pso pso;
  pso.set_explain(true);
  pso.initialize(benchmarks::sphere(), {}, 1);
  const auto pop = pso.population();
  for (const char* name : {"explain_momentum", "explain_cognitive", "explain_social", "explain_clamped"}) {
    const auto c = need(pop, name);
    EXPECT_EQ(c.scope, ChannelScope::Agent);
    EXPECT_EQ(c.stride, pop.dimensions);
    ASSERT_EQ(c.data.size(), pop.size() * pop.dimensions);
    for (double v : c.data) EXPECT_EQ(v, 0.0);
  }
}

TEST(Explain, AcoChannelsZeroBeforeFirstStep) {
  Aco aco;
  aco.set_explain(true);
  aco.initialize(tsp::circle(10, 5.0), P({{"ant_count", 5}}), 1);
  const auto pop = aco.population();
  const auto ch = need(pop, "explain_choices");
  EXPECT_EQ(ch.stride, 9u * 10u);
  ASSERT_EQ(ch.data.size(), 5u * 90u);
  for (double v : ch.data) EXPECT_EQ(v, 0.0);
  const auto dep = need(pop, "explain_deposit");
  EXPECT_EQ(dep.stride, 1u);
  ASSERT_EQ(dep.data.size(), 5u);
  const auto raw = need(pop, "explain_raw_tours");
  EXPECT_EQ(raw.scope, ChannelScope::Agent);
  EXPECT_EQ(raw.stride, 10u);
  ASSERT_EQ(raw.data.size(), 5u * 10u);
  for (double v : raw.data) EXPECT_EQ(v, 0.0);
}

TEST(Explain, AcoChoicesAreDistributions) {
  const std::size_t n = 10;
  Aco aco;
  aco.set_explain(true);
  aco.initialize(tsp::circle(n, 5.0), P({{"ant_count", 5}}), 1);
  for (int s = 0; s < 3; ++s) {
    aco.step();
    const auto pop = aco.population();
    const auto ch = need(pop, "explain_choices");
    const auto tour = need(pop, "tour").data;
    for (std::size_t a = 0; a < 5; ++a) {
      std::vector<bool> visited(n, false);
      visited[static_cast<std::size_t>(tour[a * n])] = true;
      for (std::size_t k = 0; k + 1 < n; ++k) {
        const double* row = &ch.data[a * ch.stride + k * n];
        double sum = 0.0;
        for (std::size_t j = 0; j < n; ++j) {
          sum += row[j];
          if (visited[j]) {
            EXPECT_EQ(row[j], 0.0);
          }
        }
        EXPECT_NEAR(sum, 1.0, 1e-9);
        const auto next = static_cast<std::size_t>(tour[a * n + k + 1]);
        EXPECT_GT(row[next], 0.0);
        visited[next] = true;
      }
    }
  }
}

// The probabilities describe the ant's own walk, which local search may rewrite before `tour` is published.
TEST(Explain, AcoRawToursMatchChoices) {
  const std::size_t n = 15;
  const std::size_t ants = 6;
  for (int polish : {0, 1}) {
    std::size_t rewritten = 0;
    for (Seed seed = 1; seed <= 5; ++seed) {
      Aco aco;
      aco.set_explain(true);
      aco.initialize(tsp::random(n, seed), P({{"ant_count", 6}, {"local_search", polish}}), seed);
      for (int s = 0; s < 3; ++s) {
        SCOPED_TRACE(::testing::Message() << "local_search " << polish << " seed " << seed << " step " << s);
        aco.step();
        const auto pop = aco.population();
        const auto ch = need(pop, "explain_choices");
        const auto raw = need(pop, "explain_raw_tours");
        const auto tour = need(pop, "tour").data;
        EXPECT_EQ(raw.scope, ChannelScope::Agent);
        EXPECT_EQ(raw.stride, n);
        ASSERT_EQ(raw.data.size(), ants * n);
        for (std::size_t a = 0; a < ants; ++a) {
          std::vector<bool> visited(n, false);
          visited[static_cast<std::size_t>(raw.data[a * n])] = true;
          for (std::size_t k = 0; k + 1 < n; ++k) {
            const double* row = &ch.data[a * ch.stride + k * n];
            double sum = 0.0;
            for (std::size_t c = 0; c < n; ++c) {
              sum += row[c];
              if (visited[c]) {
                EXPECT_EQ(row[c], 0.0);
              }
            }
            EXPECT_NEAR(sum, 1.0, 1e-9);
            const auto next = static_cast<std::size_t>(raw.data[a * n + k + 1]);
            EXPECT_GT(row[next], 0.0);
            visited[next] = true;
          }
        }
        if (polish == 0) {
          EXPECT_EQ(raw.data, tour);
        }
        rewritten += raw.data != tour;
      }
    }
    if (polish == 1) {
      EXPECT_GT(rewritten, 0u);  // otherwise this test would not exercise the polish
    }
  }
}

TEST(Explain, AcoDepositMatchesTourLength) {
  auto g = tsp::circle(10, 5.0);
  Aco aco;
  aco.set_explain(true);
  aco.initialize(g, P({{"ant_count", 5}, {"deposit", 2.5}}), 1);
  aco.step();
  const auto pop = aco.population();
  const auto dep = need(pop, "explain_deposit").data;
  for (std::size_t a = 0; a < 5; ++a) {
    EXPECT_NEAR(dep[a], 2.5 / pop.fitness[a], 1e-12);
  }
}

TEST(Explain, AcoUniformFallback) {
  const std::size_t n = 8;
  Aco aco;
  aco.set_explain(true);
  aco.initialize(tsp::circle(n, 5.0), P({{"ant_count", 3}, {"alpha", 0.0}, {"beta", 0.0}}), 2);
  aco.step();
  const auto pop = aco.population();
  const auto ch = need(pop, "explain_choices");
  for (std::size_t a = 0; a < 3; ++a) {
    for (std::size_t k = 0; k + 1 < n; ++k) {
      const double* row = &ch.data[a * ch.stride + k * n];
      const double remaining = static_cast<double>(n - 1 - k);
      std::size_t nonzero = 0;
      for (std::size_t j = 0; j < n; ++j) {
        if (row[j] != 0.0) {
          EXPECT_NEAR(row[j], 1.0 / remaining, 1e-12);
          ++nonzero;
        }
      }
      EXPECT_EQ(nonzero, n - 1 - k);
    }
  }
}

TEST(Explain, AcoRealFallbackIsUniform) {
  // Points 1e200 apart: eta^beta underflows to 0, so the roulette total is 0.
  std::vector<Point2> pts;
  for (int i = 0; i < 6; ++i) pts.push_back({1e200 * i, 0.0});
  const auto g = GraphProblem::from_points("far", pts);
  const std::size_t n = 6;
  const Params params = P({{"ant_count", 3}, {"beta", 5.0}});
  Aco on, off;
  on.set_explain(true);
  on.initialize(g, params, 4);
  off.initialize(g, params, 4);
  on.step();
  off.step();
  const auto pop = on.population();
  const auto ch = need(pop, "explain_choices");
  const auto tour = need(pop, "tour").data;
  for (std::size_t a = 0; a < 3; ++a) {
    std::vector<bool> visited(n, false);
    visited[static_cast<std::size_t>(tour[a * n])] = true;
    for (std::size_t k = 0; k + 1 < n; ++k) {
      const double* row = &ch.data[a * ch.stride + k * n];
      std::size_t nonzero = 0;
      for (std::size_t j = 0; j < n; ++j) {
        if (visited[j]) {
          EXPECT_EQ(row[j], 0.0);
        } else {
          EXPECT_DOUBLE_EQ(row[j], 1.0 / static_cast<double>(n - 1 - k));
          ++nonzero;
        }
      }
      EXPECT_EQ(nonzero, n - 1 - k);
      visited[static_cast<std::size_t>(tour[a * n + k + 1])] = true;
    }
  }
  EXPECT_EQ(pop.channel("tour")->data, off.population().channel("tour")->data);
  EXPECT_EQ(on.best().position, off.best().position);
  EXPECT_EQ(on.best().fitness, off.best().fitness);
}

namespace {

// Lets each allocation of set_explain(true) fail in turn. Afterwards the run must go on as if it was never called.
template <class Problem>
void expect_failed_set_explain_changes_nothing(Optimizer<Problem>& optimizer, Optimizer<Problem>& reference,
                                               const Problem& problem) {
  optimizer.initialize(problem, {}, 3);
  reference.initialize(problem, {}, 3);
  int failures = 0;
  for (bool failed = true; failed; ++failures) {
    ASSERT_LT(failures, 100);
    failed = false;
    allocations_before_failure = failures;
    try {
      optimizer.set_explain(true);
    } catch (const std::bad_alloc&) {
      failed = true;
    }
    allocations_before_failure = -1;
    if (!failed) break;
    ASSERT_FALSE(optimizer.explain()) << "allocation " << failures;
    optimizer.step();
    reference.step();
    EXPECT_FALSE(has_explain_channel(optimizer.population()));
    EXPECT_EQ(optimizer.population().positions, reference.population().positions);
    EXPECT_EQ(optimizer.best().position, reference.best().position);
  }
  EXPECT_GE(failures, 3);  // one per explain channel
  EXPECT_TRUE(optimizer.explain());
  optimizer.step();
  EXPECT_TRUE(has_explain_channel(optimizer.population()));
}

}  // namespace

TEST(Explain, RunningOutOfMemoryLeavesItOff) {
  expect_failed_set_explain_changes_nothing(*make_continuous("pso"), *make_continuous("pso"), benchmarks::sphere());
  for (const char* id : {"aco", "mmas"}) {
    SCOPED_TRACE(id);
    expect_failed_set_explain_changes_nothing(*make_graph(id), *make_graph(id), tsp::circle(8, 5.0));
  }
}

// 500 ants on 1500 stops would record more than a thousand million numbers, 9 GB. Where the system hands out memory it
// does not have, no bad_alloc comes: the process ends instead.
TEST(Explain, RefusesARecordingThatIsTooLarge) {
  const GraphProblem map = tsp::random(1500, 1);
  for (const char* id : {"aco", "mmas"}) {
    SCOPED_TRACE(id);
    auto ants = make_graph(id);
    ants->initialize(map, P({{"ant_count", 500}}), 1);
    ethorithm::testing::largest_allocation = 0;
    EXPECT_THROW(ants->set_explain(true), std::invalid_argument);
    EXPECT_FALSE(ants->explain());
    EXPECT_FALSE(has_explain_channel(ants->population()));

    auto recording = make_graph(id);
    recording->set_explain(true);
    EXPECT_THROW(recording->initialize(map, P({{"ant_count", 500}}), 1), std::invalid_argument);
    EXPECT_LT(ethorithm::testing::largest_allocation, 100'000'000u);
    EXPECT_NO_THROW(recording->initialize(tsp::random(10, 1), P({{"ant_count", 500}}), 1));
  }
}
