#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "ethorithm/algorithms/pso.hpp"
#include "ethorithm/observer.hpp"
#include "ethorithm/problems/benchmarks.hpp"

using namespace ethorithm;

namespace {
class PhaseRecorder : public Observer {
 public:
  void on_phase(std::string_view phase, const OptimizerBase&) override {
    phases.emplace_back(phase);
  }
  void on_iteration_end(const OptimizerBase&) override {}
  std::vector<std::string> phases;
};
}  // namespace

TEST(Pso, ConvergesOnSphere) {
  Pso pso;
  pso.initialize(benchmarks::sphere(), {}, 1);
  for (int i = 0; i < 100; ++i) pso.step();
  EXPECT_LT(pso.best().fitness, 1e-6);
}

TEST(Pso, EvaluationCount) {
  Pso pso;
  pso.initialize(benchmarks::sphere(), {}, 1);
  EXPECT_EQ(pso.evaluations(), 30u);
  for (int i = 0; i < 10; ++i) pso.step();
  EXPECT_EQ(pso.evaluations(), 330u);
}

TEST(Pso, StaysInBounds) {
  const auto problem = benchmarks::schwefel();
  Pso pso;
  pso.initialize(problem, {}, 3);
  for (int s = 0; s < 50; ++s) {
    pso.step();
    const Population pop = pso.population();
    for (std::size_t i = 0; i < pop.size(); ++i) {
      for (std::size_t d = 0; d < pop.dimensions; ++d) {
        const double x = pop.positions[i * pop.dimensions + d];
        EXPECT_GE(x, problem.lower()[d]);
        EXPECT_LE(x, problem.upper()[d]);
      }
    }
  }
}

TEST(Pso, Deterministic) {
  Pso a, b, c;
  a.initialize(benchmarks::rastrigin(), {}, 5);
  b.initialize(benchmarks::rastrigin(), {}, 5);
  c.initialize(benchmarks::rastrigin(), {}, 6);
  for (int i = 0; i < 20; ++i) {
    a.step();
    b.step();
    c.step();
  }
  EXPECT_EQ(a.population().positions, b.population().positions);
  EXPECT_NE(a.population().positions, c.population().positions);
}

TEST(Pso, BestNeverWorsens) {
  Pso pso;
  pso.initialize(benchmarks::rastrigin(), {}, 2);
  double prev = pso.best().fitness;
  for (int i = 0; i < 50; ++i) {
    pso.step();
    EXPECT_LE(pso.best().fitness, prev);
    prev = pso.best().fitness;
  }
}

TEST(Pso, ChannelsPresent) {
  Pso pso;
  pso.initialize(benchmarks::sphere(2), {}, 1);
  const Population pop = pso.population();
  for (const char* name : {"velocity", "personal_best"}) {
    const Channel* ch = pop.channel(name);
    ASSERT_NE(ch, nullptr) << name;
    EXPECT_EQ(ch->scope, ChannelScope::Agent);
    EXPECT_EQ(ch->stride, 2u);
    EXPECT_EQ(ch->data.size(), 60u);
  }
  ASSERT_EQ(pop.role_names.size(), 1u);
  EXPECT_EQ(pop.role_names[0], "particle");
}

TEST(Pso, ThrowsBeforeInitialize) {
  Pso pso;
  EXPECT_THROW(pso.population(), std::logic_error);
  EXPECT_THROW(pso.best(), std::logic_error);
  EXPECT_THROW(pso.step(), std::logic_error);
}

TEST(Pso, AnnouncesEachPhaseOncePerStepInOrder) {
  Pso pso;
  PhaseRecorder rec;
  pso.initialize(benchmarks::sphere(), {}, 1);
  pso.set_observer(&rec);
  pso.step();
  pso.step();
  const auto expected_phases = pso.phases();
  ASSERT_EQ(expected_phases.size(), 4u);
  ASSERT_EQ(rec.phases.size(), 8u);
  for (std::size_t i = 0; i < rec.phases.size(); ++i) {
    EXPECT_EQ(rec.phases[i], expected_phases[i % 4]);
  }
}

TEST(Pso, ReinitializeEqualsFresh) {
  Pso reused, fresh;
  reused.initialize(benchmarks::sphere(), {}, 9);
  for (int i = 0; i < 7; ++i) reused.step();
  reused.initialize(benchmarks::rastrigin(), {}, 4);
  fresh.initialize(benchmarks::rastrigin(), {}, 4);
  for (int i = 0; i < 5; ++i) {
    reused.step();
    fresh.step();
  }
  EXPECT_EQ(reused.population().positions, fresh.population().positions);
  EXPECT_EQ(reused.evaluations(), fresh.evaluations());
  EXPECT_EQ(reused.best().fitness, fresh.best().fitness);
}

TEST(Pso, InitialVelocityWithinLimit) {
  const double vfrac = 0.01;
  const auto problem = benchmarks::rastrigin();
  Params p;
  p.set("max_velocity_fraction", vfrac);
  for (Seed seed = 1; seed <= 5; ++seed) {
    Pso pso;
    pso.initialize(problem, p, seed);
    const Population pop = pso.population();
    const auto& velocity = pop.channel("velocity")->data;
    for (std::size_t k = 0; k < velocity.size(); ++k) {
      const std::size_t d = k % pop.dimensions;
      EXPECT_LE(std::fabs(velocity[k]), vfrac * (problem.upper()[d] - problem.lower()[d]));
    }
  }
}

TEST(Pso, MinimumParamsRunFinite) {
  Pso pso;
  Params p;
  p.set("population_size", 2).set("inertia", 0).set("cognitive", 0).set("social", 0)
      .set("max_velocity_fraction", 0.01);
  pso.initialize(benchmarks::rastrigin(), p, 1);
  for (int i = 0; i < 10; ++i) pso.step();
  EXPECT_TRUE(std::isfinite(pso.best().fitness));
}

// Every particle's first value is NaN. No number compares below NaN, but their next, finite value must
// still become their personal best.
TEST(Pso, FiniteValueReplacesNanPersonalBest) {
  const std::size_t n = 30;
  std::size_t calls = 0;
  const ContinuousProblem problem("nan at first", {-5.0, -5.0}, {5.0, 5.0}, [&](const std::vector<double>& x) {
    return ++calls <= n ? std::numeric_limits<double>::quiet_NaN() : x[0] * x[0] + x[1] * x[1];
  });
  Pso pso;
  pso.initialize(problem, {}, 1);
  pso.step();
  const Population pop = pso.population();
  ASSERT_EQ(pop.size(), n);
  EXPECT_EQ(pop.channel("personal_best")->data, pop.positions);
}
