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

// The bounds exclude 0, so a best position left at the origin would lie outside them and pull the swarm there.
TEST(Pso, StaysInBoundsWhenNoValueIsFinite) {
  for (double value : {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
    const ContinuousProblem problem("hopeless", {100.0, -7.0}, {200.0, -5.0},
                                    [value](const std::vector<double>&) { return value; });
    Pso pso;
    pso.initialize(problem, {}, 1);
    const std::vector<double> start = pso.population().positions;
    for (int s = 0; s <= 50; ++s) {
      if (s > 0) pso.step();
      EXPECT_EQ(pso.best().fitness, std::numeric_limits<double>::infinity());
      EXPECT_EQ(pso.best().position, std::vector<double>(start.begin(), start.begin() + 2));
      const Population pop = pso.population();
      for (std::size_t k = 0; k < pop.positions.size(); ++k) {
        EXPECT_GE(pop.positions[k], problem.lower()[k % 2]);
        EXPECT_LE(pop.positions[k], problem.upper()[k % 2]);
      }
    }
  }
}

// Finite only in a disc that covers 3% of the box, so many swarms start without a finite value. Pulled towards the
// origin, they would gather in the corner next to it, far from the disc.
TEST(Pso, FindsAFiniteRegionAwayFromTheOrigin) {
  const ContinuousProblem problem("disc", {100.0, 100.0}, {200.0, 200.0}, [](const std::vector<double>& x) {
    const double squared = (x[0] - 170.0) * (x[0] - 170.0) + (x[1] - 170.0) * (x[1] - 170.0);
    return squared < 100.0 ? squared : std::numeric_limits<double>::infinity();
  });
  std::size_t started_without = 0;
  std::size_t missed = 0;
  for (Seed seed = 1; seed <= 30; ++seed) {
    Pso pso;
    pso.initialize(problem, {}, seed);
    if (std::isfinite(pso.best().fitness)) continue;
    ++started_without;
    for (int i = 0; i < 200; ++i) pso.step();
    missed += !std::isfinite(pso.best().fitness);
  }
  EXPECT_GT(started_without, 0u);
  // A swarm can miss the disc by chance: about 1 in 800 of these does, and which ones may differ between platforms, as
  // rounding does. Before the fix, 7 of the 30 seeds missed it.
  EXPECT_LE(missed, 2u);
}

// The speed limit holds after every step, not only at the start, and in both directions.
TEST(Pso, VelocityStaysWithinLimitBothWays) {
  const double vfrac = 0.01;
  const auto problem = benchmarks::rastrigin();
  Params p;
  p.set("max_velocity_fraction", vfrac);
  Pso pso;
  pso.initialize(problem, p, 1);
  bool fastest_down = false;
  bool fastest_up = false;
  for (int s = 0; s < 20; ++s) {
    pso.step();
    const Population pop = pso.population();
    const auto& velocity = pop.channel("velocity")->data;
    for (std::size_t k = 0; k < velocity.size(); ++k) {
      const std::size_t d = k % pop.dimensions;
      const double limit = vfrac * (problem.upper()[d] - problem.lower()[d]);
      EXPECT_GE(velocity[k], -limit);
      EXPECT_LE(velocity[k], limit);
      fastest_down = fastest_down || velocity[k] == -limit;
      fastest_up = fastest_up || velocity[k] == limit;
    }
  }
  EXPECT_TRUE(fastest_down && fastest_up) << "the run never reached the limit, so it checked nothing";
}

// With pulls this strong, two of them can overflow in opposite directions. Their sum is NaN, and the particle stayed
// there for the rest of the run.
TEST(Pso, RefusesBoundsSoWideThatThePullsOverflow) {
  const double wide = 8.9e307;
  const ContinuousProblem problem("wide", {-1.0, -wide}, {1.0, wide}, [](const std::vector<double>& x) {
    return std::sin(x[1] / 1e305) + std::cos(x[1] / 3e304);
  });
  const auto strong = Params().set("cognitive", 4).set("social", 4).set("max_velocity_fraction", 1);
  Pso pso;
  try {
    pso.initialize(problem, strong, 1);
    ADD_FAILURE() << "expected std::invalid_argument";
  } catch (const std::invalid_argument& e) {
    EXPECT_NE(std::string(e.what()).find("dimension 1"), std::string::npos) << e.what();
  }

  // Here the momentum overflows, and the only pull there is.
  for (const char* pull : {"cognitive", "social"}) {
    const auto one_pull = Params().set("inertia", 1.2).set("max_velocity_fraction", 1).set("cognitive", 0)
                              .set("social", 0).set(pull, 3);
    EXPECT_THROW(pso.initialize(problem, one_pull, 1), std::invalid_argument) << pull;
  }

  // The default pulls cannot, and the run stays inside the bounds.
  for (Seed seed = 1; seed <= 20; ++seed) {
    pso.initialize(problem, {}, seed);
    for (int i = 0; i < 50; ++i) pso.step();
    for (double x : pso.population().positions) ASSERT_LE(std::fabs(x), wide);
  }
}
