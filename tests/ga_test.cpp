#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "ethorithm/algorithms/ga.hpp"
#include "ethorithm/observer.hpp"
#include "ethorithm/problems/benchmarks.hpp"

using namespace ethorithm;

namespace {

constexpr double INF = std::numeric_limits<double>::infinity();

double lowest(const std::vector<double>& v) { return *std::min_element(v.begin(), v.end()); }

// Every snapshot an observer can take during one step.
class SnapshotRecorder : public Observer {
 public:
  void on_phase(std::string_view, const OptimizerBase& o) override { at_phase.push_back(o.population()); }
  std::vector<Population> at_phase;
};

}  // namespace

TEST(Ga, DecodeExtremes) {
  for (std::size_t count : {std::size_t{4}, std::size_t{32}}) {
    const std::vector<std::uint8_t> zeros(count, 0), ones(count, 1);
    EXPECT_EQ(Ga::decode(zeros.data(), count, -5.12, 5.12), -5.12);
    EXPECT_EQ(Ga::decode(ones.data(), count, -5.12, 5.12), 5.12);
    // Here lo + (hi - lo) rounds away from hi.
    EXPECT_EQ(Ga::decode(ones.data(), count, -1e17, 1.0), 1.0);
    // The widest range a ContinuousProblem accepts.
    const double half = std::numeric_limits<double>::max() / 2;
    EXPECT_EQ(Ga::decode(zeros.data(), count, -half, half), -half);
    EXPECT_EQ(Ga::decode(ones.data(), count, -half, half), half);
  }
}

TEST(Ga, DecodeReadsMostSignificantBitFirst) {
  const std::vector<std::uint8_t> eight = {1, 0, 0, 0}, one = {0, 0, 0, 1};
  EXPECT_DOUBLE_EQ(Ga::decode(eight.data(), 4, 0.0, 15.0), 8.0);
  EXPECT_DOUBLE_EQ(Ga::decode(one.data(), 4, 0.0, 15.0), 1.0);
}

TEST(Ga, DecodeRejectsUnsupportedBitCounts) {
  const std::vector<std::uint8_t> bits(33, 1);
  EXPECT_THROW(Ga::decode(bits.data(), 0, 0.0, 1.0), std::invalid_argument);
  EXPECT_THROW(Ga::decode(bits.data(), 33, 0.0, 1.0), std::invalid_argument);
}

TEST(Ga, ConvergesOnSphere) {
  Ga ga;
  ga.initialize(benchmarks::sphere(), {}, 1);
  for (int i = 0; i < 200; ++i) ga.step();
  RecordProperty("best", std::to_string(ga.best().fitness));
  EXPECT_LT(ga.best().fitness, 1e-3);
}

TEST(Ga, EvaluationCount) {
  Ga ga;
  ga.initialize(benchmarks::sphere(), {}, 1);
  EXPECT_EQ(ga.evaluations(), 40u);
  for (int i = 0; i < 10; ++i) ga.step();
  EXPECT_EQ(ga.evaluations(), 430u);
}

TEST(Ga, ElitismKeepsBest) {
  Ga ga;
  ga.initialize(benchmarks::rastrigin(), {}, 1);
  double previous = lowest(ga.population().fitness);
  for (int i = 0; i < 100; ++i) {
    ga.step();
    const double current = lowest(ga.population().fitness);
    EXPECT_LE(current, previous);
    EXPECT_EQ(current, ga.best().fitness);
    previous = current;
  }
}

TEST(Ga, ElitismTooLargeThrows) {
  Ga ga;
  try {
    ga.initialize(benchmarks::sphere(), Params().set("population_size", 4).set("elitism", 4), 1);
    FAIL() << "elitism 4 of 4 was accepted";
  } catch (const std::invalid_argument& e) {
    EXPECT_NE(std::string(e.what()).find("elitism"), std::string::npos) << e.what();
  }
  EXPECT_FALSE(ga.initialized());
  EXPECT_NO_THROW(
      ga.initialize(benchmarks::sphere(), Params().set("population_size", 4).set("elitism", 3), 1));
}

TEST(Ga, ChromosomeChannels) {
  Ga ga;
  ga.initialize(benchmarks::sphere(2), {}, 1);
  for (int i = 0; i < 3; ++i) {
    const Population pop = ga.population();
    const auto expect_channel = [&](const char* name, std::size_t stride) {
      const Channel* c = pop.channel(name);
      ASSERT_NE(c, nullptr) << name;
      EXPECT_EQ(c->scope, ChannelScope::Agent) << name;
      EXPECT_EQ(c->stride, stride) << name;
      EXPECT_EQ(c->data.size(), pop.size() * stride) << name;
    };
    expect_channel("chromosome", 32);
    expect_channel("mutated_bits", 32);
    expect_channel("parents", 2);
    expect_channel("crossover_point", 1);
    for (const char* name : {"chromosome", "mutated_bits"}) {
      for (double bit : pop.channel(name)->data) EXPECT_TRUE(bit == 0.0 || bit == 1.0) << name;
    }
    EXPECT_EQ(pop.role_names, (std::vector<std::string>{"elite", "offspring"}));
    ga.step();
  }
}

TEST(Ga, ChannelsBeforeFirstStep) {
  Ga ga;
  ga.initialize(benchmarks::sphere(2), {}, 1);
  const Population pop = ga.population();
  for (std::size_t i = 0; i < pop.size(); ++i) {
    EXPECT_EQ(pop.roles[i], 1);
    EXPECT_EQ(pop.channel("parents")->data[i * 2], static_cast<double>(i));
    EXPECT_EQ(pop.channel("parents")->data[i * 2 + 1], static_cast<double>(i));
    EXPECT_EQ(pop.channel("crossover_point")->data[i], 0.0);
  }
  for (double bit : pop.channel("mutated_bits")->data) EXPECT_EQ(bit, 0.0);
}

// Until `replacement` has run, an observer sees the old population next to the family tree of the new one, and
// can build every child from the two. Nothing it reads is left over from the step before.
TEST(Ga, ObserverCanRebuildEveryChild) {
  const std::size_t n = 12, dims = 2, bits = 8, total = dims * bits, elitism = 3;
  const auto problem = benchmarks::rastrigin(dims);
  Ga ga;
  ga.initialize(problem, Params().set("population_size", 12).set("bits_per_dimension", 8).set("elitism", 3)
                             .set("mutation_rate", 0.1).set("crossover_rate", 0.7), 5);
  std::size_t crossed = 0, copied = 0, flipped = 0;
  for (int s = 0; s < 20; ++s) {
    SCOPED_TRACE(testing::Message() << "step " << s);
    const Population before = ga.population();
    SnapshotRecorder rec;
    ga.set_observer(&rec);
    ga.step();
    ga.set_observer(nullptr);
    const Population after = ga.population();
    ASSERT_EQ(rec.at_phase.size(), 5u);

    const auto data = [](const Population& pop, const char* name) { return pop.channel(name)->data; };
    const std::vector<double> no_cut(n, 0.0), no_flip(n * total, 0.0);
    for (std::size_t phase = 0; phase < 5; ++phase) {
      SCOPED_TRACE(testing::Message() << "phase " << phase);
      const Population& seen = rec.at_phase[phase];
      EXPECT_EQ(seen.positions, before.positions);
      EXPECT_EQ(seen.fitness, before.fitness);
      EXPECT_EQ(seen.roles, before.roles);
      EXPECT_EQ(data(seen, "chromosome"), data(before, "chromosome"));
      // 0 selection, 1 crossover, 2 mutation, 3 evaluate, 4 replacement
      EXPECT_EQ(data(seen, "parents"), data(phase < 1 ? before : after, "parents"));
      EXPECT_EQ(data(seen, "crossover_point"),
                phase == 0 ? data(before, "crossover_point")
                           : phase == 1 ? no_cut : data(after, "crossover_point"));
      EXPECT_EQ(data(seen, "mutated_bits"),
                phase == 0 ? data(before, "mutated_bits") : phase < 3 ? no_flip : data(after, "mutated_bits"));
    }

    const auto old_bits = data(before, "chromosome"), new_bits = data(after, "chromosome");
    const auto parents = data(after, "parents"), cuts = data(after, "crossover_point");
    const auto flips = data(after, "mutated_bits");
    double worst_elite = -INF, best_other = INF;
    std::size_t elites = 0;
    for (std::size_t i = 0; i < n; ++i) {
      const auto first = static_cast<std::size_t>(parents[i * 2]);
      const auto second = static_cast<std::size_t>(parents[i * 2 + 1]);
      const auto cut = static_cast<std::size_t>(cuts[i]);
      ASSERT_LT(first, n);
      ASSERT_LT(second, n);
      ASSERT_LT(cut, total);
      const bool elite = after.roles[i] == 0;
      if (elite) {
        ++elites;
        worst_elite = std::max(worst_elite, before.fitness[i]);
        EXPECT_EQ(first, i);
        EXPECT_EQ(second, i);
        EXPECT_EQ(cut, 0u);
      } else {
        best_other = std::min(best_other, before.fitness[i]);
        ++(cut > 0 ? crossed : copied);
      }
      std::vector<std::uint8_t> chromosome(total);
      for (std::size_t b = 0; b < total; ++b) {
        const std::size_t source = cut > 0 && b >= cut ? second : first;
        const bool flip = flips[i * total + b] == 1.0;
        const bool bit = (old_bits[source * total + b] == 1.0) != flip;
        EXPECT_EQ(new_bits[i * total + b], bit ? 1.0 : 0.0) << "agent " << i << " bit " << b;
        chromosome[b] = bit ? 1 : 0;
        if (flip) {
          EXPECT_FALSE(elite);
          ++flipped;
        }
      }
      std::vector<double> x(dims);
      for (std::size_t d = 0; d < dims; ++d) {
        x[d] = Ga::decode(&chromosome[d * bits], bits, problem.lower()[d], problem.upper()[d]);
        EXPECT_EQ(after.positions[i * dims + d], x[d]);
      }
      EXPECT_EQ(after.fitness[i], problem.evaluate(x));
    }
    EXPECT_EQ(elites, elitism);
    EXPECT_LE(worst_elite, best_other);
  }
  EXPECT_GT(crossed, 0u);
  EXPECT_GT(copied, 0u);
  EXPECT_GT(flipped, 0u);
}

TEST(Ga, NanObjectiveNeverWins) {
  const ContinuousProblem problem("half nan", {-5.0, -5.0}, {5.0, 5.0}, [](const std::vector<double>& x) {
    return x[0] > 0 ? std::numeric_limits<double>::quiet_NaN() : x[0] * x[0] + x[1] * x[1];
  });
  Ga ga;
  ga.initialize(problem, {}, 1);
  for (int i = 0; i < 50; ++i) {
    ga.step();
    for (double f : ga.population().fitness) EXPECT_FALSE(std::isnan(f));
  }
  EXPECT_TRUE(std::isfinite(ga.best().fitness));
  EXPECT_LE(ga.best().position[0], 0.0);
}

TEST(Ga, RunsWhenNoValueIsFinite) {
  for (double value : {INF, std::numeric_limits<double>::quiet_NaN()}) {
    const ContinuousProblem problem("hopeless", {2.0, 2.0}, {5.0, 5.0},
                                    [value](const std::vector<double>&) { return value; });
    Ga ga;
    ga.initialize(problem, {}, 1);
    for (int i = 0; i < 10; ++i) ga.step();
    const Population pop = ga.population();
    for (double f : pop.fitness) EXPECT_EQ(f, INF);
    for (double x : pop.positions) EXPECT_TRUE(x >= 2.0 && x <= 5.0) << x;
    EXPECT_EQ(ga.best().fitness, INF);
    ASSERT_EQ(ga.best().position.size(), 2u);
    for (double x : ga.best().position) EXPECT_TRUE(x >= 2.0 && x <= 5.0) << x;
  }
}

TEST(Ga, Deterministic) {
  Ga a, b, c;
  a.initialize(benchmarks::rastrigin(), {}, 5);
  b.initialize(benchmarks::rastrigin(), {}, 5);
  c.initialize(benchmarks::rastrigin(), {}, 6);
  for (int i = 0; i < 20; ++i) {
    a.step();
    b.step();
    c.step();
  }
  const Population pa = a.population(), pb = b.population(), pc = c.population();
  EXPECT_EQ(pa.channel("chromosome")->data, pb.channel("chromosome")->data);
  EXPECT_NE(pa.channel("chromosome")->data, pc.channel("chromosome")->data);
}

TEST(Ga, UseBeforeInitializeThrows) {
  Ga ga;
  EXPECT_THROW(ga.best(), std::logic_error);
  EXPECT_THROW(ga.population(), std::logic_error);
  EXPECT_THROW(ga.step(), std::logic_error);
}
