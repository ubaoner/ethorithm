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

#include "ethorithm/algorithms/ga_binary.hpp"
#include "ethorithm/observer.hpp"
#include "support/breeding_hash.hpp"
#include "support/van.hpp"

using namespace ethorithm;

namespace {

constexpr double INF = std::numeric_limits<double>::infinity();

// The most valuable load that the van can carry; every overweight load costs more than any legal one.
BinaryProblem van() {
  return BinaryProblem("van", ethorithm_test::VAN_WEIGHTS.size(), [](const BinaryProblem::Choices& x) {
    std::int64_t weight = 0;
    double value = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
      if (!x[i]) continue;
      weight += ethorithm_test::VAN_WEIGHTS[i];
      value += ethorithm_test::VAN_VALUES[i];
    }
    return weight <= ethorithm_test::VAN_LIMIT ? 0.0 - value : 1.0;
  });
}

// Every snapshot an observer can take during one step.
class SnapshotRecorder : public Observer {
 public:
  void on_phase(std::string_view, const OptimizerBase& o) override { at_phase.push_back(o.population()); }
  std::vector<Population> at_phase;
};

}  // namespace

// Whole-number scores and exact random draws: no rounding anywhere, so these hold on every platform.
TEST(GaBinary, ResultsArePinned) {
  struct Golden { bool old; Seed seed; double start; double best; std::uint64_t hash; };
  // The old rows, with mutation_rate 0.05, are the results of v0.10.0 with its default parameters.
  const Golden golden[] = {{true, 1, -93.0, -102.0, 2360837076143968954ull},
                           {true, 2, -97.0, -100.0, 12133266022840831885ull},
                           {true, 4, -91.0, -99.0, 15386238034256276468ull},
                           {false, 1, -93.0, -102.0, 1838160250286867497ull},
                           {false, 2, -97.0, -100.0, 15792765574319207757ull},
                           {false, 4, -91.0, -102.0, 754083729911607047ull}};
  for (const Golden& g : golden) {
    SCOPED_TRACE(testing::Message() << (g.old ? "mutation_rate 0.05" : "default") << " seed " << g.seed);
    GaBinary ga;
    ga.initialize(van(), g.old ? Params().set("mutation_rate", 0.05) : Params(), g.seed);
    EXPECT_EQ(ga.best().fitness, g.start);
    for (int i = 0; i < 100; ++i) ga.step();
    EXPECT_EQ(ga.best().fitness, g.best);
    EXPECT_EQ(ethorithm_test::breeding_hash(ga.population()), g.hash);
  }
}

TEST(GaBinary, DefaultMutationRateIsOneOverChoices) {
  const auto hash = [](const Params& params) {
    GaBinary ga;
    ga.initialize(van(), params, 7);
    for (int i = 0; i < 50; ++i) ga.step();
    return ethorithm_test::breeding_hash(ga.population());
  };
  EXPECT_EQ(hash({}), hash(Params().set("mutation_rate", 1.0 / 12)));
  EXPECT_EQ(hash({}), hash(Params().set("mutation_rate", -1)));
  EXPECT_NE(hash({}), hash(Params().set("mutation_rate", 0.05)));
}

// 0 is a rate like any other, so it cannot stand for "automatic".
TEST(GaBinary, MutationRateZeroFlipsNothing) {
  GaBinary ga;
  ga.initialize(van(), Params().set("mutation_rate", 0), 1);
  for (int i = 0; i < 20; ++i) {
    ga.step();
    const Population pop = ga.population();
    for (double flipped : pop.channel("mutated_bits")->data) ASSERT_EQ(flipped, 0.0);
  }
}

TEST(GaBinary, RefusesOtherNegativeMutationRates) {
  for (double rate : {-0.5, -0.05, -1e-300}) {
    GaBinary ga;
    try {
      ga.initialize(van(), Params().set("mutation_rate", rate), 1);
      FAIL() << "mutation_rate " << rate << " was accepted";
    } catch (const std::invalid_argument& e) {
      EXPECT_EQ(std::string(e.what()).rfind("mutation_rate", 0), 0u) << e.what();
    }
    EXPECT_FALSE(ga.initialized());
  }
}

// A fixed rate of 0.05 flips 10 of 200 choices in every child, which destroys good answers as fast as it finds them.
TEST(GaBinary, DefaultMutationRateSuitsManyChoices) {
  const std::size_t n = 200;
  const BinaryProblem match("match the hidden bits", n, [](const BinaryProblem::Choices& x) {
    double wrong = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) wrong += (x[i] != 0) != (i * i % 7 < 3) ? 1.0 : 0.0;
    return wrong;
  });
  for (Seed seed = 1; seed <= 5; ++seed) {
    GaBinary fixed, automatic;
    fixed.initialize(match, Params().set("mutation_rate", 0.05), seed);
    automatic.initialize(match, {}, seed);
    for (int i = 0; i < 1000; ++i) {
      fixed.step();
      automatic.step();
    }
    EXPECT_EQ(automatic.best().fitness, 0.0) << "seed " << seed;
    EXPECT_GT(fixed.best().fitness, 5.0) << "seed " << seed;
  }
}

TEST(GaBinary, OneChoice) {
  GaBinary ga;
  ga.initialize(BinaryProblem("switch", 1, [](const BinaryProblem::Choices& x) { return x[0] ? 0.0 : 1.0; }), {}, 1);
  for (int i = 0; i < 20; ++i) ASSERT_NO_THROW(ga.step());
  EXPECT_EQ(ga.best().fitness, 0.0);
  EXPECT_EQ(ga.best().position, (std::vector<double>{1.0}));
  const Population pop = ga.population();  // channel() points into it, so it needs a name
  for (double cut : pop.channel("crossover_point")->data) EXPECT_EQ(cut, 0.0);
}

TEST(GaBinary, OneGenePerChoice) {
  GaBinary ga;
  ga.initialize(van(), {}, 1);
  const auto check = [&ga] {
    const Population pop = ga.population();
    EXPECT_EQ(pop.dimensions, 12u);
    const auto expect_channel = [&](const char* name, std::size_t stride) {
      const Channel* c = pop.channel(name);
      ASSERT_NE(c, nullptr) << name;
      EXPECT_EQ(c->scope, ChannelScope::Agent) << name;
      EXPECT_EQ(c->stride, stride) << name;
      EXPECT_EQ(c->data.size(), pop.size() * stride) << name;
    };
    expect_channel("chromosome", 12);
    expect_channel("mutated_bits", 12);
    expect_channel("parents", 2);
    expect_channel("crossover_point", 1);
    ASSERT_NE(pop.channel("chromosome"), nullptr);
    EXPECT_EQ(pop.positions, pop.channel("chromosome")->data);
    for (double x : pop.positions) EXPECT_TRUE(x == 0.0 || x == 1.0) << x;
    EXPECT_EQ(pop.role_names, (std::vector<std::string>{"elite", "offspring"}));
  };
  check();
  for (int i = 0; i < 3; ++i) ga.step();
  check();
  ga.set_explain(true);
  ga.step();
  check();
}

// Until `replacement` has run, an observer sees the old population next to the family tree of the new one, and
// can build every child from the two. Nothing it reads is left over from the step before.
TEST(GaBinary, ObserverCanRebuildEveryChild) {
  const std::size_t n = 12, total = 12, elitism = 3;
  const auto problem = van();
  GaBinary ga;
  ga.initialize(problem, Params().set("population_size", 12).set("elitism", 3).set("mutation_rate", 0.1)
                             .set("crossover_rate", 0.7), 5);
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
      BinaryProblem::Choices child(total);
      for (std::size_t b = 0; b < total; ++b) {
        const std::size_t source = cut > 0 && b >= cut ? second : first;
        const bool flip = flips[i * total + b] == 1.0;
        const bool bit = (old_bits[source * total + b] == 1.0) != flip;
        EXPECT_EQ(new_bits[i * total + b], bit ? 1.0 : 0.0) << "agent " << i << " bit " << b;
        EXPECT_EQ(after.positions[i * total + b], bit ? 1.0 : 0.0) << "agent " << i << " bit " << b;
        child[b] = bit ? 1 : 0;
        if (flip) {
          EXPECT_FALSE(elite);
          ++flipped;
        }
      }
      EXPECT_EQ(after.fitness[i], problem.evaluate(child));
    }
    EXPECT_EQ(elites, elitism);
    EXPECT_LE(worst_elite, best_other);
  }
  EXPECT_GT(crossed, 0u);
  EXPECT_GT(copied, 0u);
  EXPECT_GT(flipped, 0u);
}

TEST(GaBinary, EvaluationCount) {
  GaBinary ga;
  ga.initialize(van(), {}, 1);
  EXPECT_EQ(ga.evaluations(), 40u);
  for (int i = 0; i < 10; ++i) ga.step();
  EXPECT_EQ(ga.evaluations(), 430u);
}

TEST(GaBinary, NanScoreNeverWins) {
  const BinaryProblem problem("half nan", 8, [](const BinaryProblem::Choices& x) {
    if (x[0]) return std::numeric_limits<double>::quiet_NaN();
    return static_cast<double>(std::count(x.begin(), x.end(), 1));
  });
  GaBinary ga;
  ga.initialize(problem, {}, 1);
  for (int i = 0; i < 50; ++i) {
    ga.step();
    for (double f : ga.population().fitness) EXPECT_FALSE(std::isnan(f));
  }
  EXPECT_TRUE(std::isfinite(ga.best().fitness));
  EXPECT_EQ(ga.best().position[0], 0.0);
}

TEST(GaBinary, RunsWhenNoScoreIsFinite) {
  for (double value : {INF, std::numeric_limits<double>::quiet_NaN()}) {
    const BinaryProblem problem("hopeless", 8, [value](const BinaryProblem::Choices&) { return value; });
    GaBinary ga;
    ga.initialize(problem, {}, 1);
    for (int i = 0; i < 10; ++i) ga.step();
    for (double f : ga.population().fitness) EXPECT_EQ(f, INF);
    EXPECT_EQ(ga.best().fitness, INF);
    ASSERT_EQ(ga.best().position.size(), 8u);
    for (double x : ga.best().position) EXPECT_TRUE(x == 0.0 || x == 1.0) << x;
  }
}

TEST(GaBinary, ElitismTooLargeThrows) {
  GaBinary ga;
  try {
    ga.initialize(van(), Params().set("population_size", 4).set("elitism", 4), 1);
    FAIL() << "elitism 4 of 4 was accepted";
  } catch (const std::invalid_argument& e) {
    EXPECT_NE(std::string(e.what()).find("elitism"), std::string::npos) << e.what();
  }
  EXPECT_FALSE(ga.initialized());
}

TEST(GaBinary, ScoreThatThrowsInAStepKeepsThePopulation) {
  int calls = 0;
  const BinaryProblem problem("fails once", 8, [&calls](const BinaryProblem::Choices& x) {
    if (++calls == 60) throw std::runtime_error("score failed");
    return static_cast<double>(std::count(x.begin(), x.end(), 1));
  });
  GaBinary ga;
  ga.initialize(problem, {}, 1);
  const Population before = ga.population();
  EXPECT_THROW(ga.step(), std::runtime_error);
  EXPECT_EQ(ga.population().positions, before.positions);
  EXPECT_EQ(ga.population().fitness, before.fitness);
  EXPECT_NO_THROW(ga.step());
}

TEST(GaBinary, UseBeforeInitializeThrows) {
  GaBinary ga;
  EXPECT_THROW(ga.best(), std::logic_error);
  EXPECT_THROW(ga.population(), std::logic_error);
  EXPECT_THROW(ga.step(), std::logic_error);
}
