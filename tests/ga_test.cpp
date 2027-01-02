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
#include "support/breeding_hash.hpp"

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

// The operator tests below compare a sample mean with its exact expectation. The tolerance is five standard errors,
// computed from the sample size and the known distribution, so a correct operator misses it in about one
// comparison in a million.
double tolerance(double variance, std::size_t samples) {
  return 5.0 * std::sqrt(variance / static_cast<double>(samples));
}

double mean(const std::vector<double>& v) {
  double sum = 0.0;
  for (double x : v) sum += x;
  return sum / static_cast<double>(v.size());
}

// One agent channel after one step of 1000 agents without elites, so every row is a child.
std::vector<double> channel_after_step(const char* channel, const char* param, double value, std::size_t bits) {
  Ga ga;
  ga.initialize(benchmarks::sphere(2),
                Params().set("population_size", 1000).set("elitism", 0)
                    .set("bits_per_dimension", static_cast<double>(bits)).set(param, value), 1);
  ga.step();
  return ga.population().channel(channel)->data;
}

}  // namespace

TEST(Ga, DecodeExtremes) {
  for (std::size_t count : {std::size_t{4}, std::size_t{32}}) {
    const std::vector<std::uint8_t> zeros(count, 0), ones(count, 1);
    std::vector<std::uint8_t> first(count, 0);  // the largest number in Gray code
    first[0] = 1;
    for (const bool gray : {false, true}) {
      const std::uint8_t* largest = gray ? first.data() : ones.data();
      EXPECT_EQ(Ga::decode(zeros.data(), count, -5.12, 5.12, gray), -5.12);
      EXPECT_EQ(Ga::decode(largest, count, -5.12, 5.12, gray), 5.12);
      // Here lo + (hi - lo) rounds away from hi.
      EXPECT_EQ(Ga::decode(largest, count, -1e17, 1.0, gray), 1.0);
      // The widest range a ContinuousProblem accepts.
      const double half = std::numeric_limits<double>::max() / 2;
      EXPECT_EQ(Ga::decode(zeros.data(), count, -half, half, gray), -half);
      EXPECT_EQ(Ga::decode(largest, count, -half, half, gray), half);
    }
  }
}

TEST(Ga, DecodeReadsMostSignificantBitFirst) {
  const std::vector<std::uint8_t> eight = {1, 0, 0, 0}, one = {0, 0, 0, 1};
  EXPECT_DOUBLE_EQ(Ga::decode(eight.data(), 4, 0.0, 15.0, false), 8.0);
  EXPECT_DOUBLE_EQ(Ga::decode(one.data(), 4, 0.0, 15.0, false), 1.0);
  EXPECT_DOUBLE_EQ(Ga::decode(one.data(), 4, 0.0, 15.0, true), 1.0);
}

TEST(Ga, GrayNeighboursDifferInOneBit) {
  const std::size_t count = 10;
  std::vector<std::vector<std::uint8_t>> word_of(1u << count);  // the bits that stand for each number
  for (std::size_t w = 0; w < word_of.size(); ++w) {
    std::vector<std::uint8_t> bits(count);
    for (std::size_t b = 0; b < count; ++b) bits[b] = w >> (count - 1 - b) & 1;
    const double value = Ga::decode(bits.data(), count, 0.0, 1023.0, true);
    const auto number = static_cast<std::size_t>(std::lround(value));
    ASSERT_EQ(value, static_cast<double>(number));
    ASSERT_TRUE(word_of.at(number).empty()) << "two words for " << number;
    word_of[number] = bits;
  }
  for (std::size_t v = 1; v < word_of.size(); ++v) {
    int differ = 0;
    for (std::size_t b = 0; b < count; ++b) differ += word_of[v][b] != word_of[v - 1][b];
    EXPECT_EQ(differ, 1) << v - 1 << " and " << v;
  }
}

TEST(Ga, DecodeRejectsUnsupportedBitCounts) {
  const std::vector<std::uint8_t> bits(33, 1);
  EXPECT_THROW(Ga::decode(bits.data(), 0, 0.0, 1.0, true), std::invalid_argument);
  EXPECT_THROW(Ga::decode(bits.data(), 33, 0.0, 1.0, true), std::invalid_argument);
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
void expect_observer_can_rebuild_every_child(bool gray) {
  const std::size_t n = 12, dims = 2, bits = 8, total = dims * bits, elitism = 3;
  const auto problem = benchmarks::rastrigin(dims);
  Ga ga;
  ga.initialize(problem, Params().set("population_size", 12).set("bits_per_dimension", 8).set("elitism", 3)
                             .set("mutation_rate", 0.1).set("crossover_rate", 0.7)
                             .set("gray_code", gray ? 1 : 0), 5);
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
        x[d] = Ga::decode(&chromosome[d * bits], bits, problem.lower()[d], problem.upper()[d], gray);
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

TEST(Ga, ObserverCanRebuildEveryChild) {
  for (const bool gray : {false, true}) {
    SCOPED_TRACE(gray ? "Gray code" : "plain binary");
    expect_observer_can_rebuild_every_child(gray);
  }
}

TEST(Ga, TournamentSizeSetsSelectionPressure) {
  const std::size_t n = 1000;
  for (int size : {2, 10}) {
    Ga ga;
    ga.initialize(benchmarks::sphere(2),
                  Params().set("population_size", 1000).set("elitism", 0).set("tournament_size", size), 1);
    std::vector<double> sorted = ga.population().fitness;
    const std::vector<double> fitness = sorted;
    std::sort(sorted.begin(), sorted.end());
    ga.step();
    const auto parents = ga.population().channel("parents")->data;

    // The winner's rank (0 is the best) is the lowest of `size` uniform draws: P(rank >= r) = ((n - r) / n)^size.
    double expected = 0.0, square = 0.0;
    for (std::size_t r = 1; r < n; ++r) {
      const double at_least = std::pow(static_cast<double>(n - r) / static_cast<double>(n), size);
      expected += at_least;
      square += static_cast<double>(2 * r - 1) * at_least;
    }
    for (std::size_t which : {std::size_t{0}, std::size_t{1}}) {
      SCOPED_TRACE(testing::Message() << "tournament_size " << size << " parent " << which + 1);
      std::vector<double> ranks;
      for (std::size_t i = 0; i < n; ++i) {
        const double f = fitness[static_cast<std::size_t>(parents[i * 2 + which])];
        ranks.push_back(static_cast<double>(std::lower_bound(sorted.begin(), sorted.end(), f) - sorted.begin()));
      }
      EXPECT_NEAR(mean(ranks), expected, tolerance(square - expected * expected, n));
    }
  }
}

TEST(Ga, CutIsUniformOverEveryInnerPosition) {
  const std::size_t total = 8;
  std::vector<std::size_t> seen(total, 0);
  for (double cut : channel_after_step("crossover_point", "crossover_rate", 1.0, total / 2)) {
    ASSERT_TRUE(cut >= 0.0 && cut < static_cast<double>(total)) << cut;
    ++seen[static_cast<std::size_t>(cut)];
  }
  EXPECT_EQ(seen[0], 0u);
  const double p = 1.0 / static_cast<double>(total - 1);
  for (std::size_t cut = 1; cut < total; ++cut) {
    EXPECT_GT(seen[cut], 0u) << "cut " << cut;
    EXPECT_NEAR(static_cast<double>(seen[cut]) / 1000.0, p, tolerance(p * (1.0 - p), 1000)) << "cut " << cut;
  }
}

TEST(Ga, CrossoverRateSetsShareOfCrossedChildren) {
  for (double rate : {0.0, 0.3}) {
    std::vector<double> crossed;
    for (double cut : channel_after_step("crossover_point", "crossover_rate", rate, 16)) {
      crossed.push_back(cut > 0.0 ? 1.0 : 0.0);
    }
    // At rate 0 the tolerance is 0: no child may be crossed.
    EXPECT_NEAR(mean(crossed), rate, tolerance(rate * (1.0 - rate), crossed.size())) << "rate " << rate;
  }
}

TEST(Ga, MutationRateSetsShareOfFlippedBits) {
  for (double rate : {0.0, 0.1, 1.0}) {
    const auto flips = channel_after_step("mutated_bits", "mutation_rate", rate, 16);
    // At rates 0 and 1 the tolerance is 0: no bit or every bit flips.
    EXPECT_NEAR(mean(flips), rate, tolerance(rate * (1.0 - rate), flips.size())) << "rate " << rate;
  }
}

TEST(Ga, DefaultMutationRateIsThreeOverBits) {
  for (std::size_t bits : {std::size_t{4}, std::size_t{16}}) {
    const auto hash = [bits](const Params& rate) {
      Ga ga;
      ga.initialize(benchmarks::rastrigin(3), Params(rate).set("bits_per_dimension", static_cast<double>(bits)), 7);
      for (int i = 0; i < 50; ++i) ga.step();
      return ethorithm_test::breeding_hash(ga.population());
    };
    EXPECT_EQ(hash({}), hash(Params().set("mutation_rate", 3.0 / static_cast<double>(3 * bits)))) << bits;
    EXPECT_EQ(hash({}), hash(Params().set("mutation_rate", -1))) << bits;
    EXPECT_NE(hash({}), hash(Params().set("mutation_rate", 0.01))) << bits;
  }
}

TEST(Ga, RefusesOtherNegativeMutationRates) {
  Ga ga;
  for (double rate : {-0.5, -1e-300}) {
    EXPECT_THROW(ga.initialize(benchmarks::sphere(), Params().set("mutation_rate", rate), 1), std::invalid_argument);
  }
}

TEST(Ga, EqualFitnessKeepsLowestRows) {
  const ContinuousProblem flat("flat", {-1.0}, {1.0}, [](const std::vector<double>&) { return 1.0; });
  Ga ga;
  ga.initialize(flat, Params().set("population_size", 10).set("elitism", 3), 1);
  for (int s = 0; s < 5; ++s) {
    ga.step();
    EXPECT_EQ(ga.population().roles, (std::vector<std::uint8_t>{0, 0, 0, 1, 1, 1, 1, 1, 1, 1}));
  }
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

// f(x) = (x - 0.502)^2 on [0, 1]. Just below 0.5 the plain bits are 0111..., just above it 1000...: a population on the
// wrong side would have to flip many bits at once, and never leaves, however long it runs.
TEST(Ga, GrayCodeDoesNotGetStuckBesideAMinimum) {
  const ContinuousProblem parabola("parabola", {0.0}, {1.0},
                                   [](const std::vector<double>& x) { return (x[0] - 0.502) * (x[0] - 0.502); });
  const auto stuck = [&parabola](const Params& params) {
    int count = 0;
    for (Seed seed = 1; seed <= 100; ++seed) {
      Ga ga;
      ga.initialize(parabola, params, seed);
      for (int i = 0; i < 1000; ++i) ga.step();
      count += std::fabs(ga.best().position[0] - 0.502) > 0.001;
    }
    return count;
  };
  EXPECT_EQ(stuck({}), 0);
  EXPECT_EQ(stuck(Params().set("mutation_rate", 0.01)), 0);  // not only because the default rate is higher
  EXPECT_GT(stuck(Params().set("mutation_rate", 0.01).set("gray_code", 0)), 10);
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

// Pinned on 64-bit x86 Linux only: elsewhere, also on Linux for ARM, a compiler may fuse a multiplication and an
// addition in decode().
#if defined(__linux__) && defined(__x86_64__)
TEST(Ga, ResultsAreBitIdentical) {
  enum Kind { OLD_DEFAULTS, CUSTOM, DEFAULTS };
  struct Golden { Kind kind; Seed seed; double best; std::uint64_t hash; };
  // The first rows are the results of v0.10.0 with its default parameters.
  const Golden golden[] = {
      {OLD_DEFAULTS, 1, 1.2207403787600855e-08, 14267065050689802999ull},
      {OLD_DEFAULTS, 2, 1.2207403787600855e-08, 11641130054171577350ull},
      {CUSTOM, 1, 0.00080628681276432429, 17962155826654222559ull},
      {CUSTOM, 2, 0.00080628681276432429, 2475199002700627786ull},
      {DEFAULTS, 1, 1.2329477825433843e-06, 10535163470361600486ull},
      {DEFAULTS, 2, 9.3386638974830119e-06, 6833121168791847931ull},
  };
  for (const Golden& g : golden) {
    SCOPED_TRACE(testing::Message() << "kind " << g.kind << " seed " << g.seed);
    Params params;
    if (g.kind == OLD_DEFAULTS) params.set("mutation_rate", 0.01).set("gray_code", 0);
    if (g.kind == CUSTOM) {
      params.set("population_size", 30).set("bits_per_dimension", 8).set("crossover_rate", 0.7)
          .set("mutation_rate", 0.05).set("tournament_size", 2).set("elitism", 3).set("gray_code", 0);
    }
    Ga ga;
    ga.initialize(benchmarks::sphere(), params, g.seed);
    for (int i = 0; i < 100; ++i) ga.step();
    EXPECT_EQ(ga.best().fitness, g.best);
    EXPECT_EQ(ethorithm_test::breeding_hash(ga.population()), g.hash);
  }
}
#endif

TEST(Ga, DecodeRefusesBadInput) {
  const std::uint8_t good[2] = {0, 1};
  const std::uint8_t bad[2] = {0, 7};
  const double max = std::numeric_limits<double>::max();
  EXPECT_THROW(Ga::decode(bad, 2, 0.0, 1.0, true), std::invalid_argument);
  EXPECT_THROW(Ga::decode(good, 2, 1.0, 0.0, true), std::invalid_argument);
  EXPECT_THROW(Ga::decode(good, 2, std::nan(""), 1.0, true), std::invalid_argument);
  EXPECT_THROW(Ga::decode(good, 2, 0.0, INF, true), std::invalid_argument);
  EXPECT_THROW(Ga::decode(good, 2, -max, max, true), std::invalid_argument);
  EXPECT_EQ(Ga::decode(good, 2, 2.0, 2.0, true), 2.0);
}
