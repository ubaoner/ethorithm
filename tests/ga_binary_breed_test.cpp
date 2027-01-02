// GaBinary::breed_from and child_of: the next generation from parents that someone chose.
#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ethorithm/algorithms/ga_binary.hpp"
#include "ethorithm/observer.hpp"
#include "ethorithm/problems/knapsack.hpp"
#include "support/breeding_hash.hpp"
#include "support/failing_allocation.hpp"
#include "support/van.hpp"

using namespace ethorithm;
using ethorithm::testing::allocations_before_failure;

namespace {

BinaryProblem van() {
  return knapsack_problem(ethorithm_test::VAN_WEIGHTS, ethorithm_test::VAN_VALUES, ethorithm_test::VAN_LIMIT);
}

// Every snapshot an observer can take during one generation.
class Recorder : public Observer {
 public:
  void on_phase(std::string_view phase, const OptimizerBase& o) override {
    phases.push_back(phase);
    at_phase.push_back(o.population());
  }
  void on_iteration_end(const OptimizerBase& o) override { ended_at.push_back(o.iteration()); }
  std::vector<std::string_view> phases;
  std::vector<Population> at_phase;
  std::vector<std::size_t> ended_at;
};

// Whole numbers, and no two choices count alike, so most children score differently.
double weighted_count(const BinaryProblem::Choices& x) {
  double total = 0.0;
  for (std::size_t i = 0; i < x.size(); ++i) total += x[i] ? static_cast<double>(i + 1) : 0.0;
  return total;
}

std::vector<double> data_of(const Population& pop, const char* name) { return pop.channel(name)->data; }

// One individual's bits.
BinaryProblem::Choices row_of(const Population& pop, std::size_t row) {
  const std::size_t n = pop.dimensions;
  BinaryProblem::Choices bits(n);
  for (std::size_t b = 0; b < n; ++b) bits[b] = pop.positions[row * n + b] == 1.0 ? 1 : 0;
  return bits;
}

std::size_t find_row(const Population& pop, const BinaryProblem::Choices& bits) {
  for (std::size_t i = 0; i < pop.size(); ++i) {
    if (row_of(pop, i) == bits) return i;
  }
  throw std::runtime_error("no such individual in the population");
}

// Six choices and 200 individuals, among them all zeros and all ones: between those two, a cut shows in the child.
struct ZerosAndOnes {
  explicit ZerosAndOnes(double mutation_rate = 0.0) {
    ga.initialize(BinaryProblem("six", 6, weighted_count),
                  Params().set("population_size", 200).set("mutation_rate", mutation_rate), 1);
    zeros = find_row(ga.population(), BinaryProblem::Choices(6, 0));
    ones = find_row(ga.population(), BinaryProblem::Choices(6, 1));
  }
  GaBinary ga;
  std::size_t zeros = 0, ones = 0;
};

// Everything a caller can see of a run. The random state shows in what the run does next.
void expect_same_run(const GaBinary& a, const GaBinary& b) {
  const Population pa = a.population(), pb = b.population();
  EXPECT_EQ(pa.positions, pb.positions);
  EXPECT_EQ(pa.fitness, pb.fitness);
  EXPECT_EQ(pa.roles, pb.roles);
  for (const char* name : {"chromosome", "parents", "crossover_point", "mutated_bits"}) {
    EXPECT_EQ(data_of(pa, name), data_of(pb, name)) << name;
  }
  EXPECT_EQ(a.best().position, b.best().position);
  EXPECT_EQ(a.best().fitness, b.best().fitness);
  EXPECT_EQ(a.iteration(), b.iteration());
  EXPECT_EQ(a.evaluations(), b.evaluations());
}

// The message of the std::invalid_argument that `call` throws.
template <class Call>
std::string refusal(Call call) {
  try {
    call();
  } catch (const std::invalid_argument& e) {
    return e.what();
  }
  return "nothing was refused";
}

}  // namespace

TEST(GaBinaryBreed, ChildOfShowsTheCut) {
  const ZerosAndOnes run;
  using Bits = BinaryProblem::Choices;
  EXPECT_EQ(run.ga.child_of(run.zeros, run.ones, 0), (Bits{0, 0, 0, 0, 0, 0}));  // no crossover
  EXPECT_EQ(run.ga.child_of(run.zeros, run.ones, 1), (Bits{0, 1, 1, 1, 1, 1}));
  EXPECT_EQ(run.ga.child_of(run.zeros, run.ones, 4), (Bits{0, 0, 0, 0, 1, 1}));
  EXPECT_EQ(run.ga.child_of(run.zeros, run.ones, 5), (Bits{0, 0, 0, 0, 0, 1}));
  EXPECT_EQ(run.ga.child_of(run.ones, run.zeros, 4), (Bits{1, 1, 1, 1, 0, 0}));
  EXPECT_EQ(run.ga.child_of(run.ones, run.ones, 3), (Bits{1, 1, 1, 1, 1, 1}));
}

TEST(GaBinaryBreed, ChildOfChangesNothing) {
  GaBinary asked, left_alone;
  asked.initialize(van(), {}, 1);
  left_alone.initialize(van(), {}, 1);
  for (std::size_t cut = 0; cut < 12; ++cut) asked.child_of(3, 7, cut);
  EXPECT_EQ(asked.evaluations(), 40u);
  expect_same_run(asked, left_alone);
  asked.step();
  left_alone.step();
  expect_same_run(asked, left_alone);
}

// Without mutation, every child of all zeros and all ones is one block of each, split at its cut.
TEST(GaBinaryBreed, EveryChildHasTwoDifferentPicksAndACut) {
  ZerosAndOnes run;
  run.ga.breed_from({run.zeros, run.ones});
  const Population pop = run.ga.population();
  const auto parents = data_of(pop, "parents"), cuts = data_of(pop, "crossover_point");
  std::vector<std::size_t> cut_count(6, 0);
  std::size_t zeros_first = 0;
  for (std::size_t i = 0; i < pop.size(); ++i) {
    const auto first = static_cast<std::size_t>(parents[i * 2]), second = static_cast<std::size_t>(parents[i * 2 + 1]);
    ASSERT_TRUE((first == run.zeros && second == run.ones) || (first == run.ones && second == run.zeros)) << i;
    if (first == run.zeros) ++zeros_first;
    const auto cut = static_cast<std::size_t>(cuts[i]);
    ASSERT_GE(cut, 1u);
    ASSERT_LE(cut, 5u);
    ++cut_count[cut];
    BinaryProblem::Choices expected(6, first == run.ones ? 1 : 0);
    std::fill(expected.begin() + static_cast<std::ptrdiff_t>(cut), expected.end(), second == run.ones ? 1 : 0);
    EXPECT_EQ(row_of(pop, i), expected) << i;
    EXPECT_EQ(pop.fitness[i], weighted_count(expected)) << i;
    EXPECT_EQ(pop.roles[i], 1) << i;
  }
  EXPECT_GT(zeros_first, 0u);
  EXPECT_LT(zeros_first, pop.size());
  for (std::size_t cut = 1; cut < 6; ++cut) EXPECT_GT(cut_count[cut], 0u) << cut;
  EXPECT_EQ(data_of(pop, "mutated_bits"), std::vector<double>(200 * 6, 0.0));
  EXPECT_EQ(run.ga.iteration(), 1u);
  EXPECT_EQ(run.ga.evaluations(), 400u);
}

TEST(GaBinaryBreed, EveryPickBecomesAParent) {
  GaBinary ga;
  ga.initialize(van(), Params().set("population_size", 200), 1);
  const std::vector<std::size_t> picks = {190, 4, 17, 60};
  ga.breed_from(picks);
  const auto parents = data_of(ga.population(), "parents");
  for (std::size_t side = 0; side < 2; ++side) {
    std::vector<std::size_t> used;
    for (std::size_t i = 0; i < 200; ++i) {
      EXPECT_NE(parents[i * 2], parents[i * 2 + 1]) << i;
      used.push_back(static_cast<std::size_t>(parents[i * 2 + side]));
    }
    for (std::size_t pick : picks) EXPECT_NE(std::count(used.begin(), used.end(), pick), 0) << pick;
    EXPECT_TRUE(std::all_of(used.begin(), used.end(), [&picks](std::size_t row) {
      return std::find(picks.begin(), picks.end(), row) != picks.end();
    }));
  }
}

TEST(GaBinaryBreed, CrossoverRateAndElitismDoNotApply) {
  GaBinary ga;
  ga.initialize(van(), Params().set("crossover_rate", 0.0).set("elitism", 10), 1);
  ga.breed_from({0, 1});
  const Population pop = ga.population();
  for (double cut : data_of(pop, "crossover_point")) EXPECT_GT(cut, 0.0);
  EXPECT_EQ(pop.roles, std::vector<std::uint8_t>(40, 1));
}

TEST(GaBinaryBreed, MutationRateApplies) {
  ZerosAndOnes run(1.0);
  run.ga.breed_from({run.zeros, run.ones}, false, {{run.zeros, run.ones, 2}});
  const Population pop = run.ga.population();
  const auto flips = data_of(pop, "mutated_bits");
  // Every bit of every child flips, but not of the one made by hand.
  for (std::size_t k = 0; k < flips.size(); ++k) EXPECT_EQ(flips[k], k < 6 ? 0.0 : 1.0) << k;
  const auto parents = data_of(pop, "parents"), cuts = data_of(pop, "crossover_point");
  for (std::size_t i = 1; i < pop.size(); ++i) {
    BinaryProblem::Choices expected(6);
    for (std::size_t b = 0; b < 6; ++b) {
      const double source = static_cast<double>(b) < cuts[i] ? parents[i * 2] : parents[i * 2 + 1];
      expected[b] = source == static_cast<double>(run.zeros) ? 1 : 0;
    }
    EXPECT_EQ(row_of(pop, i), expected) << i;
  }
}

TEST(GaBinaryBreed, KeptPicksAndHandMadeChildrenComeFirst) {
  int calls = 0;
  const BinaryProblem problem("counted", 12, [&calls](const BinaryProblem::Choices& x) {
    ++calls;
    return weighted_count(x);
  });
  GaBinary ga;
  ga.initialize(problem, Params().set("mutation_rate", 0.5), 3);
  const Population before = ga.population();
  const auto by_hand = ga.child_of(20, 31, 7), copy = ga.child_of(6, 9, 0);
  calls = 0;
  ga.breed_from({9, 2, 9, 30, 2}, true, {{20, 31, 7}, {6, 9, 0}});  // parents by hand need not be picks
  EXPECT_EQ(calls, 37);  // the kept picks have their score
  EXPECT_EQ(ga.evaluations(), 77u);

  const Population after = ga.population();
  ASSERT_EQ(after.size(), 40u);
  const auto parents = data_of(after, "parents"), cuts = data_of(after, "crossover_point");
  const auto flips = data_of(after, "mutated_bits");
  const std::vector<std::size_t> kept = {9, 2, 30};
  for (std::size_t i = 0; i < 3; ++i) {
    EXPECT_EQ(row_of(after, i), row_of(before, kept[i])) << i;
    EXPECT_EQ(after.fitness[i], before.fitness[kept[i]]) << i;
    EXPECT_EQ(after.role_names[after.roles[i]], "elite") << i;
    EXPECT_EQ(parents[i * 2], static_cast<double>(kept[i])) << i;
    EXPECT_EQ(parents[i * 2 + 1], static_cast<double>(kept[i])) << i;
    EXPECT_EQ(cuts[i], 0.0) << i;
  }
  EXPECT_EQ(row_of(after, 3), by_hand);
  EXPECT_EQ(row_of(after, 4), copy);
  EXPECT_EQ(copy, row_of(before, 6));
  EXPECT_EQ(std::vector<double>(parents.begin() + 6, parents.begin() + 10), (std::vector<double>{20, 31, 6, 9}));
  EXPECT_EQ(cuts[3], 7.0);
  EXPECT_EQ(cuts[4], 0.0);
  EXPECT_EQ(std::count(flips.begin(), flips.begin() + 5 * 12, 1.0), 0);
  EXPECT_GT(std::count(flips.begin() + 5 * 12, flips.end(), 1.0), 0);
  for (std::size_t i = 3; i < 40; ++i) {
    EXPECT_EQ(after.role_names[after.roles[i]], "offspring") << i;
    EXPECT_EQ(after.fitness[i], weighted_count(row_of(after, i))) << i;
  }
  for (std::size_t i = 5; i < 40; ++i) {
    EXPECT_NE(parents[i * 2], parents[i * 2 + 1]) << i;
    for (std::size_t side = 0; side < 2; ++side) {
      const auto parent = static_cast<std::size_t>(parents[i * 2 + side]);
      EXPECT_NE(std::find(kept.begin(), kept.end(), parent), kept.end()) << i;
    }
  }
}

TEST(GaBinaryBreed, HandMadeChildrenMayFillTheGeneration) {
  GaBinary ga;
  ga.initialize(van(), Params().set("population_size", 4), 1);
  const auto child = ga.child_of(0, 1, 5);
  ga.breed_from({0, 1}, false, {{0, 1, 5}, {0, 1, 5}, {0, 1, 5}, {0, 1, 5}});
  for (std::size_t i = 0; i < 4; ++i) EXPECT_EQ(row_of(ga.population(), i), child);
  ga.breed_from({0, 1}, true, {{0, 1, 5}, {0, 1, 5}});
  EXPECT_EQ(ga.iteration(), 2u);
}

TEST(GaBinaryBreed, BestCountsTheChildren) {
  GaBinary ga;
  // The best is all ones, which no individual of this small start has.
  const auto minus = [](const BinaryProblem::Choices& x) { return 0.0 - weighted_count(x); };
  ga.initialize(BinaryProblem("many", 12, minus), Params().set("population_size", 8), 1);
  double best = ga.best().fitness;
  const double start = best;
  for (int round = 0; round < 60; ++round) {
    const Population pop = ga.population();
    std::vector<std::pair<double, std::size_t>> ranked;
    for (std::size_t i = 0; i < pop.size(); ++i) ranked.emplace_back(pop.fitness[i], i);
    std::sort(ranked.begin(), ranked.end());
    ga.breed_from({ranked[0].second, ranked[1].second});
    for (double f : ga.population().fitness) best = std::min(best, f);
    EXPECT_EQ(ga.best().fitness, best);
  }
  EXPECT_LT(best, start);
}

// Whole-number scores and exact random draws, as in GaBinary.ResultsArePinned.
TEST(GaBinaryBreed, ResultsArePinned) {
  const auto run = [](const Params& params, Seed seed) {
    GaBinary ga;
    ga.initialize(van(), params, seed);
    for (std::size_t round = 0; round < 20; ++round) {
      ga.breed_from({round, 39 - round, 5}, round % 2 == 0, {{1, 2, round % 12}});
      ga.step();
    }
    EXPECT_EQ(ga.iteration(), 40u);
    return ethorithm_test::breeding_hash(ga.population());
  };
  // The results of v0.10.0, whose default mutation_rate was 0.05.
  const Params old = Params().set("mutation_rate", 0.05);
  EXPECT_EQ(run(old, 1), 17196124904892965772ull);
  EXPECT_EQ(run(old, 2), 6150432997800875668ull);
  EXPECT_EQ(run({}, 1), 8041601994543612080ull);
  EXPECT_EQ(run({}, 2), 16110711316924059241ull);
}

TEST(GaBinaryBreed, StepContinuesFromTheNewPopulation) {
  GaBinary ga;
  ga.initialize(van(), {}, 1);
  ga.breed_from({4, 8}, true);
  const Population bred = ga.population();
  const auto best = std::min_element(bred.fitness.begin(), bred.fitness.end()) - bred.fitness.begin();
  ga.step();
  const Population after = ga.population();
  const auto row = static_cast<std::size_t>(best);
  EXPECT_EQ(std::count(after.roles.begin(), after.roles.end(), 0), 1);
  EXPECT_EQ(after.roles[row], 0);
  EXPECT_EQ(row_of(after, row), row_of(bred, row));
  EXPECT_EQ(ga.iteration(), 2u);
  EXPECT_EQ(ga.evaluations(), 40u + 38u + 39u);
}

// The same phases as step(), and at each of them the same view: see GaBinary.ObserverCanRebuildEveryChild.
TEST(GaBinaryBreed, ObserverSeesTheSamePhases) {
  Recorder seen;
  GaBinary ga;
  ga.initialize(van(), Params().set("mutation_rate", 0.5), 1);
  ga.step();
  const Population before = ga.population();
  ga.set_observer(&seen);
  ga.breed_from({3, 5, 8}, true, {{1, 2, 6}});
  ga.set_observer(nullptr);
  const Population after = ga.population();
  EXPECT_EQ(seen.phases, ga.phases());
  EXPECT_EQ(seen.ended_at, (std::vector<std::size_t>{2}));
  ASSERT_EQ(seen.at_phase.size(), 5u);
  const std::vector<double> no_cut(40, 0.0), no_flip(40 * 12, 0.0);
  for (std::size_t phase = 0; phase < 5; ++phase) {
    SCOPED_TRACE(::testing::Message() << "phase " << phase);
    const Population& at = seen.at_phase[phase];
    EXPECT_EQ(at.positions, before.positions);
    EXPECT_EQ(at.fitness, before.fitness);
    EXPECT_EQ(at.roles, before.roles);
    EXPECT_EQ(data_of(at, "parents"), data_of(phase < 1 ? before : after, "parents"));
    EXPECT_EQ(data_of(at, "crossover_point"),
              phase == 1 ? no_cut : data_of(phase == 0 ? before : after, "crossover_point"));
    EXPECT_EQ(data_of(at, "mutated_bits"),
              phase == 1 || phase == 2 ? no_flip : data_of(phase == 0 ? before : after, "mutated_bits"));
  }
}

TEST(GaBinaryBreed, OneChoiceIsCopied) {
  GaBinary ga;
  ga.initialize(BinaryProblem("switch", 1, weighted_count), {}, 1);
  const Population before = ga.population();
  EXPECT_EQ(ga.child_of(0, 1, 0), row_of(before, 0));
  EXPECT_THROW(ga.child_of(0, 1, 1), std::invalid_argument);
  ga.breed_from({0, 1});
  EXPECT_EQ(data_of(ga.population(), "crossover_point"), std::vector<double>(40, 0.0));
}

TEST(GaBinaryBreed, BadArgumentsNameTheFieldAndChangeNothing) {
  GaBinary ga, untouched;
  ga.initialize(van(), {}, 1);
  untouched.initialize(van(), {}, 1);
  ga.step();
  untouched.step();
  std::vector<std::size_t> everyone(40);
  for (std::size_t i = 0; i < 40; ++i) everyone[i] = i;
  const std::vector<std::size_t> all_but_one(everyone.begin(), everyone.end() - 1);
  const std::size_t huge = std::numeric_limits<std::size_t>::max();

  const auto starts_with = [](const std::string& message, const std::string& field) {
    EXPECT_EQ(message.rfind(field + ": ", 0), 0u) << message;
  };
  starts_with(refusal([&] { ga.breed_from({}); }), "picks");
  starts_with(refusal([&] { ga.breed_from({3}); }), "picks");
  starts_with(refusal([&] { ga.breed_from({3, 3, 3}); }), "picks");
  starts_with(refusal([&] { ga.breed_from({3, 40}); }), "picks");
  starts_with(refusal([&] { ga.breed_from({3, huge}); }), "picks");
  starts_with(refusal([&] { ga.breed_from(everyone, true); }), "keep_picks");
  starts_with(refusal([&] { ga.breed_from({0, 1}, false, {{0, 1, 3}, {40, 1, 3}}); }), "children");
  starts_with(refusal([&] { ga.breed_from({0, 1}, false, {{0, 40, 3}}); }), "children");
  starts_with(refusal([&] { ga.breed_from({0, 1}, false, {{0, 1, 12}}); }), "children");
  starts_with(refusal([&] { ga.breed_from(all_but_one, true, {{0, 1, 3}, {0, 1, 3}}); }), "children");
  starts_with(refusal([&] { ga.breed_from({0, 1}, false, std::vector<HandMadeChild>(41, {0, 1, 3})); }), "children");
  starts_with(refusal([&] { ga.child_of(40, 1, 3); }), "parent_a");
  starts_with(refusal([&] { ga.child_of(0, 40, 3); }), "parent_b");
  starts_with(refusal([&] { ga.child_of(0, 1, 12); }), "cut");
  starts_with(refusal([&] { ga.child_of(0, 1, huge); }), "cut");

  expect_same_run(ga, untouched);
  ga.step();
  untouched.step();
  expect_same_run(ga, untouched);
  // One place left is enough, and so is a repeated pick that does not count twice.
  EXPECT_NO_THROW(ga.breed_from(all_but_one, true, {{0, 1, 3}}));
  EXPECT_NO_THROW(ga.breed_from(std::vector<std::size_t>{0, 1, 0, 1}, true));
}

TEST(GaBinaryBreed, UseBeforeInitializeThrows) {
  GaBinary ga;
  EXPECT_THROW(ga.breed_from({0, 1}), std::logic_error);
  EXPECT_THROW(ga.child_of(0, 1, 0), std::logic_error);
}

// The score fails only after a better child was found, so best() has something to give back.
TEST(GaBinaryBreed, ScoreThatThrowsChangesNothing) {
  int calls = 0, fail_at = -1;
  const BinaryProblem problem("fails once", 12, [&](const BinaryProblem::Choices& x) {
    if (++calls == fail_at) throw std::runtime_error("score failed");
    return calls > 40 && fail_at > 0 ? -1.0 : weighted_count(x);
  });
  GaBinary ga, untouched;
  ga.initialize(problem, {}, 1);
  untouched.initialize(BinaryProblem("never fails", 12, weighted_count), {}, 1);
  fail_at = 60;
  EXPECT_THROW(ga.breed_from({1, 2, 3}, true, {{4, 5, 6}}), std::runtime_error);
  EXPECT_EQ(calls, 60);
  fail_at = -1;
  expect_same_run(ga, untouched);
  for (GaBinary* run : {&ga, &untouched}) run->breed_from({1, 2, 3}, true, {{4, 5, 6}});
  expect_same_run(ga, untouched);
  for (GaBinary* run : {&ga, &untouched}) run->step();
  expect_same_run(ga, untouched);
}

TEST(GaBinaryBreed, ObserverThatThrowsChangesNothing) {
  class Thrower : public Observer {
   public:
    void on_phase(std::string_view phase, const OptimizerBase&) override {
      if (phase == at) throw std::runtime_error("observer failed");
    }
    std::string_view at;
  } thrower;
  GaBinary ga, untouched;
  ga.initialize(van(), {}, 1);
  untouched.initialize(van(), {}, 1);
  ga.set_observer(&thrower);
  for (std::string_view phase : ga.phases()) {
    SCOPED_TRACE(std::string(phase));
    thrower.at = phase;
    EXPECT_THROW(ga.breed_from({1, 2, 3}, true), std::runtime_error);
    expect_same_run(ga, untouched);
  }
  ga.set_observer(nullptr);
  for (GaBinary* run : {&ga, &untouched}) run->step();
  expect_same_run(ga, untouched);
}

// Too late to undo anything: the generation is complete, as it is when this happens in step().
TEST(GaBinaryBreed, ObserverThatThrowsAtTheEndKeepsTheNewGeneration) {
  class Thrower : public Observer {
   public:
    void on_iteration_end(const OptimizerBase&) override { throw std::runtime_error("observer failed"); }
  } thrower;
  GaBinary ga, undisturbed;
  ga.initialize(van(), {}, 1);
  undisturbed.initialize(van(), {}, 1);
  ga.set_observer(&thrower);
  EXPECT_THROW(ga.breed_from({1, 2, 3}, true, {{4, 5, 6}}), std::runtime_error);
  undisturbed.breed_from({1, 2, 3}, true, {{4, 5, 6}});
  EXPECT_EQ(ga.iteration(), 1u);
  expect_same_run(ga, undisturbed);
  EXPECT_THROW(ga.step(), std::runtime_error);
  undisturbed.step();
  EXPECT_EQ(ga.iteration(), 2u);
  expect_same_run(ga, undisturbed);
}

TEST(GaBinaryBreed, RunningOutOfMemoryChangesNothing) {
  GaBinary ga, untouched;
  ga.initialize(van(), {}, 1);
  untouched.initialize(van(), {}, 1);
  const std::vector<std::size_t> picks = {1, 2, 3};
  const std::vector<HandMadeChild> children = {{4, 5, 6}};
  bool failed = true;
  int failures = 0;
  for (; failed && failures < 1000; ++failures) {
    allocations_before_failure = failures;
    try {
      ga.breed_from(picks, true, children);
      failed = false;
    } catch (const std::bad_alloc&) {
    }
    allocations_before_failure = -1;
    if (failed) {
      SCOPED_TRACE(failures);
      expect_same_run(ga, untouched);
    }
  }
  EXPECT_FALSE(failed);
  EXPECT_GT(failures, 5);
  untouched.breed_from(picks, true, children);
  expect_same_run(ga, untouched);
}
