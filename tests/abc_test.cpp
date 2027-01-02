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

#include "ethorithm/algorithms/abc.hpp"
#include "ethorithm/observer.hpp"
#include "ethorithm/problems/benchmarks.hpp"
#include "support/bee_hash.hpp"

using namespace ethorithm;

namespace {

constexpr double INF = std::numeric_limits<double>::infinity();
constexpr double NOT_A_NUMBER = std::numeric_limits<double>::quiet_NaN();

// Indices into role_names.
constexpr std::uint8_t EMPLOYED = 0;
constexpr std::uint8_t ONLOOKER = 1;
constexpr std::uint8_t SCOUT = 2;

// What an observer sees at the start of each phase of one step.
class SnapshotRecorder : public Observer {
 public:
  void on_phase(std::string_view, const OptimizerBase& o) override {
    at_phase.push_back(o.population());
    best_at_phase.push_back(o.best());
  }
  std::vector<Population> at_phase;
  std::vector<Solution> best_at_phase;
};

const std::vector<double>& data(const Population& pop, const char* name) { return pop.channel(name)->data; }

// The record of each bee's last move.
constexpr const char* MOVE_CHANNELS[] = {"move_from",      "move_from_fitness", "move_partner", "move_partner_position",
                                         "move_dimension", "move_kept",         "move_trials"};

// The numbers of one agent in an agent channel.
std::vector<double> row(const Population& pop, const char* name, std::size_t agent) {
  const Channel& c = *pop.channel(name);
  const auto first = c.data.begin() + static_cast<std::ptrdiff_t>(agent * c.stride);
  return {first, first + static_cast<std::ptrdiff_t>(c.stride)};
}

double total(const std::vector<double>& v) {
  double sum = 0.0;
  for (double x : v) sum += x;
  return sum;
}

double mean(const std::vector<double>& v) { return total(v) / static_cast<double>(v.size()); }

// The sampling tests compare a sample mean with its exact expectation. The tolerance is five standard errors,
// computed from the sample size and the known distribution, so a correct algorithm misses it in about one comparison
// in a million.
double tolerance(double variance, std::size_t samples) {
  return 5.0 * std::sqrt(variance / static_cast<double>(samples));
}

// On a flat objective no move is better, so every source stays where it started and each bee's distance from its
// source is exactly the step of one move.
ContinuousProblem flat(std::size_t dims) {
  return ContinuousProblem("flat", std::vector<double>(dims, -1.0), std::vector<double>(dims, 3.0),
                           [](const std::vector<double>&) { return 1.0; });
}

// A flat objective with different bounds in every dimension.
ContinuousProblem uneven_box() {
  return ContinuousProblem("uneven", {-1.0, 100.0, -30.0}, {1.0, 300.0, -20.0},
                           [](const std::vector<double>&) { return 1.0; });
}

// The points, one after another, are uniform in the problem's bounds and their coordinates are independent.
void expect_uniform(const std::vector<double>& points, const ContinuousProblem& problem) {
  const std::size_t dims = problem.dimensions(), count = points.size() / dims;
  std::vector<double> offsets;
  for (std::size_t i = 0; i < points.size(); ++i) {
    const double lo = problem.lower()[i % dims], hi = problem.upper()[i % dims];
    ASSERT_TRUE(points[i] >= lo && points[i] <= hi) << points[i];
    offsets.push_back((points[i] - lo) / (hi - lo) - 0.5);
  }
  // Uniform in [-1/2, 1/2]: mean 0, variance 1/12; the square has variance 1/80 - 1/144 = 1/180. The product of two
  // independent ones has mean 0 and variance 1/144.
  for (std::size_t d = 0; d < dims; ++d) {
    SCOPED_TRACE(testing::Message() << "dimension " << d);
    std::vector<double> column, squares;
    for (std::size_t i = 0; i < count; ++i) {
      column.push_back(offsets[i * dims + d]);
      squares.push_back(column.back() * column.back());
    }
    EXPECT_NEAR(mean(column), 0.0, tolerance(1.0 / 12.0, count));
    EXPECT_NEAR(mean(squares), 1.0 / 12.0, tolerance(1.0 / 180.0, count));
    for (std::size_t other = 0; other < d; ++other) {
      std::vector<double> products;
      for (std::size_t i = 0; i < count; ++i) products.push_back(column[i] * offsets[i * dims + other]);
      EXPECT_NEAR(mean(products), 0.0, tolerance(1.0 / 144.0, count)) << "with dimension " << other;
    }
  }
}

std::size_t scouts(const Population& pop) {
  return static_cast<std::size_t>(std::count(pop.roles.begin(), pop.roles.end(), SCOUT));
}

// Gives the sources the listed objective values and every later point a worse one, so no move is kept.
ContinuousProblem fixed_values(const std::vector<double>& values, std::size_t dims = 1) {
  std::size_t calls = 0;
  return ContinuousProblem("fixed", std::vector<double>(dims, -1.0), std::vector<double>(dims, 3.0),
                           [values, calls](const std::vector<double>&) mutable {
                             return calls < values.size() ? values[calls++] : INF;
                           });
}

// How many onlookers chose each source while the sources keep the given objective values.
std::vector<double> onlooker_choices(const std::vector<double>& values, int steps) {
  const std::size_t n = values.size();
  Abc abc;
  abc.initialize(fixed_values(values), Params().set("food_sources", static_cast<double>(n)).set("limit", 1000), 1);
  std::vector<double> chosen(n, 0.0);
  for (int s = 0; s < steps; ++s) {
    abc.step();
    const Population pop = abc.population();
    EXPECT_EQ(data(pop, "food_fitness"), values);
    for (std::size_t bee = n; bee < 2 * n; ++bee) ++chosen[static_cast<std::size_t>(data(pop, "source_index")[bee])];
  }
  return chosen;
}

}  // namespace

TEST(Abc, ConvergesOnSphere) {
  Abc abc;
  abc.initialize(benchmarks::sphere(), {}, 1);
  for (int i = 0; i < 200; ++i) abc.step();
  RecordProperty("best", std::to_string(abc.best().fitness));
  EXPECT_LT(abc.best().fitness, 1e-6);
}

TEST(Abc, EvaluationCountNoScouts) {
  Abc abc;
  abc.initialize(benchmarks::sphere(), Params().set("limit", 1000), 1);
  EXPECT_EQ(abc.evaluations(), 20u);
  for (int i = 0; i < 50; ++i) abc.step();
  EXPECT_EQ(abc.evaluations(), 2020u);
}

TEST(Abc, ScoutsAppear) {
  Abc abc;
  abc.initialize(benchmarks::sphere(), Params().set("limit", 1), 1);
  std::size_t seen = 0;
  for (int i = 0; i < 20; ++i) {
    abc.step();
    seen += scouts(abc.population());
  }
  EXPECT_GT(seen, 0u);
  EXPECT_EQ(abc.evaluations(), 20u + 20u * 40u + seen);
}

TEST(Abc, AtMostOneScoutPerStep) {
  Abc abc;
  abc.initialize(benchmarks::sphere(), Params().set("limit", 1), 1);
  for (int i = 0; i < 50; ++i) {
    abc.step();
    EXPECT_LE(scouts(abc.population()), 1u);
  }
}

TEST(Abc, BestSurvivesAbandonment) {
  Abc abc;
  abc.initialize(benchmarks::rastrigin(), Params().set("limit", 1), 1);
  double previous = abc.best().fitness;
  std::size_t best_was_abandoned = 0;
  for (int i = 0; i < 100; ++i) {
    abc.step();
    const Solution best = abc.best();
    EXPECT_LE(best.fitness, previous);
    EXPECT_EQ(best.fitness, benchmarks::rastrigin().evaluate(best.position));
    previous = best.fitness;
    const std::vector<double> kept = data(abc.population(), "food_fitness");
    if (*std::min_element(kept.begin(), kept.end()) > best.fitness) ++best_was_abandoned;
  }
  EXPECT_GT(best_was_abandoned, 0u);
}

// On a flat objective every move fails, so the default limit alone decides when the first scout comes.
TEST(Abc, SourcesSurvive200FailuresByDefault) {
  class Worst : public Observer {
   public:
    void on_phase(std::string_view phase, const OptimizerBase& o) override {
      if (phase != "scout") return;
      const Population pop = o.population();
      const auto& trials = data(pop, "trials");
      trials_before_scout = *std::max_element(trials.begin(), trials.end());
    }
    double trials_before_scout = 0.0;
  };
  Worst worst;
  Abc abc;
  abc.set_observer(&worst);
  abc.initialize(flat(2), {}, 1);
  for (int s = 0; s < 400; ++s) {
    abc.step();
    ASSERT_EQ(scouts(abc.population()), worst.trials_before_scout > 200.0 ? 1u : 0u) << "step " << s;
    if (worst.trials_before_scout > 200.0) return;
  }
  FAIL() << "no scout in 400 steps";
}

TEST(Abc, StaysInBounds) {
  const auto problem = benchmarks::schwefel();
  Abc abc;
  abc.initialize(problem, {}, 3);
  for (int s = 0; s < 50; ++s) {
    abc.step();
    const Population pop = abc.population();
    for (const auto* points : {&pop.positions, &data(pop, "food_positions")}) {
      for (std::size_t i = 0; i < points->size(); ++i) {
        const std::size_t d = i % pop.dimensions;
        EXPECT_GE((*points)[i], problem.lower()[d]);
        EXPECT_LE((*points)[i], problem.upper()[d]);
      }
    }
  }
}

TEST(Abc, AllInfiniteObjectiveRuns) {
  for (double value : {INF, NOT_A_NUMBER}) {
    const ContinuousProblem problem("hopeless", {2.0, 2.0}, {5.0, 5.0},
                                    [value](const std::vector<double>&) { return value; });
    Abc abc;
    abc.initialize(problem, Params().set("limit", 5), 1);
    std::size_t seen = 0;
    for (int i = 0; i < 20; ++i) {
      ASSERT_NO_THROW(abc.step());
      seen += scouts(abc.population());
    }
    EXPECT_GT(seen, 0u);
    const Population pop = abc.population();
    for (double f : pop.fitness) EXPECT_EQ(f, INF);
    for (double f : data(pop, "food_fitness")) EXPECT_EQ(f, INF);
    for (double x : pop.positions) EXPECT_TRUE(x >= 2.0 && x <= 5.0) << x;
    EXPECT_EQ(abc.best().fitness, INF);
    ASSERT_EQ(abc.best().position.size(), 2u);
    for (double x : abc.best().position) EXPECT_TRUE(x >= 2.0 && x <= 5.0) << x;
  }
}

TEST(Abc, NanObjectiveNeverWins) {
  const ContinuousProblem problem("half nan", {-5.0, -5.0}, {5.0, 5.0}, [](const std::vector<double>& x) {
    return x[0] > 0 ? NOT_A_NUMBER : x[0] * x[0] + x[1] * x[1];
  });
  Abc abc;
  abc.initialize(problem, {}, 1);
  for (int i = 0; i < 50; ++i) {
    abc.step();
    const Population pop = abc.population();
    for (double f : pop.fitness) EXPECT_FALSE(std::isnan(f));
    for (double f : data(pop, "food_fitness")) EXPECT_FALSE(std::isnan(f));
  }
  EXPECT_TRUE(std::isfinite(abc.best().fitness));
  EXPECT_LE(abc.best().position[0], 0.0);
}

TEST(Abc, Deterministic) {
  Abc a, b, c;
  a.initialize(benchmarks::rastrigin(), {}, 5);
  b.initialize(benchmarks::rastrigin(), {}, 5);
  c.initialize(benchmarks::rastrigin(), {}, 6);
  for (int i = 0; i < 20; ++i) {
    a.step();
    b.step();
    c.step();
  }
  EXPECT_EQ(data(a.population(), "food_positions"), data(b.population(), "food_positions"));
  EXPECT_NE(data(a.population(), "food_positions"), data(c.population(), "food_positions"));
}

TEST(Abc, ChannelsBeforeFirstStep) {
  const auto problem = benchmarks::sphere(3);
  Abc abc;
  abc.initialize(problem, Params().set("food_sources", 6), 1);
  const Population pop = abc.population();
  ASSERT_EQ(pop.size(), 12u);
  EXPECT_EQ(pop.role_names, (std::vector<std::string>{"employed", "onlooker", "scout"}));
  const auto expect_channel = [&](const char* name, ChannelScope scope, std::size_t stride) {
    const Channel* c = pop.channel(name);
    ASSERT_NE(c, nullptr) << name;
    EXPECT_EQ(c->scope, scope) << name;
    EXPECT_EQ(c->stride, stride) << name;
  };
  expect_channel("source_index", ChannelScope::Agent, 1);
  expect_channel("food_positions", ChannelScope::Global, 18);
  expect_channel("food_fitness", ChannelScope::Global, 6);
  expect_channel("trials", ChannelScope::Global, 6);
  expect_channel("onlooker_shares", ChannelScope::Global, 6);
  expect_channel("move_from", ChannelScope::Agent, 3);
  expect_channel("move_from_fitness", ChannelScope::Agent, 1);
  expect_channel("move_partner", ChannelScope::Agent, 1);
  expect_channel("move_partner_position", ChannelScope::Agent, 3);
  expect_channel("move_dimension", ChannelScope::Agent, 1);
  expect_channel("move_kept", ChannelScope::Agent, 1);
  expect_channel("move_trials", ChannelScope::Agent, 1);
  ASSERT_FALSE(HasFailure());
  EXPECT_EQ(data(pop, "move_from"), pop.positions);
  EXPECT_EQ(data(pop, "move_from_fitness"), pop.fitness);
  EXPECT_EQ(data(pop, "move_partner"), std::vector<double>(12, -1.0));
  EXPECT_EQ(data(pop, "move_partner_position"), pop.positions);
  EXPECT_EQ(data(pop, "move_dimension"), std::vector<double>(12, -1.0));
  EXPECT_EQ(data(pop, "move_kept"), std::vector<double>(12, 0.0));
  EXPECT_EQ(data(pop, "move_trials"), std::vector<double>(12, 0.0));
  EXPECT_EQ(data(pop, "trials"), std::vector<double>(6, 0.0));
  EXPECT_EQ(data(pop, "onlooker_shares"), std::vector<double>(6, 0.0));
  for (std::size_t bee = 0; bee < 12; ++bee) {
    const std::size_t source = bee % 6;
    EXPECT_EQ(pop.roles[bee], bee < 6 ? EMPLOYED : ONLOOKER);
    EXPECT_EQ(data(pop, "source_index")[bee], static_cast<double>(source));
    std::vector<double> x;
    for (std::size_t d = 0; d < 3; ++d) {
      x.push_back(pop.positions[bee * 3 + d]);
      EXPECT_EQ(x[d], data(pop, "food_positions")[source * 3 + d]);
    }
    EXPECT_EQ(pop.fitness[bee], problem.evaluate(x));
    EXPECT_EQ(pop.fitness[bee], data(pop, "food_fitness")[source]);
  }
}

// Replays every step from the bees alone: which source each worked on, where it went and what it found there. The
// sources, their trials, the scout and best() must follow from that, at the start of every phase and after the step.
// The move_* channels must tell the same story, move by move.
TEST(Abc, ObserverCanReplayEveryStep) {
  const std::size_t n = 5, dims = 3, limit = 3;
  const auto problem = benchmarks::rastrigin(dims);
  Abc abc;
  abc.initialize(problem, Params().set("food_sources", 5).set("limit", 3), 4);

  Population before = abc.population();
  for (const char* name : MOVE_CHANNELS) ASSERT_NE(before.channel(name), nullptr) << name;
  std::vector<double> food = data(before, "food_positions"), food_fitness = data(before, "food_fitness");
  std::vector<double> trials = data(before, "trials");
  Solution best = abc.best();
  EXPECT_EQ(best.fitness, *std::min_element(food_fitness.begin(), food_fitness.end()));
  std::size_t kept = 0, failed = 0, fired = 0, ties = 0, at_limit = 0;
  std::size_t moved_again = 0;               // moves from a source that an earlier bee of the same phase had moved
  std::vector<bool> moved_in_phase(n, false);

  const auto expect_sources = [&](const Population& pop, const Solution& seen) {
    EXPECT_EQ(data(pop, "food_positions"), food);
    EXPECT_EQ(data(pop, "food_fitness"), food_fitness);
    EXPECT_EQ(data(pop, "trials"), trials);
    EXPECT_EQ(seen.fitness, best.fitness);
    EXPECT_EQ(seen.position, best.position);
  };
  const auto food_point = [&](std::size_t source) {
    const auto first = food.begin() + static_cast<std::ptrdiff_t>(source * dims);
    return std::vector<double>(first, first + static_cast<std::ptrdiff_t>(dims));
  };
  // Rows of agents (positions, fitness, roles, source_index and the move_* channels) from `first` to `last` are equal
  // in both snapshots.
  const auto expect_same_bees = [&](const Population& a, const Population& b, std::size_t first, std::size_t last) {
    for (std::size_t bee = first; bee < last; ++bee) {
      EXPECT_EQ(a.fitness[bee], b.fitness[bee]) << "bee " << bee;
      EXPECT_EQ(a.roles[bee], b.roles[bee]) << "bee " << bee;
      EXPECT_EQ(data(a, "source_index")[bee], data(b, "source_index")[bee]) << "bee " << bee;
      for (std::size_t d = 0; d < dims; ++d) EXPECT_EQ(a.positions[bee * dims + d], b.positions[bee * dims + d]);
      for (const char* name : MOVE_CHANNELS) EXPECT_EQ(row(a, name, bee), row(b, name, bee)) << name << " " << bee;
    }
  };
  const auto evaluated = [&](const Population& pop, std::size_t bee) {
    const auto first = pop.positions.begin() + static_cast<std::ptrdiff_t>(bee * dims);
    const std::vector<double> x(first, first + static_cast<std::ptrdiff_t>(dims));
    EXPECT_EQ(pop.fitness[bee], problem.evaluate(x)) << "bee " << bee;
    if (pop.fitness[bee] < best.fitness) best = Solution{x, pop.fitness[bee]};
    return x;
  };
  const auto replay_move = [&](const Population& pop, std::size_t bee) {
    const auto source = static_cast<std::size_t>(data(pop, "source_index")[bee]);
    ASSERT_LT(source, n);
    if (bee < n) {
      EXPECT_EQ(source, bee);
    }
    const std::vector<double> x = evaluated(pop, bee);
    std::size_t changed = 0;
    bool on_bound = false;
    for (std::size_t d = 0; d < dims; ++d) {
      const double from = food[source * dims + d];
      if (from == problem.lower()[d] || from == problem.upper()[d]) on_bound = true;
      if (x[d] == from) continue;
      ++changed;
      double farthest = 0.0;
      for (std::size_t k = 0; k < n; ++k) farthest = std::max(farthest, std::fabs(from - food[k * dims + d]));
      EXPECT_LE(std::fabs(x[d] - from), farthest + 1e-12) << "bee " << bee;
    }
    // A source on a bound can be pushed outwards and clamped back to where it was.
    EXPECT_TRUE(changed == 1 || (changed == 0 && on_bound)) << "bee " << bee << " changed " << changed;

    const std::vector<double> from = row(pop, "move_from", bee);
    EXPECT_EQ(from, food_point(source)) << "bee " << bee;
    EXPECT_EQ(data(pop, "move_from_fitness")[bee], food_fitness[source]) << "bee " << bee;
    const double partner = data(pop, "move_partner")[bee], dimension = data(pop, "move_dimension")[bee];
    ASSERT_TRUE(partner >= 0.0 && partner < static_cast<double>(n) && partner == std::floor(partner)) << partner;
    ASSERT_TRUE(dimension >= 0.0 && dimension < static_cast<double>(dims) && dimension == std::floor(dimension))
        << dimension;
    EXPECT_NE(partner, static_cast<double>(source)) << "bee " << bee;
    const std::vector<double> other = row(pop, "move_partner_position", bee);
    EXPECT_EQ(other, food_point(static_cast<std::size_t>(partner))) << "bee " << bee;
    for (std::size_t d = 0; d < dims; ++d) {
      const double reach = d == static_cast<std::size_t>(dimension) ? std::fabs(from[d] - other[d]) + 1e-12 : 0.0;
      EXPECT_LE(std::fabs(x[d] - from[d]), reach) << "bee " << bee << " dimension " << d;
    }
    EXPECT_EQ(data(pop, "move_kept")[bee], pop.fitness[bee] < food_fitness[source] ? 1.0 : 0.0) << "bee " << bee;
    if (moved_in_phase[source]) ++moved_again;

    if (pop.fitness[bee] < food_fitness[source]) {
      ++kept;
      std::copy(x.begin(), x.end(), food.begin() + static_cast<std::ptrdiff_t>(source * dims));
      food_fitness[source] = pop.fitness[bee];
      trials[source] = 0.0;
      moved_in_phase[source] = true;
    } else {
      ++failed;
      trials[source] += 1.0;
    }
    EXPECT_EQ(data(pop, "move_trials")[bee], trials[source]) << "bee " << bee;
  };

  for (int s = 0; s < 300; ++s) {
    SCOPED_TRACE(testing::Message() << "step " << s);
    SnapshotRecorder rec;
    abc.set_observer(&rec);
    abc.step();
    abc.set_observer(nullptr);
    const Population after = abc.population();
    ASSERT_EQ(rec.at_phase.size(), 3u);

    // employed: everything is as the last step left it, its scout included.
    expect_sources(rec.at_phase[0], rec.best_at_phase[0]);
    expect_same_bees(rec.at_phase[0], before, 0, 2 * n);

    // onlooker: the employed bees have moved, the onlookers have not.
    const Population& employed_done = rec.at_phase[1];
    moved_in_phase.assign(n, false);
    for (std::size_t bee = 0; bee < n; ++bee) {
      EXPECT_EQ(employed_done.roles[bee], EMPLOYED);
      replay_move(employed_done, bee);
    }
    expect_sources(employed_done, rec.best_at_phase[1]);
    expect_same_bees(employed_done, before, n, 2 * n);

    // scout: all bees have moved.
    const Population& onlookers_done = rec.at_phase[2];
    moved_in_phase.assign(n, false);
    expect_same_bees(onlookers_done, employed_done, 0, n);
    for (std::size_t bee = n; bee < 2 * n; ++bee) {
      EXPECT_EQ(onlookers_done.roles[bee], ONLOOKER);
      replay_move(onlookers_done, bee);
    }
    expect_sources(onlookers_done, rec.best_at_phase[2]);

    const auto most = std::max_element(trials.begin(), trials.end());
    if (*most > static_cast<double>(limit)) {
      ++fired;
      if (std::count(trials.begin(), trials.end(), *most) > 1) ++ties;
      const auto scout = static_cast<std::size_t>(most - trials.begin());  // the lowest index of a tie
      EXPECT_EQ(after.roles[scout], SCOUT);
      EXPECT_EQ(data(after, "source_index")[scout], static_cast<double>(scout));
      EXPECT_EQ(row(after, "move_from", scout), food_point(scout));  // the abandoned point
      EXPECT_EQ(data(after, "move_from_fitness")[scout], food_fitness[scout]);
      EXPECT_EQ(data(after, "move_partner")[scout], -1.0);
      EXPECT_EQ(row(after, "move_partner_position", scout), food_point(scout));
      EXPECT_EQ(data(after, "move_dimension")[scout], -1.0);
      EXPECT_EQ(data(after, "move_kept")[scout], 1.0);
      EXPECT_EQ(data(after, "move_trials")[scout], 0.0);
      const std::vector<double> x = evaluated(after, scout);
      std::copy(x.begin(), x.end(), food.begin() + static_cast<std::ptrdiff_t>(scout * dims));
      food_fitness[scout] = after.fitness[scout];
      trials[scout] = 0.0;
      expect_same_bees(after, onlookers_done, 0, scout);
      expect_same_bees(after, onlookers_done, scout + 1, 2 * n);
    } else {
      if (*most == static_cast<double>(limit)) ++at_limit;
      expect_same_bees(after, onlookers_done, 0, 2 * n);
    }
    expect_sources(after, abc.best());
    EXPECT_EQ(abc.evaluations(), n + kept + failed + fired);
    before = after;
    if (HasFailure()) return;  // one broken step breaks all that follow
  }
  // The run met every case.
  EXPECT_GT(kept, 0u);
  EXPECT_GT(failed, 0u);
  EXPECT_GT(fired, 0u);
  EXPECT_GT(ties, 0u);
  EXPECT_GT(at_limit, 0u);
  EXPECT_GT(moved_again, 0u);
}

TEST(Abc, EqualMoveCountsAsFailure) {
  const std::size_t n = 10;
  Abc abc;
  abc.initialize(flat(2), Params().set("food_sources", 10), 1);
  const Population before = abc.population();
  abc.step();
  const Population after = abc.population();
  EXPECT_EQ(data(after, "food_positions"), data(before, "food_positions"));
  std::vector<double> visits(n, 0.0);
  for (double source : data(after, "source_index")) ++visits[static_cast<std::size_t>(source)];
  EXPECT_EQ(data(after, "trials"), visits);
}

TEST(Abc, EveryDimensionIsEquallyLikely) {
  const std::size_t n = 500, dims = 4;
  Abc abc;
  abc.initialize(flat(dims), Params().set("food_sources", 500), 1);
  abc.step();
  const Population pop = abc.population();
  std::vector<double> changed(dims, 0.0);
  for (std::size_t bee = 0; bee < 2 * n; ++bee) {
    const auto source = static_cast<std::size_t>(data(pop, "source_index")[bee]);
    for (std::size_t d = 0; d < dims; ++d) {
      if (pop.positions[bee * dims + d] != data(pop, "food_positions")[source * dims + d]) ++changed[d];
    }
  }
  for (std::size_t d = 0; d < dims; ++d) {
    EXPECT_NEAR(changed[d] / static_cast<double>(2 * n), 0.25, tolerance(0.25 * 0.75, 2 * n)) << "dimension " << d;
  }
}

// With two sources the partner is known, so phi can be read from each move. Both kinds of bees are checked on their
// own: opposite errors would cancel.
TEST(Abc, PhiIsUniformInBothDirectionsAndClampedAtTheBounds) {
  const auto problem = flat(1);
  const double lo = problem.lower()[0], hi = problem.upper()[0];
  for (const std::uint8_t role : {EMPLOYED, ONLOOKER}) {
    SCOPED_TRACE(testing::Message() << "role " << int{role});
    std::vector<double> away, phis, squares, clamped_excess;
    double clamped_variance = 0.0;
    for (Seed seed = 1; seed <= 100; ++seed) {
      Abc abc;
      abc.initialize(problem, Params().set("food_sources", 2).set("limit", 1000), seed);
      const std::vector<double> food = data(abc.population(), "food_positions");
      for (int s = 0; s < 20; ++s) {
        abc.step();
        const Population pop = abc.population();
        for (std::size_t bee = 0; bee < 4; ++bee) {
          if (pop.roles[bee] != role) continue;
          const auto source = static_cast<std::size_t>(data(pop, "source_index")[bee]);
          const double from = food[source], gap = from - food[1 - source], to = pop.positions[bee];
          const double phi = (to - from) / gap;
          away.push_back(phi > 0.0 ? 1.0 : 0.0);
          const double room = gap > 0.0 ? hi - from : from - lo;
          if (room >= std::fabs(gap)) {  // no phi leads out of the bounds
            phis.push_back(phi);
            squares.push_back(phi * phi);
          } else {  // phi above room / |gap| would, and then the bee must stand on the bound
            const double p = 0.5 * (1.0 - room / std::fabs(gap));
            clamped_excess.push_back((to == (gap > 0.0 ? hi : lo) ? 1.0 : 0.0) - p);
            clamped_variance += p * (1.0 - p);
          }
        }
      }
    }
    ASSERT_GT(phis.size(), 1000u);
    ASSERT_GT(clamped_excess.size(), 1000u);
    // Uniform in [-1, 1]: mean 0, variance 1/3; its square has mean 1/3 and variance 1/5 - 1/9.
    EXPECT_NEAR(mean(away), 0.5, tolerance(0.25, away.size()));
    EXPECT_NEAR(mean(phis), 0.0, tolerance(1.0 / 3.0, phis.size()));
    EXPECT_NEAR(mean(squares), 1.0 / 3.0, tolerance(4.0 / 45.0, squares.size()));
    EXPECT_NEAR(mean(clamped_excess), 0.0,
                tolerance(clamped_variance / static_cast<double>(clamped_excess.size()), clamped_excess.size()));
  }
}

// The step |phi| * |x_i - x_k| has mean |x_i - x_k| / 2 for a given k, so its mean over many moves tells whether all
// other sources are drawn equally often, the better ones too. Each dimension is checked on its own, because the
// partner must not depend on it. Only coordinates no move can take out of the bounds are used.
TEST(Abc, PartnerIsUniformAmongTheOtherSources) {
  const std::size_t n = 5, dims = 2;
  const auto problem = fixed_values({0.0, 1.0, 2.0, 3.0, 4.0}, dims);
  double excess = 0.0, variance = 0.0;
  std::size_t used = 0;
  for (Seed seed = 1; seed <= 100; ++seed) {
    Abc abc;
    abc.initialize(problem, Params().set("food_sources", 5).set("limit", 1000), seed);
    const std::vector<double> food = data(abc.population(), "food_positions");
    std::vector<double> steps(n * dims, 0.0), moves(n * dims, 0.0);
    for (int s = 0; s < 200; ++s) {
      abc.step();
      const Population pop = abc.population();
      for (std::size_t bee = 0; bee < 2 * n; ++bee) {
        const auto source = static_cast<std::size_t>(data(pop, "source_index")[bee]);
        for (std::size_t d = 0; d < dims; ++d) {
          const double step = std::fabs(pop.positions[bee * dims + d] - food[source * dims + d]);
          if (step == 0.0) continue;  // the bee moved in the other dimension
          steps[source * dims + d] += step;
          ++moves[source * dims + d];
        }
      }
    }
    for (std::size_t c = 0; c < n * dims; ++c) {
      const std::size_t d = c % dims;
      double farthest = 0.0, sum = 0.0, squares = 0.0;
      for (std::size_t k = 0; k < n; ++k) {
        const double gap = std::fabs(food[c] - food[k * dims + d]);
        farthest = std::max(farthest, gap);
        sum += gap;
        squares += gap * gap;
      }
      if (food[c] - farthest < problem.lower()[d] || food[c] + farthest > problem.upper()[d]) continue;
      ++used;
      const double others = static_cast<double>(n - 1);
      const double expected = sum / others / 2.0;
      const double step_variance = squares / others / 3.0 - expected * expected;
      EXPECT_NEAR(steps[c] / moves[c], expected, tolerance(step_variance, static_cast<std::size_t>(moves[c])))
          << "seed " << seed << " source " << c / dims << " dimension " << d;
      excess += steps[c] - moves[c] * expected;
      variance += moves[c] * step_variance;
    }
  }
  ASSERT_GT(used, 50u);
  EXPECT_NEAR(excess, 0.0, 5.0 * std::sqrt(variance));
}

TEST(Abc, OnlookersChooseInProportionToTheWeights) {
  struct Case {
    std::vector<double> values;
    std::vector<double> weights;
  };
  const std::vector<Case> cases = {
      {{9.0, 0.0, 3.0, 1.0}, {0.1, 1.0, 0.25, 0.5}},      // 1 / (1 + f)
      {{1.0, -9.0, 0.0, -1.0}, {0.5, 10.0, 1.0, 2.0}},    // 1 + |f| below zero
      {{1.0, -0.5, 0.0, -0.25}, {0.5, 1.5, 1.0, 1.25}},   // the 1 matters most near zero
      {{INF, 1.0, INF, INF}, {0.0, 1.0, 0.0, 0.0}},       // an infinite value has no weight
      {{INF, INF, INF, INF}, {1.0, 1.0, 1.0, 1.0}},       // total 0: all alike
      {{0.0, -INF, 1.0, 3.0}, {1.0, 1.0, 1.0, 1.0}},      // total not finite: all alike
  };
  for (std::size_t c = 0; c < cases.size(); ++c) {
    const std::vector<double> chosen = onlooker_choices(cases[c].values, 200);
    const auto samples = static_cast<std::size_t>(total(chosen));
    ASSERT_EQ(samples, 800u);
    for (std::size_t i = 0; i < chosen.size(); ++i) {
      const double p = cases[c].weights[i] / total(cases[c].weights);
      // Where p is 0 or 1 the tolerance is 0.
      EXPECT_NEAR(chosen[i] / static_cast<double>(samples), p, tolerance(p * (1.0 - p), samples))
          << "case " << c << " source " << i;
    }
  }
}

// The weights are those at the start of the onlooker phase: they include what the employed bees found, but not what
// the onlookers find on the way.
TEST(Abc, OnlookerWeightsAreTakenWhenThePhaseStarts) {
  const std::size_t n = 500, lucky = 123;
  // The call that finds a value so good that its source takes practically all the weight. All others find nothing.
  const auto choices_after = [&](std::size_t good_call) {
    std::size_t calls = 0;
    const ContinuousProblem problem("one find", {0.0}, {1.0}, [&, good_call](const std::vector<double>&) {
      const std::size_t call = calls++;
      return call < n ? 1.0 : call == good_call ? -1e12 : INF;
    });
    Abc abc;
    abc.initialize(problem, Params().set("food_sources", static_cast<double>(n)), 1);
    abc.step();
    const std::vector<double> sources = data(abc.population(), "source_index");
    return std::vector<double>(sources.begin() + static_cast<std::ptrdiff_t>(n), sources.end());
  };
  // Employed bee `lucky` makes the find: every onlooker follows it, but for a chance of 1 in a million.
  EXPECT_EQ(choices_after(n + lucky), std::vector<double>(n, static_cast<double>(lucky)));
  // The first onlooker makes it: the others still see 500 equal weights.
  const std::vector<double> sources = choices_after(2 * n);
  const double p = 1.0 / static_cast<double>(n);
  const auto followers = static_cast<double>(std::count(sources.begin() + 1, sources.end(), sources[0]));
  EXPECT_NEAR(followers / static_cast<double>(n - 1), p, tolerance(p * (1.0 - p), n - 1));
}

TEST(Abc, OnlookerSharesAreTheLottery) {
  struct Case {
    std::vector<double> values;
    std::vector<double> shares;
  };
  const std::vector<Case> cases = {
      {{0.0, 1.0, 3.0}, {4.0 / 7.0, 2.0 / 7.0, 1.0 / 7.0}},
      {{-1.0, 0.0}, {2.0 / 3.0, 1.0 / 3.0}},
      {{0.0, INF}, {1.0, 0.0}},
      {{INF, INF, INF}, {1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0}},   // total 0
      {{0.0, -INF, 1.0, 3.0}, {0.25, 0.25, 0.25, 0.25}},      // total not finite
  };
  for (std::size_t c = 0; c < cases.size(); ++c) {
    SCOPED_TRACE(testing::Message() << "case " << c);
    const std::size_t n = cases[c].values.size();
    Abc abc;
    abc.initialize(fixed_values(cases[c].values), Params().set("food_sources", static_cast<double>(n)), 1);
    abc.step();
    const Population pop = abc.population();
    ASSERT_NE(pop.channel("onlooker_shares"), nullptr);
    ASSERT_EQ(data(pop, "onlooker_shares").size(), n);
    for (std::size_t i = 0; i < n; ++i) {
      EXPECT_DOUBLE_EQ(data(pop, "onlooker_shares")[i], cases[c].shares[i]) << "source " << i;
    }
  }
}

TEST(Abc, SharesAreReadyWhenTheOnlookersStart) {
  const std::size_t n = 5;
  Abc abc;
  abc.initialize(benchmarks::rastrigin(), Params().set("food_sources", 5).set("limit", 3), 1);
  ASSERT_NE(abc.population().channel("onlooker_shares"), nullptr);
  std::vector<double> last(n, 0.0);
  std::size_t outdated = 0;  // steps in which the sources' values changed after the draw
  for (int s = 0; s < 100; ++s) {
    SCOPED_TRACE(testing::Message() << "step " << s);
    SnapshotRecorder rec;
    abc.set_observer(&rec);
    abc.step();
    abc.set_observer(nullptr);
    const Population after = abc.population();
    ASSERT_EQ(rec.at_phase.size(), 3u);
    EXPECT_EQ(data(rec.at_phase[0], "onlooker_shares"), last);

    const std::vector<double> values = data(rec.at_phase[1], "food_fitness");
    std::vector<double> weights;
    for (double f : values) weights.push_back(1.0 / (1.0 + f));  // rastrigin is never negative
    const std::vector<double> shares = data(rec.at_phase[1], "onlooker_shares");
    for (std::size_t i = 0; i < n; ++i) EXPECT_DOUBLE_EQ(shares[i], weights[i] / total(weights)) << "source " << i;
    EXPECT_NEAR(total(shares), 1.0, 1e-12);

    EXPECT_EQ(data(rec.at_phase[2], "onlooker_shares"), shares);
    EXPECT_EQ(data(after, "onlooker_shares"), shares);
    if (data(after, "food_fitness") != values) ++outdated;
    last = shares;
  }
  EXPECT_GT(outdated, 0u);
}

TEST(Abc, SourcesStartAnywhereInTheBounds) {
  const auto problem = uneven_box();
  std::vector<double> starts;
  for (Seed seed = 1; seed <= 4; ++seed) {
    Abc abc;
    abc.initialize(problem, Params().set("food_sources", 500), seed);
    const std::vector<double> food = data(abc.population(), "food_positions");
    starts.insert(starts.end(), food.begin(), food.end());
  }
  expect_uniform(starts, problem);
}

TEST(Abc, ScoutsLandAnywhereInTheBounds) {
  const auto problem = uneven_box();
  const std::size_t dims = problem.dimensions();
  Abc abc;
  abc.initialize(problem, Params().set("food_sources", 2).set("limit", 1), 1);
  std::vector<double> landings;
  for (int s = 0; s < 2000; ++s) {
    abc.step();
    const Population pop = abc.population();
    for (std::size_t i = 0; i < pop.positions.size(); ++i) {
      if (pop.roles[i / dims] == SCOUT) landings.push_back(pop.positions[i]);
    }
  }
  ASSERT_GT(landings.size(), 1000u * dims);
  expect_uniform(landings, problem);
}

TEST(Abc, BestKeepsTheFirstOfEqualPoints) {
  Abc abc;
  abc.initialize(flat(2), Params().set("limit", 1), 1);
  const std::vector<double> food = data(abc.population(), "food_positions");
  const std::vector<double> first(food.begin(), food.begin() + 2);
  for (int s = 0; s <= 20; ++s) {
    if (s > 0) abc.step();
    EXPECT_EQ(abc.best().position, first) << "step " << s;
  }
}

TEST(Abc, ReinitializingClearsTheScout) {
  Abc abc;
  // Two sources with limit 1: the first step always ends with a scout.
  const Params params = Params().set("food_sources", 2).set("limit", 1);
  abc.initialize(flat(1), params, 1);
  abc.step();
  ASSERT_EQ(scouts(abc.population()), 1u);
  abc.initialize(flat(1), params, 2);
  EXPECT_EQ(abc.population().roles, (std::vector<std::uint8_t>{EMPLOYED, EMPLOYED, ONLOOKER, ONLOOKER}));
}

TEST(Abc, ScoutFindCountsForBest) {
  // Two sources with limit 1: the four failed moves of the first step always wear one of them out, and the scout's
  // point, the seventh evaluation, is the first good one.
  std::size_t calls = 0;
  const ContinuousProblem problem("scout wins", {0.0}, {1.0},
                                  [&](const std::vector<double>&) { return ++calls == 7 ? 0.0 : 1.0; });
  Abc abc;
  abc.initialize(problem, Params().set("food_sources", 2).set("limit", 1), 1);
  abc.step();
  const Population pop = abc.population();
  ASSERT_EQ(scouts(pop), 1u);
  const std::size_t scout = pop.roles[0] == SCOUT ? 0 : 1;
  EXPECT_EQ(abc.best().fitness, 0.0);
  EXPECT_EQ(abc.best().position, std::vector<double>(1, pop.positions[scout]));
}

TEST(Abc, UseBeforeInitializeThrows) {
  Abc abc;
  EXPECT_THROW(abc.best(), std::logic_error);
  EXPECT_THROW(abc.population(), std::logic_error);
  EXPECT_THROW(abc.step(), std::logic_error);
}

// Pinned on 64-bit x86 Linux only: elsewhere, also on Linux for ARM, a compiler may fuse a multiplication and an
// addition in a move or in the objective.
#if defined(__linux__) && defined(__x86_64__)
TEST(Abc, ResultsArePinned) {
  // Chains the hash over what an observer sees at the start of every phase.
  class Hasher : public Observer {
   public:
    void on_phase(std::string_view, const OptimizerBase& o) override {
      hash = ethorithm_test::bee_hash(o.population(), hash);
      ++phases;
    }
    std::uint64_t hash = 1469598103934665603ull;
    std::size_t phases = 0;
  };
  struct Golden { bool custom; Seed seed; double best; std::size_t evaluations; std::uint64_t hash; };
  const Golden golden[] = {
      {false, 1, 1.1863281751831792e-28, 4020, 7757566848325810316ull},
      {false, 2, 8.8017593291732949e-29, 4020, 14847371680511429225ull},
      {true, 1, 0.014778233633030793, 1676, 436054097931812236ull},
      {true, 2, 0.0043380359475289785, 1671, 8966714031446382012ull},
  };
  for (const Golden& g : golden) {
    SCOPED_TRACE(testing::Message() << (g.custom ? "himmelblau" : "sphere") << " seed " << g.seed);
    Params params;
    if (g.custom) params.set("food_sources", 8).set("limit", 5);
    Hasher hasher;
    Abc abc;
    abc.set_observer(&hasher);
    abc.initialize(g.custom ? benchmarks::himmelblau() : benchmarks::sphere(), params, g.seed);
    for (int i = 0; i < 100; ++i) {
      abc.step();
      hasher.hash = ethorithm_test::bee_hash(abc.population(), hasher.hash);
    }
    EXPECT_EQ(hasher.phases, 300u);
    EXPECT_EQ(abc.best().fitness, g.best);
    EXPECT_EQ(abc.evaluations(), g.evaluations);
    EXPECT_EQ(hasher.hash, g.hash);
    if (g.custom) {
      EXPECT_GT(abc.evaluations(), 8u + 100u * 16u);  // scouts are part of what is pinned
    }
  }
}

// Long enough for scouts. The rows with limit 40 are the results of v0.10.0 with its default parameters.
TEST(Abc, OldDefaultGivesOldResults) {
  struct Golden { bool old; Seed seed; double best; std::uint64_t hash; };
  const Golden golden[] = {
      {true, 1, 0.0, 2477249141463693924ull},
      {true, 2, 0.0, 95549290250554716ull},
      {false, 1, 0.0, 7053368512632526436ull},
      {false, 2, 0.0, 15949243355160509596ull},
  };
  for (const Golden& g : golden) {
    SCOPED_TRACE(testing::Message() << (g.old ? "limit 40" : "default") << " seed " << g.seed);
    Abc abc;
    abc.initialize(benchmarks::rastrigin(5), g.old ? Params().set("limit", 40) : Params(), g.seed);
    std::uint64_t hash = ethorithm_test::bee_hash(abc.population());
    for (int i = 0; i < 400; ++i) {
      abc.step();
      hash = ethorithm_test::bee_hash(abc.population(), hash);
    }
    EXPECT_EQ(abc.best().fitness, g.best);
    EXPECT_EQ(hash, g.hash);
  }
}
#endif
