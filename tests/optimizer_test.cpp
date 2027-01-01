#include <gtest/gtest.h>

#include <cstddef>
#include <functional>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "ethorithm/algorithms/abc.hpp"
#include "ethorithm/algorithms/aco.hpp"
#include "ethorithm/algorithms/ga.hpp"
#include "ethorithm/algorithms/ga_binary.hpp"
#include "ethorithm/algorithms/mmas.hpp"
#include "ethorithm/algorithms/nearest_untangle.hpp"
#include "ethorithm/algorithms/pso.hpp"
#include "ethorithm/observer.hpp"
#include "ethorithm/optimizer.hpp"
#include "ethorithm/params.hpp"
#include "ethorithm/population.hpp"
#include "ethorithm/problems/graph_problem.hpp"
#include "ethorithm/problems/benchmarks.hpp"
#include "ethorithm/problems/tsp.hpp"
#include "support/random_search.hpp"

using namespace ethorithm;
using ethorithm::testing::RandomSearch;

namespace {

class RecordingObserver : public Observer {
 public:
  void on_phase(std::string_view phase, const OptimizerBase& optimizer) override {
    phases.emplace_back(phase);
    // Observers may inspect the optimizer synchronously from inside a phase.
    sizes.push_back(optimizer.population().size());
    phase_iterations.push_back(optimizer.iteration());
  }
  void on_iteration_end(const OptimizerBase& optimizer) override {
    ++iteration_ends;
    end_iterations.push_back(optimizer.iteration());
  }

  std::vector<std::string> phases;
  std::vector<std::size_t> sizes;
  std::vector<std::size_t> phase_iterations;
  std::vector<std::size_t> end_iterations;
  std::size_t iteration_ends = 0;
};

// Copying or moving through a base reference would leave the rest of the object as it was, so it must not compile.
template <class Base, class Derived>
constexpr bool cannot_be_sliced() {
  return !std::is_copy_assignable_v<Base> && !std::is_move_assignable_v<Base> &&
         !std::is_assignable_v<Base&, const Derived&> && !std::is_assignable_v<Base&, Derived&&>;
}
static_assert(cannot_be_sliced<OptimizerBase, Aco>());
static_assert(cannot_be_sliced<ContinuousOptimizer, Pso>());
static_assert(cannot_be_sliced<GraphOptimizer, Aco>());
static_assert(cannot_be_sliced<BinaryOptimizer, GaBinary>());
static_assert(cannot_be_sliced<detail::AntColony, Aco>());
static_assert(cannot_be_sliced<detail::AntColony, Mmas>());

template <class T>
constexpr bool copies_and_moves() {
  return std::is_copy_constructible_v<T> && std::is_copy_assignable_v<T> && std::is_move_constructible_v<T> &&
         std::is_move_assignable_v<T>;
}
static_assert(copies_and_moves<Abc>());
static_assert(copies_and_moves<Aco>());
static_assert(copies_and_moves<Ga>());
static_assert(copies_and_moves<GaBinary>());
static_assert(copies_and_moves<Mmas>());
static_assert(copies_and_moves<NearestUntangle>());
static_assert(copies_and_moves<Pso>());
static_assert(std::is_nothrow_move_constructible_v<Aco> && std::is_nothrow_move_assignable_v<Aco>);
static_assert(std::is_nothrow_move_constructible_v<Mmas> && std::is_nothrow_move_assignable_v<Mmas>);

// The built-in optimizers' internals are implementation details: derive from the problem-kind bases instead.
static_assert(std::is_final_v<Abc>);
static_assert(std::is_final_v<Aco>);
static_assert(std::is_final_v<Ga>);
static_assert(std::is_final_v<GaBinary>);
static_assert(std::is_final_v<Mmas>);
static_assert(std::is_final_v<NearestUntangle>);
static_assert(std::is_final_v<Pso>);

}  // namespace

TEST(Optimizer, StepBeforeInitializeThrows) {
  RandomSearch rs;
  EXPECT_THROW(rs.step(), std::logic_error);
}

TEST(Optimizer, BestBeforeInitializeThrows) {
  RandomSearch rs;
  EXPECT_THROW(rs.best(), std::logic_error);
}

TEST(Optimizer, ProblemBeforeInitializeThrows) {
  RandomSearch rs;
  EXPECT_FALSE(rs.initialized());
  EXPECT_THROW(rs.problem(), std::logic_error);
}

TEST(Optimizer, CountsIterationsAndEvaluations) {
  RandomSearch rs;
  rs.initialize(benchmarks::sphere(), Params().set("samples", 5), 1);
  EXPECT_TRUE(rs.initialized());
  for (int i = 0; i < 3; ++i) rs.step();
  EXPECT_EQ(rs.iteration(), 3u);
  EXPECT_EQ(rs.evaluations(), 15u);
}

TEST(Optimizer, ObserverSeesPhasesInOrder) {
  RandomSearch rs;
  RecordingObserver obs;
  rs.set_observer(&obs);
  rs.initialize(benchmarks::sphere(), Params().set("samples", 4), 2);
  rs.step();
  rs.step();
  const std::vector<std::string> expected{"sample", "update_best", "sample", "update_best"};
  EXPECT_EQ(obs.phases, expected);
  EXPECT_EQ(obs.iteration_ends, 2u);
  EXPECT_EQ(obs.sizes, (std::vector<std::size_t>{4, 4, 4, 4}));
  // Timing contract: phases of step N+1 see iteration() == N; on_iteration_end
  // runs after the increment.
  EXPECT_EQ(obs.phase_iterations, (std::vector<std::size_t>{0, 0, 1, 1}));
  EXPECT_EQ(obs.end_iterations, (std::vector<std::size_t>{1, 2}));
}

TEST(Optimizer, ObserverNotCalledFromInitialize) {
  RandomSearch rs;
  RecordingObserver obs;
  rs.set_observer(&obs);
  rs.initialize(benchmarks::sphere(), Params().set("samples", 4), 2);
  EXPECT_TRUE(obs.phases.empty());
  EXPECT_EQ(obs.iteration_ends, 0u);
}

TEST(Optimizer, DetachedObserverIsNotCalled) {
  RandomSearch rs;
  RecordingObserver obs;
  rs.set_observer(&obs);
  rs.initialize(benchmarks::sphere(), Params(), 2);
  rs.step();
  rs.set_observer(nullptr);
  rs.step();
  EXPECT_EQ(obs.phases.size(), 2u);
  EXPECT_EQ(obs.iteration_ends, 1u);
}

TEST(Optimizer, NoObserverIsFine) {
  RandomSearch rs;
  rs.initialize(benchmarks::sphere(), Params(), 4);
  EXPECT_NO_THROW(rs.step());
  EXPECT_EQ(rs.iteration(), 1u);
  EXPECT_EQ(rs.evaluations(), 10u);  // schema default
}

TEST(Optimizer, InvalidParamsThrowOnInitialize) {
  RandomSearch rs;
  EXPECT_THROW(rs.initialize(benchmarks::sphere(), Params().set("samples", 0), 1),
               std::invalid_argument);
  EXPECT_FALSE(rs.initialized());
}

TEST(Optimizer, FailedReinitializeKeepsPreviousState) {
  RandomSearch rs;
  rs.initialize(benchmarks::sphere(3), Params().set("samples", 5), 1);
  rs.step();
  rs.step();
  const double best = rs.best().fitness;
  EXPECT_THROW(rs.initialize(benchmarks::sphere(2), Params().set("samples", 0), 9),
               std::invalid_argument);
  EXPECT_TRUE(rs.initialized());
  EXPECT_EQ(rs.iteration(), 2u);
  EXPECT_EQ(rs.evaluations(), 10u);
  EXPECT_EQ(rs.problem().dimensions(), 3u);
  EXPECT_EQ(rs.best().fitness, best);
  EXPECT_NO_THROW(rs.step());
}

TEST(Optimizer, ReinitializeResetsEverything) {
  RandomSearch a;
  a.initialize(benchmarks::sphere(), Params().set("samples", 7), 3);
  for (int i = 0; i < 5; ++i) a.step();
  a.initialize(benchmarks::sphere(), Params().set("samples", 5), 9);
  for (int i = 0; i < 4; ++i) a.step();

  RandomSearch b;
  b.initialize(benchmarks::sphere(), Params().set("samples", 5), 9);
  for (int i = 0; i < 4; ++i) b.step();

  EXPECT_EQ(a.iteration(), b.iteration());
  EXPECT_EQ(a.evaluations(), b.evaluations());
  EXPECT_EQ(a.best().fitness, b.best().fitness);
  EXPECT_EQ(a.best().position, b.best().position);
  EXPECT_EQ(a.population().positions, b.population().positions);
  EXPECT_EQ(a.population().fitness, b.population().fitness);
}

namespace {

// Minimal GraphOptimizer to exercise the GraphProblem instantiation.
class NullTour : public GraphOptimizer {
 public:
  std::string_view id() const override { return "null_tour"; }
  std::string_view name() const override { return "Null Tour"; }
  ParamSchema schema() const override { return {}; }
  std::vector<std::string_view> phases() const override { return {"measure"}; }
  Population population() const override { return Population{}; }
  Solution best() const override { return Solution{{}, length_}; }

 protected:
  void do_initialize(const ResolvedParams&) override { length_ = 0.0; }
  void do_step() override {
    Tour tour(problem().size());
    for (std::size_t i = 0; i < tour.size(); ++i) tour[i] = i;
    length_ = problem().tour_length(tour);
    count_evaluations();
    announce("measure");
  }

 private:
  double length_ = 0.0;
};

}  // namespace

TEST(Optimizer, GraphOptimizerWorks) {
  NullTour nt;
  EXPECT_THROW(nt.problem(), std::logic_error);
  nt.initialize(GraphProblem::from_points("square", {{0, 0}, {1, 0}, {1, 1}, {0, 1}}), Params(), 1);
  EXPECT_EQ(nt.problem().size(), 4u);
  nt.step();
  EXPECT_DOUBLE_EQ(nt.best().fitness, 4.0);
  EXPECT_EQ(nt.evaluations(), 1u);
}

namespace {

// RandomSearch whose do_initialize throws after partially building state.
class ThrowingSearch : public RandomSearch {
 public:
  bool fail = false;

 protected:
  void do_initialize(const ResolvedParams& params) override {
    RandomSearch::do_initialize(params);
    (void)rng().uniform();        // rng usable during do_initialize
    (void)problem().dimensions();  // problem usable during do_initialize
    if (fail) throw std::invalid_argument("samples: incompatible with problem");
  }
};

void expect_uninitialized(ThrowingSearch& ts) {
  EXPECT_FALSE(ts.initialized());
  EXPECT_THROW(ts.step(), std::logic_error);
  EXPECT_THROW(ts.best(), std::logic_error);
  EXPECT_THROW(ts.population(), std::logic_error);
  EXPECT_THROW(ts.problem(), std::logic_error);
  EXPECT_EQ(ts.iteration(), 0u);
  EXPECT_EQ(ts.evaluations(), 0u);
}

}  // namespace

TEST(Optimizer, ThrowingDoInitializeLeavesUninitialized) {
  ThrowingSearch fresh;
  fresh.fail = true;
  EXPECT_THROW(fresh.initialize(benchmarks::sphere(), Params(), 1), std::invalid_argument);
  expect_uninitialized(fresh);

  ThrowingSearch used;
  used.initialize(benchmarks::sphere(), Params().set("samples", 3), 1);
  used.step();
  used.step();
  used.fail = true;
  EXPECT_THROW(used.initialize(benchmarks::sphere(), Params(), 2), std::invalid_argument);
  expect_uninitialized(used);

  // Recovers on a later successful initialize.
  used.fail = false;
  used.initialize(benchmarks::sphere(), Params().set("samples", 3), 2);
  EXPECT_NO_THROW(used.step());
  EXPECT_EQ(used.evaluations(), 3u);
}

namespace {

// RandomSearch with explain storage of two parts, the second of which may fail to allocate.
class ThrowingExplain : public RandomSearch {
 public:
  bool fail = false;
  std::vector<double> first;
  std::vector<double> second;

 protected:
  void on_explain_changed() override {
    if (!explain()) {
      first.clear();
      second.clear();
      return;
    }
    first.assign(4, 0.0);
    if (fail) throw std::bad_alloc();
    second.assign(4, 0.0);
  }
  void do_step() override {
    if (explain()) second.at(3) = 1.0;  // throws without storage
    RandomSearch::do_step();
  }
};

}  // namespace

TEST(Optimizer, FailedSetExplainLeavesItOff) {
  ThrowingExplain search;
  search.initialize(benchmarks::sphere(), Params(), 1);
  search.fail = true;
  EXPECT_THROW(search.set_explain(true), std::bad_alloc);
  EXPECT_FALSE(search.explain());
  EXPECT_TRUE(search.first.empty());
  EXPECT_NO_THROW(search.step());

  // The next call tries again.
  search.fail = false;
  search.set_explain(true);
  EXPECT_TRUE(search.explain());
  EXPECT_NO_THROW(search.step());
  EXPECT_EQ(search.second, (std::vector<double>{0.0, 0.0, 0.0, 1.0}));
}

TEST(Population, ChannelLookup) {
  Population pop;
  pop.dimensions = 1;
  pop.fitness = {1.0, 2.0};
  pop.positions = {0.0, 1.0};
  pop.roles = {0, 0};
  pop.role_names = {"agent"};
  pop.channels.push_back(Channel{"x", ChannelScope::Agent, 1, {3.0, 4.0}});
  pop.channels.push_back(Channel{"g", ChannelScope::Global, 2, {5.0, 6.0}});
  EXPECT_EQ(pop.size(), 2u);
  const Channel* x = pop.channel("x");
  ASSERT_NE(x, nullptr);
  EXPECT_EQ(x->data, (std::vector<double>{3.0, 4.0}));
  const Channel* g = pop.channel("g");
  ASSERT_NE(g, nullptr);
  EXPECT_EQ(g->scope, ChannelScope::Global);
  EXPECT_EQ(pop.channel("missing"), nullptr);
}

namespace {

BinaryProblem ones() {
  return BinaryProblem("ones", 6, [](const BinaryProblem::Choices& x) {
    double sum = 0.0;
    for (const auto choice : x) sum += choice;
    return -sum;
  });
}

// What an optimizer that was moved from must do: say that it is not initialized, and take a new run.
template <class Algorithm, class Problem>
void expect_moved_from_is_uninitialized(const Problem& problem) {
  Algorithm a, twin;
  a.initialize(problem, {}, 1);
  twin.initialize(problem, {}, 1);

  Algorithm b = std::move(a);
  EXPECT_FALSE(a.initialized());
  EXPECT_THROW(a.step(), std::logic_error);
  EXPECT_THROW(a.best(), std::logic_error);
  EXPECT_THROW(a.population(), std::logic_error);
  EXPECT_THROW(a.problem(), std::logic_error);

  Algorithm c;
  c = std::move(b);
  EXPECT_FALSE(b.initialized());
  EXPECT_THROW(b.step(), std::logic_error);
  EXPECT_THROW(b.problem(), std::logic_error);

  c.step();
  twin.step();
  EXPECT_EQ(c.population().positions, twin.population().positions);
  EXPECT_EQ(c.best().fitness, twin.best().fitness);
  EXPECT_EQ(c.iteration(), 1u);
  EXPECT_EQ(c.evaluations(), twin.evaluations());

  a.initialize(problem, {}, 1);
  EXPECT_NO_THROW(a.step());
  EXPECT_EQ(a.population().positions, twin.population().positions);
}

}  // namespace

TEST(Optimizer, MovedFromIsNotInitialized) {
  expect_moved_from_is_uninitialized<Pso>(benchmarks::sphere());
  expect_moved_from_is_uninitialized<Ga>(benchmarks::sphere());
  expect_moved_from_is_uninitialized<Abc>(benchmarks::sphere());
  expect_moved_from_is_uninitialized<GaBinary>(ones());
  expect_moved_from_is_uninitialized<Aco>(tsp::random(8, 1));
  expect_moved_from_is_uninitialized<Mmas>(tsp::random(8, 1));
  expect_moved_from_is_uninitialized<NearestUntangle>(tsp::random(8, 1));
}

namespace {

// Calls back at the start of every phase and at the end of every iteration.
class Callback : public Observer {
 public:
  explicit Callback(std::function<void()> call) : call_(std::move(call)) {}
  void on_phase(std::string_view, const OptimizerBase&) override { call_(); }
  void on_iteration_end(const OptimizerBase&) override { call_(); }

 private:
  std::function<void()> call_;
};

}  // namespace

// Without the check, step() from an observer calls itself until the stack is full.
TEST(Optimizer, ObserverCannotStepOrInitializeIt) {
  Aco aco, twin;
  aco.initialize(tsp::random(8, 1), {}, 1);
  twin.initialize(tsp::random(8, 1), {}, 1);
  int calls = 0;
  Callback meddler([&] {
    ++calls;
    EXPECT_THROW(aco.step(), std::logic_error);
    EXPECT_THROW(aco.initialize(tsp::random(5, 2), {}, 1), std::logic_error);
  });
  aco.set_observer(&meddler);
  for (int i = 0; i < 3; ++i) aco.step();
  EXPECT_EQ(calls, 3 * 4);  // three phases and the end of the iteration
  for (int i = 0; i < 3; ++i) twin.step();
  EXPECT_EQ(aco.iteration(), 3u);
  EXPECT_EQ(aco.population().fitness, twin.population().fitness);

  GaBinary ga;
  ga.initialize(ones(), {}, 1);
  Callback breeder([&] {
    EXPECT_THROW(ga.step(), std::logic_error);
    EXPECT_THROW(ga.breed_from({0, 1}), std::logic_error);
  });
  ga.set_observer(&breeder);
  ga.step();
  ga.breed_from({0, 1});
  EXPECT_EQ(ga.iteration(), 2u);
}

TEST(Optimizer, ObjectiveCannotStepOrInitializeItsOwnOptimizer) {
  Pso pso;
  bool meddle = true;
  const ContinuousProblem problem("meddler", {-1.0}, {1.0}, [&](const std::vector<double>& x) {
    if (meddle) {
      meddle = false;
      pso.step();
    }
    return x[0] * x[0];
  });
  EXPECT_THROW(pso.initialize(problem, {}, 1), std::logic_error);
  EXPECT_FALSE(pso.initialized());
  pso.initialize(problem, {}, 1);
  meddle = true;
  EXPECT_THROW(pso.step(), std::logic_error);
  EXPECT_NO_THROW(pso.step());  // the check does not outlive the call that failed
}

TEST(Optimizer, CopyMadeInsideACallbackIsFree) {
  Aco aco;
  aco.initialize(tsp::random(8, 1), {}, 1);
  int steps = 0;
  Callback copier([&] {
    Aco copy = aco;
    copy.set_observer(nullptr);
    copy.step();
    ++steps;
  });
  aco.set_observer(&copier);
  aco.step();
  EXPECT_EQ(steps, 4);
}
