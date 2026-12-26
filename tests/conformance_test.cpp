#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <ostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "ethorithm/problems/benchmarks.hpp"
#include "ethorithm/problems/knapsack.hpp"
#include "ethorithm/problems/tsp.hpp"
#include "ethorithm/registry.hpp"
#include "support/van.hpp"

using namespace ethorithm;

namespace {

class PhaseRecorder : public Observer {
 public:
  void on_phase(std::string_view phase, const OptimizerBase&) override {
    phases.emplace_back(phase);
  }
  std::vector<std::string> phases;
};

// Uniform handle over an optimizer of any kind plus its problem.
class Subject {
 public:
  explicit Subject(const AlgorithmInfo& info) : info_(info) {
    if (info.kind == ProblemKind::Continuous) {
      continuous_ = make_continuous(info.id);
      cproblem_ = benchmarks::rastrigin();
    } else if (info.kind == ProblemKind::Graph) {
      graph_ = make_graph(info.id);
      gproblem_ = tsp::random(15, 2);
    } else if (info.kind == ProblemKind::Binary) {
      binary_ = make_binary(info.id);
      bproblem_ = knapsack_problem(ethorithm_test::VAN_WEIGHTS, ethorithm_test::VAN_VALUES, ethorithm_test::VAN_LIMIT,
                                   Overweight::Worthless);
    }
  }

  OptimizerBase& opt() {
    if (continuous_) return *continuous_;
    if (graph_) return *graph_;
    return *binary_;
  }

  void initialize(const Params& params, Seed seed) {
    if (continuous_) {
      continuous_->initialize(*cproblem_, params, seed);
    } else if (graph_) {
      graph_->initialize(*gproblem_, params, seed);
    } else if (binary_) {
      binary_->initialize(*bproblem_, params, seed);
    }
  }

 private:
  AlgorithmInfo info_;
  std::unique_ptr<ContinuousOptimizer> continuous_;
  std::unique_ptr<GraphOptimizer> graph_;
  std::unique_ptr<BinaryOptimizer> binary_;
  std::optional<ContinuousProblem> cproblem_;
  std::optional<GraphProblem> gproblem_;
  std::optional<BinaryProblem> bproblem_;
};

void run_steps(OptimizerBase& o, int n) {
  for (int i = 0; i < n; ++i) o.step();
}

void expect_same_population(const Population& a, const Population& b) {
  EXPECT_EQ(a.positions, b.positions);
  EXPECT_EQ(a.fitness, b.fitness);
  EXPECT_EQ(a.roles, b.roles);
  ASSERT_EQ(a.channels.size(), b.channels.size());
  for (std::size_t c = 0; c < a.channels.size(); ++c) {
    EXPECT_EQ(a.channels[c].name, b.channels[c].name);
    EXPECT_EQ(a.channels[c].data, b.channels[c].data) << a.channels[c].name;
  }
}

std::vector<AlgorithmInfo> continuous_algorithms() {
  std::vector<AlgorithmInfo> list;
  for (const auto& info : algorithms()) {
    if (info.kind == ProblemKind::Continuous) list.push_back(info);
  }
  return list;
}

}  // namespace

namespace ethorithm {
void PrintTo(const AlgorithmInfo& info, std::ostream* os) { *os << info.id; }
}  // namespace ethorithm

class Conformance : public ::testing::TestWithParam<AlgorithmInfo> {};

TEST_P(Conformance, IdAndNameMatchRegistry) {
  Subject s(GetParam());
  EXPECT_EQ(s.opt().id(), GetParam().id);
  EXPECT_EQ(s.opt().name(), GetParam().name);
}

TEST_P(Conformance, SchemaIsValid) {
  Subject s(GetParam());
  EXPECT_NO_THROW(validate_schema(s.opt().schema()));
}

TEST_P(Conformance, AnnouncesOnlyDeclaredPhasesInOrder) {
  Subject s(GetParam());
  s.initialize({}, 1);
  PhaseRecorder rec;
  s.opt().set_observer(&rec);
  run_steps(s.opt(), 3);
  std::vector<std::string> expected;
  for (int i = 0; i < 3; ++i) {
    for (auto p : s.opt().phases()) expected.emplace_back(p);
  }
  EXPECT_EQ(rec.phases, expected);
}

TEST_P(Conformance, MinimumParamsRun) {
  Subject s(GetParam());
  Params params;
  for (const auto& spec : s.opt().schema()) params.set(spec.name, spec.min);
  s.initialize(params, 1);
  ASSERT_NO_THROW(run_steps(s.opt(), 10));
  EXPECT_TRUE(std::isfinite(s.opt().best().fitness));
  Population pop = s.opt().population();
  for (double v : pop.positions) EXPECT_TRUE(std::isfinite(v));
  for (double f : pop.fitness) EXPECT_TRUE(std::isfinite(f));
}

TEST_P(Conformance, ReuseEqualsFresh) {
  Subject reused(GetParam());
  reused.initialize({}, 3);
  run_steps(reused.opt(), 5);
  reused.initialize({}, 9);
  Subject fresh(GetParam());
  fresh.initialize({}, 9);
  expect_same_population(reused.opt().population(), fresh.opt().population());

  run_steps(reused.opt(), 4);
  run_steps(fresh.opt(), 4);

  EXPECT_EQ(reused.opt().iteration(), fresh.opt().iteration());
  EXPECT_EQ(reused.opt().evaluations(), fresh.opt().evaluations());
  EXPECT_EQ(reused.opt().best().fitness, fresh.opt().best().fitness);
  EXPECT_EQ(reused.opt().best().position, fresh.opt().best().position);
  expect_same_population(reused.opt().population(), fresh.opt().population());
}

TEST_P(Conformance, PopulationShapesConsistent) {
  Subject s(GetParam());
  s.initialize({}, 1);
  run_steps(s.opt(), 3);
  Population pop = s.opt().population();
  EXPECT_EQ(pop.positions.size(), pop.size() * pop.dimensions);
  EXPECT_EQ(pop.roles.size(), pop.size());
  for (auto r : pop.roles) EXPECT_LT(r, pop.role_names.size());
  for (const auto& c : pop.channels) {
    const std::size_t expected =
        c.scope == ChannelScope::Agent ? pop.size() * c.stride : c.stride;
    EXPECT_EQ(c.data.size(), expected) << "channel " << c.name;
  }
}

INSTANTIATE_TEST_SUITE_P(
    AllAlgorithms, Conformance, ::testing::ValuesIn(algorithms()),
    [](const ::testing::TestParamInfo<AlgorithmInfo>& info) { return info.param.id; });

class ContinuousConformance : public ::testing::TestWithParam<AlgorithmInfo> {};

// Two dimensions whose bounds do not even overlap, so using one's bounds for the other shows at once. On the second
// objective nothing is ever finite, and best() must still be a point inside the bounds.
TEST_P(ContinuousConformance, KeepsEachDimensionInItsOwnBounds) {
  const std::vector<double> lower = {-1.0, 100.0}, upper = {1.0, 300.0};
  const std::vector<ContinuousProblem::Objective> objectives = {
      [](const std::vector<double>& x) { return x[0] * x[0] + (x[1] - 200.0) * (x[1] - 200.0) / 1e4; },
      [](const std::vector<double>&) { return std::numeric_limits<double>::infinity(); }};
  for (std::size_t o = 0; o < objectives.size(); ++o) {
    SCOPED_TRACE(testing::Message() << "objective " << o);
    auto optimizer = make_continuous(GetParam().id);
    optimizer->initialize(ContinuousProblem("uneven", lower, upper, objectives[o]), {}, 1);
    std::vector<double> lowest = upper, highest = lower;
    for (int s = 0; s <= 200; ++s) {
      if (s > 0) optimizer->step();
      const Population pop = optimizer->population();
      const Solution best = optimizer->best();
      ASSERT_EQ(best.position.size(), 2u);
      std::vector<const std::vector<double>*> point_sets = {&pop.positions, &best.position};
      if (const Channel* food = pop.channel("food_positions")) point_sets.push_back(&food->data);
      for (const auto* points : point_sets) {
        for (std::size_t i = 0; i < points->size(); ++i) {
          const std::size_t d = i % 2;
          const double x = (*points)[i];
          ASSERT_TRUE(x >= lower[d] && x <= upper[d]) << "step " << s << " dimension " << d << ": " << x;
          lowest[d] = std::min(lowest[d], x);
          highest[d] = std::max(highest[d], x);
        }
      }
    }
    for (std::size_t d = 0; d < 2; ++d) {
      const double middle = 0.5 * (lower[d] + upper[d]);
      EXPECT_LT(lowest[d], middle) << "dimension " << d;
      EXPECT_GT(highest[d], middle) << "dimension " << d;
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    ContinuousAlgorithms, ContinuousConformance, ::testing::ValuesIn(continuous_algorithms()),
    [](const ::testing::TestParamInfo<AlgorithmInfo>& info) { return info.param.id; });

TEST(Registry, ListsAlgorithmsInStableOrder) {
  auto list = algorithms();
  ASSERT_EQ(list.size(), 7u);
  EXPECT_EQ(list[0].id, "pso");
  EXPECT_EQ(list[1].id, "aco");
  EXPECT_EQ(list[2].id, "nearest_untangle");
  EXPECT_EQ(list[3].id, "mmas");
  EXPECT_EQ(list[4].id, "ga");
  EXPECT_EQ(list[5].id, "abc");
  EXPECT_EQ(list[6].id, "ga_binary");
}

TEST(Registry, UnknownIdThrows) {
  EXPECT_THROW(make_continuous("nope"), std::invalid_argument);
  EXPECT_THROW(make_graph("nope"), std::invalid_argument);
  EXPECT_THROW(make_binary("nope"), std::invalid_argument);
}

TEST(Registry, WrongKindThrows) {
  EXPECT_THROW(make_continuous("aco"), std::invalid_argument);
  EXPECT_THROW(make_graph("pso"), std::invalid_argument);
  EXPECT_THROW(make_binary("ga"), std::invalid_argument);
  EXPECT_THROW(make_continuous("ga_binary"), std::invalid_argument);
  EXPECT_THROW(make_graph("ga_binary"), std::invalid_argument);
}
