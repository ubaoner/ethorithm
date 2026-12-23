#include <gtest/gtest.h>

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
#include "ethorithm/problems/tsp.hpp"
#include "ethorithm/registry.hpp"

using namespace ethorithm;

namespace {

class PhaseRecorder : public Observer {
 public:
  void on_phase(std::string_view phase, const OptimizerBase&) override {
    phases.emplace_back(phase);
  }
  std::vector<std::string> phases;
};

// Uniform handle over a continuous or graph optimizer plus its problem.
class Subject {
 public:
  explicit Subject(const AlgorithmInfo& info) : info_(info) {
    if (info.kind == ProblemKind::Continuous) {
      continuous_ = make_continuous(info.id);
      cproblem_ = benchmarks::rastrigin();
    } else {
      graph_ = make_graph(info.id);
      gproblem_ = tsp::random(15, 2);
    }
  }

  OptimizerBase& opt() {
    return continuous_ ? static_cast<OptimizerBase&>(*continuous_)
                       : static_cast<OptimizerBase&>(*graph_);
  }

  void initialize(const Params& params, Seed seed) {
    if (continuous_) {
      continuous_->initialize(*cproblem_, params, seed);
    } else {
      graph_->initialize(*gproblem_, params, seed);
    }
  }

 private:
  AlgorithmInfo info_;
  std::unique_ptr<ContinuousOptimizer> continuous_;
  std::unique_ptr<GraphOptimizer> graph_;
  std::optional<ContinuousProblem> cproblem_;
  std::optional<GraphProblem> gproblem_;
};

void run_steps(OptimizerBase& o, int n) {
  for (int i = 0; i < n; ++i) o.step();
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
  run_steps(reused.opt(), 4);

  Subject fresh(GetParam());
  fresh.initialize({}, 9);
  run_steps(fresh.opt(), 4);

  EXPECT_EQ(reused.opt().iteration(), fresh.opt().iteration());
  EXPECT_EQ(reused.opt().evaluations(), fresh.opt().evaluations());
  EXPECT_EQ(reused.opt().best().fitness, fresh.opt().best().fitness);
  EXPECT_EQ(reused.opt().best().position, fresh.opt().best().position);
  EXPECT_EQ(reused.opt().population().positions, fresh.opt().population().positions);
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

TEST(Registry, ListsAlgorithmsInStableOrder) {
  auto list = algorithms();
  ASSERT_EQ(list.size(), 6u);
  EXPECT_EQ(list[0].id, "pso");
  EXPECT_EQ(list[1].id, "aco");
  EXPECT_EQ(list[2].id, "nearest_untangle");
  EXPECT_EQ(list[3].id, "mmas");
  EXPECT_EQ(list[4].id, "ga");
  EXPECT_EQ(list[5].id, "abc");
}

TEST(Registry, UnknownIdThrows) {
  EXPECT_THROW(make_continuous("nope"), std::invalid_argument);
  EXPECT_THROW(make_graph("nope"), std::invalid_argument);
}

TEST(Registry, WrongKindThrows) {
  EXPECT_THROW(make_continuous("aco"), std::invalid_argument);
  EXPECT_THROW(make_graph("pso"), std::invalid_argument);
}
