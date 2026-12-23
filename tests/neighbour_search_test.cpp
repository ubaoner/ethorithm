#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "ethorithm/heuristics/tsp_heuristics.hpp"
#include "ethorithm/problems/tsp.hpp"
#include "ethorithm/registry.hpp"

using namespace ethorithm;
using namespace ethorithm::heuristics;

namespace {

bool is_tour_from(const Tour& t, std::size_t n, std::size_t first) {
  if (t.size() != n || t.empty() || t[0] != first) return false;
  std::vector<bool> seen(n, false);
  for (std::size_t c : t) {
    if (c >= n || seen[c]) return false;
    seen[c] = true;
  }
  return true;
}

Tour identity(std::size_t n) {
  Tour t;
  for (std::size_t i = 0; i < n; ++i) t.push_back(i);
  return t;
}

Params polish_with(int neighbour_count) {
  Params p;
  p.set("local_search", 1);
  p.set("neighbour_count", neighbour_count);
  return p;
}

}  // namespace

TEST(NeighbourSearch, ListsAreSortedAndCapped) {
  const GraphProblem p = tsp::grid(3, 3);
  const NeighbourLists lists(p, 50);
  ASSERT_EQ(lists.k(), 8u);
  for (std::size_t i = 0; i < 9; ++i) {
    const std::size_t* list = lists.of(i);
    for (std::size_t r = 0; r < 8; ++r) {
      EXPECT_NE(list[r], i);
      if (r == 0) continue;
      const double previous = p.cost(i, list[r - 1]);
      EXPECT_LE(previous, p.cost(i, list[r]));
      if (previous == p.cost(i, list[r])) {
        EXPECT_LT(list[r - 1], list[r]);
      }
    }
  }
  // Around the centre of the grid: the four sides, then the four corners.
  EXPECT_EQ(std::vector<std::size_t>(lists.of(4), lists.of(4) + 8), (std::vector<std::size_t>{1, 3, 5, 7, 0, 2, 6, 8}));

  // A shorter list is the start of the full one.
  const NeighbourLists three(p, 3);
  ASSERT_EQ(three.k(), 3u);
  for (std::size_t i = 0; i < 9; ++i) EXPECT_TRUE(std::equal(three.of(i), three.of(i) + 3, lists.of(i)));

  EXPECT_THROW(NeighbourLists(p, 0), std::invalid_argument);
  EXPECT_THROW(lists.of(9), std::out_of_range);
}

TEST(NeighbourSearch, NeverLongerAndStillATour) {
  for (Seed s = 1; s <= 20; ++s) {
    const GraphProblem p = tsp::random(80, s);
    Tour t = nearest_neighbour(p, 0);
    const double before = p.tour_length(t);
    LocalSearchStats stats;
    local_search(p, NeighbourLists(p), t, &stats);
    EXPECT_TRUE(is_tour_from(t, 80, 0));
    EXPECT_LE(p.tour_length(t), before);
    EXPECT_GT(stats.two_opt_moves, 0u);
    EXPECT_GT(stats.or_opt_moves, 0u);
  }
}

TEST(NeighbourSearch, CloseToFullSearch) {
  double full = 0.0;
  double listed = 0.0;
  for (Seed s = 1; s <= 10; ++s) {
    const GraphProblem p = tsp::random(150, s);
    Tour a = nearest_neighbour(p, 0);
    Tour b = a;
    local_search(p, a);
    local_search(p, NeighbourLists(p, 10), b);
    full += p.tour_length(a);
    listed += p.tour_length(b);
  }
  RecordProperty("full_mean", std::to_string(full / 10));
  RecordProperty("listed_mean", std::to_string(listed / 10));
  EXPECT_LE(listed / 10, 1.02 * (full / 10));
}

TEST(NeighbourSearch, CoincidentStops) {
  const GraphProblem p = GraphProblem::from_points("same", std::vector<Point2>(20, Point2{0, 0}));
  Tour t = identity(20);
  LocalSearchStats stats;
  local_search(p, NeighbourLists(p, 5), t, &stats);
  EXPECT_TRUE(is_tour_from(t, 20, 0));
  EXPECT_EQ(p.tour_length(t), 0.0);
  EXPECT_EQ(stats.two_opt_moves + stats.or_opt_moves, 0u);
}

TEST(NeighbourSearch, TinyProblems) {
  for (std::size_t n = 3; n <= 5; ++n) {
    for (Seed s = 1; s <= 20; ++s) {
      const GraphProblem p = tsp::random(n, s);
      Tour t = identity(n);
      std::rotate(t.begin(), t.begin() + 1, t.end());
      const double before = p.tour_length(t);
      local_search(p, NeighbourLists(p), t);
      EXPECT_TRUE(is_tour_from(t, n, 0));
      EXPECT_LE(p.tour_length(t), before + 1e-12);
    }
  }
}

TEST(NeighbourSearch, RejectsMismatchAndAsymmetric) {
  const GraphProblem p = tsp::random(6, 1);
  const NeighbourLists lists(p, 3);
  Tour five = identity(5);
  EXPECT_THROW(local_search(tsp::random(5, 1), lists, five), std::invalid_argument);
  Tour repeated{0, 1, 2, 3, 4, 4};
  EXPECT_THROW(local_search(p, lists, repeated), std::invalid_argument);

  std::vector<double> cost(36, 1.0);
  cost[1] = 2.0;  // 0 -> 1 only
  const GraphProblem asymmetric("asym", p.points(), cost);
  Tour six = identity(6);
  EXPECT_THROW(local_search(asymmetric, lists, six), std::invalid_argument);
  EXPECT_THROW(NeighbourLists(asymmetric, 3), std::invalid_argument);
}

// Costs this small count as symmetric whatever their direction, so a move can look better one way round only.
TEST(NeighbourSearch, EndsWhenTinyCostsDependOnDirection) {
  const std::size_t n = 12;
  for (Seed s = 1; s <= 50; ++s) {
    Rng rng(s);
    std::vector<double> cost(n * n);
    for (double& c : cost) c = 1e-10 * rng.uniform();
    const GraphProblem p("tiny", std::vector<Point2>(n, Point2{0, 0}), cost);
    ASSERT_TRUE(p.is_symmetric());
    Tour t = identity(n);
    local_search(p, NeighbourLists(p, 5), t);
    EXPECT_TRUE(is_tour_from(t, n, 0));
  }
}

TEST(NeighbourSearch, DefaultIsUnchanged) {
  const GraphProblem p = tsp::random(40, 3);
  for (const char* id : {"aco", "mmas"}) {
    SCOPED_TRACE(id);
    Params unset;
    unset.set("local_search", 1);
    const auto a = make_graph(id);
    const auto b = make_graph(id);
    a->initialize(p, unset, 1);
    b->initialize(p, polish_with(0), 1);
    for (int round = 0; round < 20; ++round) {
      a->step();
      b->step();
    }
    EXPECT_EQ(a->best().position, b->best().position);
    EXPECT_EQ(a->best().fitness, b->best().fitness);
    EXPECT_EQ(a->population().channel("pheromone")->data, b->population().channel("pheromone")->data);
  }
}

TEST(NeighbourSearch, NoEffectWithoutLocalSearch) {
  const GraphProblem p = tsp::random(30, 3);
  Params lists_only;
  lists_only.set("neighbour_count", 10);
  for (const char* id : {"aco", "mmas"}) {
    SCOPED_TRACE(id);
    const auto a = make_graph(id);
    const auto b = make_graph(id);
    a->initialize(p, {}, 1);
    b->initialize(p, lists_only, 1);
    for (int round = 0; round < 10; ++round) {
      a->step();
      b->step();
    }
    EXPECT_EQ(a->best().position, b->best().position);
    EXPECT_EQ(a->population().channel("pheromone")->data, b->population().channel("pheromone")->data);
  }
}

// In the first round both runs draw the same walks, as long as polishing draws no random numbers.
TEST(NeighbourSearch, AntsKeepTheirStartAndTheRandomSequence) {
  const std::size_t n = 60;
  const GraphProblem p = tsp::random(n, 3);
  for (const char* id : {"aco", "mmas"}) {
    SCOPED_TRACE(id);
    const auto full = make_graph(id);
    const auto listed = make_graph(id);
    full->set_explain(true);
    listed->set_explain(true);
    full->initialize(p, polish_with(0), 1);
    listed->initialize(p, polish_with(8), 1);
    full->step();
    listed->step();
    const Population a = full->population();
    const Population b = listed->population();
    const auto& raw = b.channel("explain_raw_tours")->data;
    EXPECT_EQ(a.channel("explain_raw_tours")->data, raw);
    const auto& tours = b.channel("tour")->data;
    for (std::size_t k = 0; k < b.size(); ++k) {
      const auto at = static_cast<std::ptrdiff_t>(k * n);
      const auto end = static_cast<std::ptrdiff_t>((k + 1) * n);
      Tour polished(tours.begin() + at, tours.begin() + end);
      Tour walk(raw.begin() + at, raw.begin() + end);
      EXPECT_TRUE(is_tour_from(polished, n, walk[0]));
      EXPECT_DOUBLE_EQ(b.fitness[k], p.tour_length(polished));
      EXPECT_LT(b.fitness[k], p.tour_length(walk));
    }
  }
}

TEST(NeighbourSearch, CountIsCappedAndChecked) {
  for (const char* id : {"aco", "mmas"}) {
    SCOPED_TRACE(id);
    const auto ants = make_graph(id);
    const auto schema = ants->schema();
    const auto it =
        std::find_if(schema.begin(), schema.end(), [](const ParamSpec& s) { return s.name == "neighbour_count"; });
    ASSERT_NE(it, schema.end());
    EXPECT_EQ(it->type, ParamType::Integer);
    EXPECT_EQ(it->min, 0);
    EXPECT_EQ(it->max, 50);
    EXPECT_EQ(it->default_value, 0);
    ants->initialize(tsp::random(5, 1), polish_with(50), 1);
    for (int round = 0; round < 5; ++round) ants->step();
    EXPECT_EQ(ants->best().position.size(), 5u);
  }
}
