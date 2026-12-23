#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "detail/neighbour_search.hpp"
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

// The best gain of any single move that joins a stop to one from its list, tried by rebuilding the whole tour:
// 2-opt on either new leg; Or-opt on runs of 1 to 3 stops, either way round, where an end of the run lands beside
// a stop from that end's list.
double best_listed_gain(const GraphProblem& p, const NeighbourLists& lists, const Tour& t) {
  const std::size_t n = t.size();
  const auto lists_stop = [&](std::size_t of, std::size_t stop) {
    return std::find(lists.of(of), lists.of(of) + lists.k(), stop) != lists.of(of) + lists.k();
  };
  const double base = p.tour_length(t);
  double best = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = i + 2; j < n; ++j) {
      const std::size_t a = t[i], b = t[i + 1], c = t[j], d = t[(j + 1) % n];
      if (d == a) continue;
      if (!lists_stop(a, c) && !lists_stop(c, a) && !lists_stop(b, d) && !lists_stop(d, b)) continue;
      Tour u = t;
      std::reverse(u.begin() + static_cast<std::ptrdiff_t>(i) + 1, u.begin() + static_cast<std::ptrdiff_t>(j) + 1);
      best = std::max(best, base - p.tour_length(u));
    }
  }
  for (std::size_t len = 1; len <= 3; ++len) {
    for (std::size_t i = 0; i < n; ++i) {
      Tour rest = t;
      std::rotate(rest.begin(), rest.begin() + static_cast<std::ptrdiff_t>(i), rest.end());
      Tour run(rest.begin(), rest.begin() + static_cast<std::ptrdiff_t>(len));
      rest.erase(rest.begin(), rest.begin() + static_cast<std::ptrdiff_t>(len));
      for (int turned = 0; turned < 2; ++turned) {
        for (std::size_t k = 0; k + 1 < rest.size(); ++k) {
          if (!lists_stop(run.front(), rest[k]) && !lists_stop(run.back(), rest[k + 1])) continue;
          Tour u = rest;
          u.insert(u.begin() + static_cast<std::ptrdiff_t>(k) + 1, run.begin(), run.end());
          best = std::max(best, base - p.tour_length(u));
        }
        std::reverse(run.begin(), run.end());
      }
    }
  }
  return best;
}

// Symmetric costs whose sums overflow; with `mixed`, about half of them are ordinary ones instead.
GraphProblem huge_costs(std::size_t n, Seed seed, bool mixed) {
  Rng rng(seed);
  std::vector<double> cost(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < i; ++j) {
      const bool ordinary = mixed && rng.uniform() < 0.5;
      cost[i * n + j] = cost[j * n + i] = ordinary ? rng.uniform() : rng.uniform(0.85e308, 1.7e308);
    }
  }
  return GraphProblem("huge", std::vector<Point2>(n, Point2{0, 0}), cost);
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

// Checked for these seeds, not guaranteed: a call that finds nothing can still leave a listed move behind. When
// written, that happened for 3 of 1000 seeds at k = 5.
TEST(NeighbourSearch, NothingIsLeftOnceACallFindsNothing) {
  for (const std::size_t k : {5u, 10u}) {
    for (Seed s = 1; s <= 20; ++s) {
      const GraphProblem p = tsp::random(40, s);
      const NeighbourLists lists(p, k);
      Tour t = nearest_neighbour(p, 0);
      for (bool moved = true; moved;) {
        LocalSearchStats stats;
        local_search(p, lists, t, &stats);
        moved = stats.two_opt_moves + stats.or_opt_moves > 0;
      }
      EXPECT_LE(best_listed_gain(p, lists, t), 1e-9 * p.tour_length(t)) << "k " << k << " seed " << s;
    }
  }
}

// One move improves this tour: legs 0-1 and 6-7 (5 each) for 0-6, longer than both, and the short 1-7. So only 1
// and 7 can find it, looking back along the tour; along the reversed tour they look forward.
TEST(NeighbourSearch, LooksFromBothEndsOfALeg) {
  const std::size_t n = 12;
  std::vector<double> cost(n * n, 10.0);
  const auto set = [&](std::size_t a, std::size_t b, double c) { cost[a * n + b] = cost[b * n + a] = c; };
  for (std::size_t i = 0; i < n; ++i) set(i, (i + 1) % n, 1.0);
  set(0, 1, 5.0);
  set(6, 7, 5.0);
  set(0, 6, 6.0);
  set(1, 7, 1.0);
  const GraphProblem p("swap", std::vector<Point2>(n, Point2{0, 0}), cost);
  const Tour onward = identity(n);
  const Tour back(onward.rbegin(), onward.rend());
  for (Tour t : {onward, back}) {
    LocalSearchStats stats;
    local_search(p, NeighbourLists(p, 5), t, &stats);
    EXPECT_EQ(p.tour_length(t), 17.0);
    EXPECT_EQ(stats.two_opt_moves, 1u);
    EXPECT_EQ(stats.or_opt_moves, 0u);
  }
}

// Waking every stop whose legs a move changed is what makes one call nearly enough. Measured when written: a
// second call improved 29 of 100 such tours, against 74 or more when a move woke only one stop.
TEST(NeighbourSearch, ASecondCallSeldomHelps) {
  int improved = 0;
  for (Seed s = 1; s <= 100; ++s) {
    const GraphProblem p = tsp::random(150, s);
    const NeighbourLists lists(p, 10);
    Tour t = nearest_neighbour(p, 0);
    local_search(p, lists, t);
    LocalSearchStats stats;
    local_search(p, lists, t, &stats);
    if (stats.two_opt_moves + stats.or_opt_moves > 0) ++improved;
  }
  EXPECT_LT(improved, 50);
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

// Four groups of four stops at the corners of a square, visited in a crossing order. Lists must be long enough to
// leave the group and reach the right other groups: 8 is, while 4 or 5 would only reach one other group. A list of 3
// holds nothing but the stop's own group, so the crossing between the groups stays.
TEST(NeighbourSearch, ListsLongerThanAGroupMendLegsBetweenGroups) {
  std::vector<Point2> points;
  for (const Point2 corner : {Point2{0, 0}, Point2{10, 0}, Point2{10, 10}, Point2{0, 10}}) {
    points.insert(points.end(), 4, corner);
  }
  const GraphProblem p = GraphProblem::from_points("groups", points);
  Tour crossing;
  for (const std::size_t group : {0u, 2u, 1u, 3u}) {
    for (std::size_t i = 0; i < 4; ++i) crossing.push_back(4 * group + i);
  }
  ASSERT_GT(p.tour_length(crossing), 48.0);
  Tour full = crossing;
  local_search(p, full);
  EXPECT_DOUBLE_EQ(p.tour_length(full), 40.0);
  Tour listed = crossing;
  local_search(p, NeighbourLists(p, 8), listed);
  EXPECT_DOUBLE_EQ(p.tour_length(listed), 40.0);
  Tour short_lists = crossing;
  local_search(p, NeighbourLists(p, 3), short_lists);
  EXPECT_DOUBLE_EQ(p.tour_length(short_lists), p.tour_length(crossing));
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

// The public functions reject costs that depend on direction. The search behind them must end on such costs all
// the same, although a move can look better one way round only.
TEST(NeighbourSearch, EndsWhenCostsDependOnDirection) {
  const std::size_t n = 12;
  for (Seed s = 1; s <= 50; ++s) {
    Rng rng(s);
    std::vector<double> cost(n * n);
    for (double& c : cost) c = 1e-10 * rng.uniform();
    // The search reads each leg from its lower stop to its higher one; the lists come from the same costs.
    std::vector<double> one_way = cost;
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < i; ++j) one_way[i * n + j] = cost[j * n + i];
    }
    const std::vector<Point2> points(n, Point2{0, 0});
    const GraphProblem p("tiny", points, cost);
    const NeighbourLists lists(GraphProblem("one way", points, one_way), 5);
    Tour t = identity(n);
    EXPECT_THROW(local_search(p, lists, t), std::invalid_argument);
    detail::local_search(detail::costs_of(p), lists, t);
    EXPECT_TRUE(is_tour_from(t, n, 0));
  }
}

// Gains turn into infinity or NaN here; neither may pass for an improvement, or the search never ends.
TEST(NeighbourSearch, EndsWhenHugeCostsOverflow) {
  const std::size_t n = 12;
  for (const bool mixed : {false, true}) {
    for (Seed s = 1; s <= 20; ++s) {
      SCOPED_TRACE(testing::Message() << "mixed " << mixed << " seed " << s);
      const GraphProblem p = huge_costs(n, s, mixed);
      for (Tour t : {identity(n), nearest_neighbour(p, 0)}) {
        const double before = p.tour_length(t);
        local_search(p, NeighbourLists(p, 5), t);
        EXPECT_TRUE(is_tour_from(t, n, 0));
        EXPECT_LE(p.tour_length(t), before);
      }
      for (const char* id : {"aco", "mmas"}) {
        const auto ants = make_graph(id);
        ants->initialize(p, polish_with(5), s);
        for (int round = 0; round < 5; ++round) ants->step();
        const Population pop = ants->population();
        const auto& tours = pop.channel("tour")->data;
        for (std::size_t a = 0; a < pop.size(); ++a) {
          const auto at = tours.begin() + static_cast<std::ptrdiff_t>(a * n);
          const Tour t(at, at + static_cast<std::ptrdiff_t>(n));
          EXPECT_TRUE(is_tour_from(t, n, t[0]));
        }
      }
    }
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
