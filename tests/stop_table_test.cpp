#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "ethorithm/problems/road_network.hpp"
#include "ethorithm/rng.hpp"
#include "support/failing_allocation.hpp"

using namespace ethorithm;

// The table keeps a reference to its network, so a temporary one, which would be gone at once, must not compile.
template <class Network>
constexpr bool can_hold = std::is_constructible_v<StopTable, Network, std::vector<std::size_t>>;
static_assert(can_hold<RoadNetwork&>);
static_assert(can_hold<const RoadNetwork&>);
static_assert(!can_hold<RoadNetwork>);
static_assert(!can_hold<RoadNetwork&&>);
static_assert(!can_hold<const RoadNetwork>);

namespace {

RoadNetwork make_grid(std::size_t side, double jitter_seed = 0) {
  std::vector<Point2> nodes;
  std::vector<RoadEdge> edges;
  Rng rng(static_cast<Seed>(jitter_seed) + 1);
  for (std::size_t r = 0; r < side; ++r)
    for (std::size_t c = 0; c < side; ++c) {
      nodes.push_back({static_cast<double>(c), static_cast<double>(r)});
      const double w1 = jitter_seed > 0 ? rng.uniform(0.5, 1.5) : 1.0;
      const double w2 = jitter_seed > 0 ? rng.uniform(0.5, 1.5) : 1.0;
      if (c + 1 < side) edges.push_back({r * side + c, r * side + c + 1, w1});
      if (r + 1 < side) edges.push_back({r * side + c, (r + 1) * side + c, w2});
    }
  return RoadNetwork(nodes, edges);
}

// A connected planar-ish graph: random points, each joined to its 3 nearest neighbours (and a spanning chain).
RoadNetwork make_random_planar(std::size_t n, Seed seed) {
  Rng rng(seed);
  std::vector<Point2> pts;
  for (std::size_t i = 0; i < n; ++i) pts.push_back({rng.uniform(0, 1000), rng.uniform(0, 1000)});
  std::vector<RoadEdge> edges;
  auto dist = [&](std::size_t a, std::size_t b) { return std::hypot(pts[a].x - pts[b].x, pts[a].y - pts[b].y); };
  for (std::size_t i = 0; i + 1 < n; ++i) edges.push_back({i, i + 1, dist(i, i + 1) * 1.3});
  for (std::size_t i = 0; i < n; ++i) {
    std::vector<std::size_t> order;
    for (std::size_t j = 0; j < n; ++j)
      if (j != i) order.push_back(j);
    std::partial_sort(order.begin(), order.begin() + 3, order.end(),
                      [&](std::size_t a, std::size_t b) { return dist(i, a) < dist(i, b); });
    for (std::size_t k = 0; k < 3; ++k) edges.push_back({i, order[k], dist(i, order[k])});
  }
  return RoadNetwork(pts, edges);
}

std::vector<std::size_t> all_positions(std::size_t n) {
  std::vector<std::size_t> v(n);
  for (std::size_t i = 0; i < n; ++i) v[i] = i;
  return v;
}

void expect_same_costs(const GraphProblem& a, const GraphProblem& b) {
  ASSERT_EQ(a.size(), b.size());
  for (std::size_t i = 0; i < a.size(); ++i)
    for (std::size_t j = 0; j < a.size(); ++j) EXPECT_EQ(a.cost(i, j), b.cost(i, j)) << i << "," << j;
  for (std::size_t i = 0; i < a.size(); ++i) {
    EXPECT_EQ(a.points()[i].x, b.points()[i].x);
    EXPECT_EQ(a.points()[i].y, b.points()[i].y);
  }
}

}  // namespace

TEST(StopTable, MatchesTourProblemBitForBit) {
  for (int graph = 0; graph < 2; ++graph) {
    const RoadNetwork net = graph == 0 ? make_grid(12, 3) : make_random_planar(300, 5);
    const std::vector<std::size_t> pool =
        graph == 0 ? std::vector<std::size_t>{0, 11, 132, 143, 70, 5, 99, 40}
                   : std::vector<std::size_t>{3, 77, 150, 299, 12, 201, 88, 140, 260};
    StopTable table(net, pool);
    table.ensure(all_positions(pool.size()));
    const std::vector<std::vector<std::size_t>> subsets = {
        {0, 1, 2, 3}, {4, 2, 0, 6, 5}, {7, 6, 5, 4, 3, 2, 1, 0}};
    for (const auto& members : subsets) {
      std::vector<std::size_t> nodes;
      for (std::size_t m : members) nodes.push_back(pool[m]);
      expect_same_costs(table.subproblem("s", members), net.tour_problem("s", nodes));
    }
  }
}

TEST(StopTable, IncrementalEnsureGivesSameMatrix) {
  const RoadNetwork net = make_random_planar(300, 9);
  const std::vector<std::size_t> pool{10, 20, 30, 40, 50, 60, 70, 80, 90, 100};
  StopTable whole(net, pool);
  whole.ensure(all_positions(pool.size()));
  StopTable pieces(net, pool);
  pieces.ensure({7, 2, 5});
  EXPECT_EQ(pieces.computed_count(), 3u);
  pieces.ensure({2, 9, 0});
  pieces.ensure(all_positions(pool.size()));
  expect_same_costs(whole.subproblem("a", all_positions(10)), pieces.subproblem("b", all_positions(10)));
  for (std::size_t p = 0; p < 10; ++p)
    for (std::size_t q = 0; q < 10; ++q) {
      const auto r1 = whole.route(p, q);
      const auto r2 = pieces.route(p, q);
      EXPECT_EQ(r1.front(), pool[p]);
      EXPECT_EQ(r2.back(), pool[q]);
    }
}

TEST(StopTable, EnsureSomeFillsPool) {
  const RoadNetwork net = make_grid(10);
  StopTable table(net, {0, 9, 90, 99, 45});
  table.ensure({4});
  EXPECT_EQ(table.ensure_some(2), 2u);
  EXPECT_EQ(table.computed_count(), 3u);
  EXPECT_TRUE(table.computed(0));
  EXPECT_TRUE(table.computed(1));
  EXPECT_FALSE(table.computed(2));
  EXPECT_EQ(table.ensure_some(10), 2u);
  EXPECT_EQ(table.computed_count(), 5u);
  EXPECT_EQ(table.ensure_some(10), 0u);
}

TEST(StopTable, RouteContiguousAndLengthMatches) {
  const RoadNetwork net = make_grid(9, 4);
  const std::vector<std::size_t> pool{0, 8, 72, 80, 40, 13};
  StopTable table(net, pool);
  table.ensure(all_positions(pool.size()));
  for (std::size_t a = 0; a < pool.size(); ++a)
    for (std::size_t b = 0; b < pool.size(); ++b) {
      const auto path = table.route(a, b);
      ASSERT_FALSE(path.empty());
      EXPECT_EQ(path.front(), pool[a]);
      EXPECT_EQ(path.back(), pool[b]);
      for (std::size_t k = 0; k + 1 < path.size(); ++k) {
        ASSERT_NE(net.edge_index(path[k], path[k + 1]), RoadNetwork::npos) << "not contiguous at " << k;
        const auto& u = net.nodes()[path[k]];
        const auto& v = net.nodes()[path[k + 1]];
        EXPECT_NEAR(std::hypot(u.x - v.x, u.y - v.y), 1.0, 1e-12);  // grid steps
      }
      auto reversed = table.route(b, a);
      std::reverse(reversed.begin(), reversed.end());
      EXPECT_EQ(reversed, path);
    }
}

TEST(StopTable, RouteLengthEqualsDistance) {
  // Weighted graph: sum the actual edge lengths along each stored route.
  std::vector<Point2> nodes{{0, 0}, {1, 0}, {2, 0}, {0, 1}, {1, 1}, {2, 1}};
  std::vector<RoadEdge> edges{{0, 1, 1.0}, {1, 2, 4.0}, {0, 3, 1.0}, {3, 4, 1.0}, {4, 5, 1.0}, {5, 2, 1.0},
                              {1, 4, 0.5}};
  RoadNetwork net(nodes, edges);
  StopTable table(net, {0, 2, 4});
  table.ensure({0, 1, 2});
  const double lengths[] = {1.0, 4.0, 1.0, 1.0, 1.0, 1.0, 0.5};
  for (std::size_t a = 0; a < 3; ++a)
    for (std::size_t b = 0; b < 3; ++b) {
      const auto path = table.route(a, b);
      double sum = 0.0;
      for (std::size_t k = 0; k + 1 < path.size(); ++k) {
        const std::size_t e = net.edge_index(path[k], path[k + 1]);
        ASSERT_NE(e, RoadNetwork::npos);
        sum += lengths[e];
      }
      EXPECT_DOUBLE_EQ(sum, table.distance(a, b));
    }
  EXPECT_DOUBLE_EQ(table.distance(0, 1), 3.5);  // 0-1-4-5-2 beats the direct 1 + 4
}

TEST(StopTable, UnreachableNamesPoolPosition) {
  RoadNetwork net({{0, 0}, {1, 0}, {2, 0}, {9, 9}}, {{0, 1, 1.0}, {1, 2, 1.0}});
  StopTable table(net, {0, 1, 3, 2});
  try {
    table.ensure({0});
    FAIL() << "expected invalid_argument";
  } catch (const std::invalid_argument& e) {
    EXPECT_EQ(std::string(e.what()), "stop 2 (node 3) is unreachable from stop 0");
  }
  EXPECT_FALSE(table.computed(0));
  EXPECT_EQ(table.computed_count(), 0u);
}

TEST(StopTable, RejectsBadPool) {
  const RoadNetwork net = make_grid(3);
  EXPECT_THROW(StopTable(net, {}), std::invalid_argument);
  EXPECT_THROW(StopTable(net, {0, 9}), std::invalid_argument);
  EXPECT_THROW(StopTable(net, {0, 4, 0}), std::invalid_argument);
  StopTable table(net, {0, 4, 8});
  EXPECT_THROW(table.ensure({3}), std::out_of_range);
  EXPECT_THROW(table.computed(3), std::out_of_range);
}

TEST(StopTable, SubproblemBeforeEnsureThrows) {
  const RoadNetwork net = make_grid(4);
  StopTable table(net, {0, 3, 12, 15});
  table.ensure({0, 1, 2});
  EXPECT_THROW(table.subproblem("x", {0, 1, 3}), std::logic_error);
  EXPECT_THROW(table.subproblem("x", {0, 1}), std::invalid_argument);
  EXPECT_THROW(table.subproblem("x", {0, 1, 1}), std::invalid_argument);
  EXPECT_THROW(table.subproblem("x", {0, 1, 7}), std::out_of_range);
  EXPECT_NO_THROW(table.subproblem("x", {2, 0, 1}));
  EXPECT_THROW(table.distance(0, 3), std::logic_error);
  // A route needs one computed end.
  EXPECT_NO_THROW(table.route(3, 0));
  StopTable fresh(net, {0, 3, 12, 15});
  EXPECT_THROW(fresh.route(0, 1), std::logic_error);
}

TEST(StopTable, MemoryStaysCompact) {
  // 76k-node synthetic street grid, 150 pool stops spread over it.
  const std::size_t side = 276;  // 76,176 nodes
  const RoadNetwork net = make_grid(side);
  Rng rng(3);
  std::set<std::size_t> seen;
  std::vector<std::size_t> pool;
  while (pool.size() < 150) {
    const std::size_t v = rng.uniform_index(side * side);
    if (seen.insert(v).second) pool.push_back(v);
  }
  StopTable table(net, pool);
  table.ensure(all_positions(pool.size()));
  EXPECT_LT(table.memory_bytes(), 12u * 1024u * 1024u) << table.memory_bytes();
  EXPECT_EQ(table.subproblem("big", all_positions(150)).size(), 150u);
}

TEST(RoadNetwork, EdgeIndex) {
  RoadNetwork net({{0, 0}, {1, 0}, {2, 0}}, {{0, 1, 1.0}, {1, 2, 2.0}, {1, 0, 0.5}});
  EXPECT_EQ(net.edge_index(1, 2), 1u);
  EXPECT_EQ(net.edge_index(2, 1), 1u);
  EXPECT_EQ(net.edge_index(0, 1), 2u);  // the shorter of two parallel edges
  EXPECT_EQ(net.edge_index(0, 2), RoadNetwork::npos);
  EXPECT_EQ(net.edge_index(0, 7), RoadNetwork::npos);
  EXPECT_EQ(net.edge_count(), 3u);
}

// Both hold a table of stops * stops distances.
TEST(StopTable, RefusesTooManyStops) {
  const std::size_t n = GraphProblem::MAX_COMPUTED_SIZE + 1;
  std::vector<std::size_t> all(n);
  std::iota(all.begin(), all.end(), std::size_t{0});
  const RoadNetwork net(std::vector<Point2>(n, Point2{0, 0}), {});
  ethorithm::testing::largest_allocation = 0;
  EXPECT_THROW(StopTable(net, all), std::invalid_argument);
  EXPECT_THROW(net.tour_problem("x", all), std::invalid_argument);
  EXPECT_LT(ethorithm::testing::largest_allocation, 10'000'000u);
}

// tour_problem keeps a predecessor of every node for every stop.
TEST(RoadNetwork, TourProblemRefusesTooManyStopsTimesNodes) {
  const std::size_t n = GraphProblem::MAX_COMPUTED_SIZE;
  std::vector<std::size_t> stops(n);
  std::iota(stops.begin(), stops.end(), std::size_t{0});
  const RoadNetwork net(std::vector<Point2>(1'000'000'000 / n + 1, Point2{0, 0}), {});
  ethorithm::testing::largest_allocation = 0;
  try {
    net.tour_problem("x", stops);
    ADD_FAILURE() << "expected std::invalid_argument";
  } catch (const std::invalid_argument& e) {
    EXPECT_STREQ(e.what(), "stops * nodes: must be at most 1000000000");
  }
  EXPECT_LT(ethorithm::testing::largest_allocation, 10'000'000u);
}
