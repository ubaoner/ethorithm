#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "ethorithm/algorithms/aco.hpp"
#include "ethorithm/problems/road_network.hpp"
#include "ethorithm/rng.hpp"

using namespace ethorithm;

namespace {
// side x side grid, unit edges; node id = r * side + c.
RoadNetwork make_grid(std::size_t side) {
  std::vector<Point2> nodes;
  std::vector<RoadEdge> edges;
  for (std::size_t r = 0; r < side; ++r)
    for (std::size_t c = 0; c < side; ++c) {
      nodes.push_back({static_cast<double>(c), static_cast<double>(r)});
      if (c + 1 < side) edges.push_back({r * side + c, r * side + c + 1, 1.0});
      if (r + 1 < side) edges.push_back({r * side + c, (r + 1) * side + c, 1.0});
    }
  return RoadNetwork(nodes, edges);
}
}  // namespace

TEST(RoadNetwork, TourCostsAreShortestPaths) {
  RoadNetwork net = make_grid(4);
  GraphProblem p = net.tour_problem("grid", {0, 3, 12, 15});
  EXPECT_EQ(p.size(), 4u);
  EXPECT_DOUBLE_EQ(p.cost(0, 1), 3.0);  // node 0 to node 3
  EXPECT_DOUBLE_EQ(p.cost(0, 3), 6.0);  // opposite corners, node 0 to node 15
  EXPECT_DOUBLE_EQ(p.cost(3, 0), 6.0);
  EXPECT_DOUBLE_EQ(p.cost(1, 1), 0.0);
  EXPECT_DOUBLE_EQ(p.points()[3].x, 3.0);  // node 15
  EXPECT_DOUBLE_EQ(p.points()[3].y, 3.0);
}

// Adding up a street's legs from the other end can round differently; tour_problem evens that out.
TEST(RoadNetwork, TourCostsAreSymmetricAtAnyScale) {
  const std::size_t side = 8;
  for (const double scale : {1e-12, 1.0, 1e12}) {
    SCOPED_TRACE(scale);
    Rng rng(3);
    std::vector<RoadEdge> edges;
    for (std::size_t r = 0; r < side; ++r) {
      for (std::size_t c = 0; c < side; ++c) {
        if (c + 1 < side) edges.push_back({r * side + c, r * side + c + 1, scale * rng.uniform(0.1, 1.0)});
        if (r + 1 < side) edges.push_back({r * side + c, (r + 1) * side + c, scale * rng.uniform(0.1, 1.0)});
      }
    }
    const RoadNetwork net(std::vector<Point2>(side * side, Point2{0, 0}), edges);
    EXPECT_TRUE(net.tour_problem("streets", {0, 7, 18, 29, 36, 45, 56, 63}).is_symmetric());
  }
}

TEST(RoadNetwork, CheaperDetourBeatsFewerHops) {
  // a-b direct costs 10; a-c-b costs 2, so Dijkstra must take the two-hop path.
  RoadNetwork net({{0, 0}, {10, 0}, {5, 1}, {0, 5}},
                  {{0, 1, 10.0}, {0, 2, 1.0}, {2, 1, 1.0}, {0, 3, 4.0}, {3, 1, 9.0}});
  GraphProblem p = net.tour_problem("detour", {0, 1, 3});
  EXPECT_DOUBLE_EQ(p.cost(0, 1), 2.0);
  EXPECT_DOUBLE_EQ(p.cost(0, 2), 4.0);
  EXPECT_DOUBLE_EQ(p.cost(2, 1), 6.0);  // 3 -> 0 -> 2 -> 1 beats the direct 9
  const std::vector<std::size_t> path = net.route(0, 1);
  EXPECT_EQ(path, (std::vector<std::size_t>{0, 2, 1}));
}

TEST(RoadNetwork, RouteIsContiguousAndMatchesCost) {
  RoadNetwork net = make_grid(4);
  const std::vector<std::size_t> stops{0, 5, 15, 12};
  GraphProblem p = net.tour_problem("grid", stops);
  for (std::size_t a = 0; a < stops.size(); ++a)
    for (std::size_t b = 0; b < stops.size(); ++b) {
      if (a == b) continue;
      auto path = net.route(a, b);
      auto edge_length = [](std::size_t u, std::size_t v) {
        const std::size_t ru = u / 4, cu = u % 4, rv = v / 4, cv = v % 4;
        const std::size_t d = (ru > rv ? ru - rv : rv - ru) + (cu > cv ? cu - cv : cv - cu);
        EXPECT_EQ(d, 1u) << "nodes " << u << " and " << v << " are not adjacent";
        return 1.0;
      };
      ASSERT_GE(path.size(), 2u);
      EXPECT_EQ(path.front(), stops[a]);
      EXPECT_EQ(path.back(), stops[b]);
      double sum = 0.0;
      for (std::size_t i = 0; i + 1 < path.size(); ++i) {
        sum += edge_length(path[i], path[i + 1]);
      }
      EXPECT_NEAR(sum, p.cost(a, b), 1e-12);
    }
}

TEST(RoadNetwork, UnreachableStopNamesStop) {
  std::vector<Point2> nodes{{0, 0}, {1, 0}, {2, 0}, {10, 0}, {11, 0}};
  std::vector<RoadEdge> edges{{0, 1, 1.0}, {1, 2, 1.0}, {3, 4, 1.0}};
  RoadNetwork net(nodes, edges);
  try {
    net.tour_problem("split", {0, 1, 3});
    FAIL() << "expected throw";
  } catch (const std::invalid_argument& e) {
    const std::string msg = e.what();
    EXPECT_NE(msg.find("stop"), std::string::npos);
    EXPECT_NE(msg.find("stop 2 (node 3)"), std::string::npos);
  }
}

TEST(RoadNetwork, RejectsBadInput) {
  EXPECT_THROW(RoadNetwork({}, {}), std::invalid_argument);
  std::vector<Point2> nodes{{0, 0}, {1, 0}, {2, 0}};
  EXPECT_THROW(RoadNetwork(nodes, {{0, 3, 1.0}}), std::invalid_argument);
  EXPECT_THROW(RoadNetwork(nodes, {{5, 1, 1.0}}), std::invalid_argument);
  EXPECT_THROW(RoadNetwork(nodes, {{0, 1, -1.0}}), std::invalid_argument);
  EXPECT_THROW(RoadNetwork(nodes, {{0, 1, std::nan("")}}), std::invalid_argument);
  EXPECT_THROW(RoadNetwork(nodes, {{0, 1, std::numeric_limits<double>::infinity()}}),
               std::invalid_argument);

  RoadNetwork net = make_grid(3);
  EXPECT_THROW(net.tour_problem("x", {0, 1}), std::invalid_argument);
  EXPECT_THROW(net.tour_problem("x", {0, 1, 1}), std::invalid_argument);
  EXPECT_THROW(net.tour_problem("x", {0, 1, 99}), std::invalid_argument);
}

TEST(RoadNetwork, RouteBeforeTourProblemThrowsLogicError) {
  RoadNetwork net = make_grid(3);
  EXPECT_THROW(net.route(0, 1), std::logic_error);
}

TEST(RoadNetwork, AcoSolvesRoadTour) {
  RoadNetwork net = make_grid(6);
  const std::vector<std::size_t> stops{0, 5, 14, 21, 30, 35};
  GraphProblem p = net.tour_problem("grid6", stops);

  std::vector<std::size_t> perm{1, 2, 3, 4, 5};
  double best = std::numeric_limits<double>::infinity();
  do {
    Tour t{0};
    t.insert(t.end(), perm.begin(), perm.end());
    best = std::min(best, p.tour_length(t));
  } while (std::next_permutation(perm.begin(), perm.end()));

  Aco aco;
  aco.initialize(p, {}, 1);
  for (int i = 0; i < 50; ++i) aco.step();
  EXPECT_LE(aco.best().fitness, 1.05 * best);
}

// Both used to index past the end of the nodes.
TEST(RoadNetwork, ShortestPathsRefusesNodesThatDoNotExist) {
  const RoadNetwork net = make_grid(3);
  std::vector<double> dist;
  std::vector<std::size_t> pred;
  EXPECT_THROW(net.shortest_paths(9, dist, pred), std::invalid_argument);
  EXPECT_THROW(net.shortest_paths(RoadNetwork::npos, dist, pred), std::invalid_argument);
  const std::vector<std::size_t> targets = {1, 9};
  EXPECT_THROW(net.shortest_paths(0, dist, pred, &targets), std::invalid_argument);
  EXPECT_NO_THROW(net.shortest_paths(8, dist, pred));
  EXPECT_DOUBLE_EQ(dist[0], 4.0);
}
