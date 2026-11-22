#include "ethorithm/problems/road_network.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <queue>
#include <set>
#include <stdexcept>
#include <string>

namespace ethorithm {

namespace {
constexpr std::size_t NO_NODE = static_cast<std::size_t>(-1);
}

RoadNetwork::RoadNetwork(std::vector<Point2> nodes, std::vector<RoadEdge> edges)
    : nodes_(std::move(nodes)), adjacency_(nodes_.size()) {
  if (nodes_.empty()) throw std::invalid_argument("RoadNetwork needs at least one node");
  for (const RoadEdge& e : edges) {
    if (e.a >= nodes_.size() || e.b >= nodes_.size())
      throw std::invalid_argument("RoadNetwork edge index out of range");
    if (!std::isfinite(e.length) || e.length < 0.0)
      throw std::invalid_argument("RoadNetwork edge length must be finite and non-negative");
    adjacency_[e.a].emplace_back(e.b, e.length);
    adjacency_[e.b].emplace_back(e.a, e.length);
  }
}

GraphProblem RoadNetwork::tour_problem(std::string name,
                                       const std::vector<std::size_t>& stops) const {
  if (stops.size() < 3) throw std::invalid_argument("a tour needs at least 3 stops");
  std::set<std::size_t> seen;
  for (std::size_t i = 0; i < stops.size(); ++i) {
    if (stops[i] >= nodes_.size())
      throw std::invalid_argument("stop " + std::to_string(i) + " (node " +
                                  std::to_string(stops[i]) + ") is out of range");
    if (!seen.insert(stops[i]).second)
      throw std::invalid_argument("stop " + std::to_string(i) + " (node " +
                                  std::to_string(stops[i]) + ") is a duplicate");
  }

  const std::size_t n = stops.size();
  const double inf = std::numeric_limits<double>::infinity();
  std::vector<double> cost(n * n, 0.0);
  std::vector<std::vector<std::size_t>> preds(n);

  using Item = std::pair<double, std::size_t>;
  for (std::size_t s = 0; s < n; ++s) {
    std::vector<double> dist(nodes_.size(), inf);
    std::vector<std::size_t>& pred = preds[s];
    pred.assign(nodes_.size(), NO_NODE);
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> heap;
    dist[stops[s]] = 0.0;
    heap.emplace(0.0, stops[s]);
    while (!heap.empty()) {
      const auto [d, u] = heap.top();
      heap.pop();
      if (d > dist[u]) continue;
      for (const auto& [v, w] : adjacency_[u]) {
        const double nd = d + w;
        if (nd < dist[v]) {
          dist[v] = nd;
          pred[v] = u;
          heap.emplace(nd, v);
        }
      }
    }
    for (std::size_t t = 0; t < n; ++t) {
      if (dist[stops[t]] == inf)
        throw std::invalid_argument("stop " + std::to_string(t) + " (node " +
                                    std::to_string(stops[t]) + ") is unreachable from stop " +
                                    std::to_string(s));
      cost[s * n + t] = dist[stops[t]];
    }
  }

  // Symmetrise (undirected graph; guards against float summation-order differences).
  for (std::size_t i = 0; i < n; ++i) {
    cost[i * n + i] = 0.0;
    for (std::size_t j = i + 1; j < n; ++j) {
      const double m = std::min(cost[i * n + j], cost[j * n + i]);
      cost[i * n + j] = cost[j * n + i] = m;
    }
  }

  std::vector<Point2> points;
  points.reserve(n);
  for (std::size_t s : stops) points.push_back(nodes_[s]);

  GraphProblem problem(std::move(name), std::move(points), std::move(cost));
  stops_ = stops;
  predecessor_ = std::move(preds);
  return problem;
}

std::vector<std::size_t> RoadNetwork::route(std::size_t a, std::size_t b) const {
  if (stops_.empty()) throw std::logic_error("RoadNetwork::route called before tour_problem");
  if (a >= stops_.size() || b >= stops_.size())
    throw std::out_of_range("RoadNetwork::route stop out of range");
  // Walk b back to a along the tree rooted at a, then reverse.
  std::vector<std::size_t> path;
  const std::vector<std::size_t>& pred = predecessor_[a];
  for (std::size_t v = stops_[b]; v != NO_NODE; v = pred[v]) {
    path.push_back(v);
    if (v == stops_[a]) break;
  }
  std::reverse(path.begin(), path.end());
  return path;
}

}  // namespace ethorithm
