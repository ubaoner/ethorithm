#include "ethorithm/problems/road_network.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <queue>
#include <set>
#include <stdexcept>
#include <string>

#include "detail/table_size.hpp"

namespace ethorithm {

namespace {
constexpr std::size_t NO_NODE = static_cast<std::size_t>(-1);
constexpr std::uint32_t NO_ROUTE = static_cast<std::uint32_t>(-1);

// Both users hold a table of stops * stops distances.
void check_stop_count(const std::string& field, std::size_t stops) {
  if (stops > GraphProblem::MAX_COMPUTED_SIZE)
    throw std::invalid_argument(field + ": at most " + std::to_string(GraphProblem::MAX_COMPUTED_SIZE) +
                                " stops, because there is a distance for every pair");
}

std::string stop_label(std::size_t position, std::size_t node) {
  return "stop " + std::to_string(position) + " (node " + std::to_string(node) + ")";
}
}  // namespace

RoadNetwork::RoadNetwork(std::vector<Point2> nodes, std::vector<RoadEdge> edges)
    : nodes_(std::move(nodes)), adjacency_(nodes_.size()), edge_count_(edges.size()) {
  if (nodes_.empty()) throw std::invalid_argument("RoadNetwork needs at least one node");
  for (std::size_t i = 0; i < edges.size(); ++i) {
    const RoadEdge& e = edges[i];
    if (e.a >= nodes_.size() || e.b >= nodes_.size())
      throw std::invalid_argument("RoadNetwork edge index out of range");
    if (!std::isfinite(e.length) || e.length < 0.0)
      throw std::invalid_argument("RoadNetwork edge length must be finite and non-negative");
    adjacency_[e.a].push_back({e.b, e.length, i});
    adjacency_[e.b].push_back({e.a, e.length, i});
  }
}

std::size_t RoadNetwork::edge_index(std::size_t a, std::size_t b) const {
  if (a >= nodes_.size() || b >= nodes_.size()) return npos;
  std::size_t best = npos;
  double best_length = std::numeric_limits<double>::infinity();
  for (const Arc& arc : adjacency_[a]) {
    if (arc.to == b && (best == npos || arc.length < best_length)) {
      best = arc.edge;
      best_length = arc.length;
    }
  }
  return best;
}

void RoadNetwork::shortest_paths(std::size_t source, std::vector<double>& dist,
                                 std::vector<std::size_t>& pred,
                                 const std::vector<std::size_t>* targets) const {
  const auto check = [this](const char* field, std::size_t node) {
    if (node >= nodes_.size())
      throw std::invalid_argument(std::string(field) + ": node " + std::to_string(node) + " is out of range");
  };
  check("source", source);
  if (targets) {
    for (const std::size_t t : *targets) check("targets", t);
  }
  const double inf = std::numeric_limits<double>::infinity();
  dist.assign(nodes_.size(), inf);
  pred.assign(nodes_.size(), NO_NODE);
  std::vector<char> is_target;
  std::size_t targets_left = 0;
  if (targets) {
    is_target.assign(nodes_.size(), 0);
    for (std::size_t t : *targets) {
      if (!is_target[t]) {
        is_target[t] = 1;
        ++targets_left;
      }
    }
  }
  using Item = std::pair<double, std::size_t>;
  std::priority_queue<Item, std::vector<Item>, std::greater<Item>> heap;
  dist[source] = 0.0;
  heap.emplace(0.0, source);
  while (!heap.empty()) {
    const auto [d, u] = heap.top();
    heap.pop();
    if (d > dist[u]) continue;
    if (targets && is_target[u]) {
      is_target[u] = 0;  // settled: its distance and path are final
      if (--targets_left == 0) break;
    }
    for (const Arc& arc : adjacency_[u]) {
      const double nd = d + arc.length;
      if (nd < dist[arc.to]) {
        dist[arc.to] = nd;
        pred[arc.to] = u;
        heap.emplace(nd, arc.to);
      }
    }
  }
}

GraphProblem RoadNetwork::tour_problem(std::string name,
                                       const std::vector<std::size_t>& stops) const {
  if (stops.size() < 3) throw std::invalid_argument("a tour needs at least 3 stops");
  check_stop_count("stops", stops.size());
  detail::check_table("stops * nodes", {stops.size(), nodes_.size()}, detail::MAX_ROUTE_NODES);
  std::set<std::size_t> seen;
  for (std::size_t i = 0; i < stops.size(); ++i) {
    if (stops[i] >= nodes_.size())
      throw std::invalid_argument(stop_label(i, stops[i]) + " is out of range");
    if (!seen.insert(stops[i]).second)
      throw std::invalid_argument(stop_label(i, stops[i]) + " is a duplicate");
  }

  const std::size_t n = stops.size();
  const double inf = std::numeric_limits<double>::infinity();
  std::vector<double> cost(n * n, 0.0);
  std::vector<std::vector<std::size_t>> preds(n);
  std::vector<double> dist;

  for (std::size_t s = 0; s < n; ++s) {
    shortest_paths(stops[s], dist, preds[s]);
    for (std::size_t t = 0; t < n; ++t) {
      if (dist[stops[t]] == inf)
        throw std::invalid_argument(stop_label(t, stops[t]) + " is unreachable from stop " +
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

// ---- StopTable ----

StopTable::StopTable(const RoadNetwork& network, std::vector<std::size_t> pool_nodes)
    : network_(network), pool_(std::move(pool_nodes)) {
  if (pool_.empty()) throw std::invalid_argument("StopTable needs at least one pool stop");
  check_stop_count("pool_nodes", pool_.size());
  if (network_.node_count() > static_cast<std::size_t>(NO_ROUTE))
    throw std::invalid_argument("StopTable supports road networks of up to 2^32 - 1 nodes");
  std::set<std::size_t> seen;
  for (std::size_t i = 0; i < pool_.size(); ++i) {
    if (pool_[i] >= network_.node_count())
      throw std::invalid_argument(stop_label(i, pool_[i]) + " is out of range");
    if (!seen.insert(pool_[i]).second)
      throw std::invalid_argument(stop_label(i, pool_[i]) + " is a duplicate");
  }
  const std::size_t m = pool_.size();
  computed_.assign(m, 0);
  dist_.assign(m * m, std::numeric_limits<double>::infinity());
  route_start_.assign(m * (m - 1) / 2, NO_ROUTE);
  route_size_.assign(m * (m - 1) / 2, 0);
}

bool StopTable::computed(std::size_t p) const {
  if (p >= pool_.size()) throw std::out_of_range("StopTable: pool position out of range");
  return computed_[p] != 0;
}

std::size_t StopTable::pair_slot(std::size_t p, std::size_t q) const {
  const std::size_t lo = std::min(p, q);
  const std::size_t hi = std::max(p, q);
  // Row-major upper triangle without the diagonal.
  const std::size_t m = pool_.size();
  return lo * (2 * m - lo - 1) / 2 + (hi - lo - 1);
}

void StopTable::compute(std::size_t p) {
  const std::size_t m = pool_.size();
  const double inf = std::numeric_limits<double>::infinity();
  std::vector<double> dist;
  std::vector<std::size_t> pred;
  network_.shortest_paths(pool_[p], dist, pred, &pool_);
  for (std::size_t q = 0; q < m; ++q) {
    if (dist[pool_[q]] == inf)
      throw std::invalid_argument(stop_label(q, pool_[q]) + " is unreachable from stop " + std::to_string(p));
  }
  for (std::size_t q = 0; q < m; ++q) dist_[p * m + q] = dist[pool_[q]];
  // Store each pair's path once, from whichever end is computed first, oriented low -> high position.
  std::vector<std::uint32_t> path;
  for (std::size_t q = 0; q < m; ++q) {
    if (q == p) continue;
    const std::size_t slot = pair_slot(p, q);
    if (route_start_[slot] != NO_ROUTE) continue;
    path.clear();
    for (std::size_t v = pool_[q]; v != NO_NODE; v = pred[v]) {
      path.push_back(static_cast<std::uint32_t>(v));
      if (v == pool_[p]) break;
    }
    // path runs q -> p; low -> high means p -> q when p < q.
    if (p < q) std::reverse(path.begin(), path.end());
    const std::size_t needed = route_nodes_.size() + path.size();
    if (needed > static_cast<std::size_t>(NO_ROUTE))
      throw std::length_error("StopTable: routes exceed 2^32 nodes");
    // Grow by a quarter at most: standard libraries differ in how much spare room insert() leaves (up to half
    // of the block), and the table is meant to stay compact on all of them.
    if (needed > route_nodes_.capacity())
      route_nodes_.reserve(std::max(needed, route_nodes_.capacity() + route_nodes_.capacity() / 4));
    route_start_[slot] = static_cast<std::uint32_t>(route_nodes_.size());
    route_size_[slot] = static_cast<std::uint32_t>(path.size());
    route_nodes_.insert(route_nodes_.end(), path.begin(), path.end());
  }
  computed_[p] = 1;
  ++computed_count_;
}

void StopTable::ensure(const std::vector<std::size_t>& members) {
  for (std::size_t p : members) {
    if (p >= pool_.size()) throw std::out_of_range("StopTable: pool position out of range");
  }
  for (std::size_t p : members) {
    if (!computed_[p]) compute(p);
  }
}

std::size_t StopTable::ensure_some(std::size_t max_new) {
  std::size_t done = 0;
  for (std::size_t p = 0; p < pool_.size() && done < max_new; ++p) {
    if (computed_[p]) continue;
    compute(p);
    ++done;
  }
  return done;
}

double StopTable::distance(std::size_t p, std::size_t q) const {
  const std::size_t m = pool_.size();
  if (p >= m || q >= m) throw std::out_of_range("StopTable: pool position out of range");
  if (!computed_[p] || !computed_[q])
    throw std::logic_error("StopTable: stop " + std::to_string(computed_[p] ? q : p) +
                           " is not computed yet; call ensure first");
  if (p == q) return 0.0;
  // tour_problem's symmetrisation: the smaller of the two directions.
  return std::min(dist_[p * m + q], dist_[q * m + p]);
}

GraphProblem StopTable::subproblem(std::string name, const std::vector<std::size_t>& members) const {
  if (members.size() < 3) throw std::invalid_argument("a tour needs at least 3 stops");
  std::set<std::size_t> seen;
  for (std::size_t i = 0; i < members.size(); ++i) {
    if (members[i] >= pool_.size()) throw std::out_of_range("StopTable: pool position out of range");
    if (!seen.insert(members[i]).second)
      throw std::invalid_argument("stop " + std::to_string(members[i]) + " is a duplicate");
    if (!computed_[members[i]])
      throw std::logic_error("StopTable: stop " + std::to_string(members[i]) +
                             " is not computed yet; call ensure first");
  }
  const std::size_t n = members.size();
  const std::size_t m = pool_.size();
  std::vector<double> cost(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = i + 1; j < n; ++j) {
      const double c = std::min(dist_[members[i] * m + members[j]], dist_[members[j] * m + members[i]]);
      cost[i * n + j] = cost[j * n + i] = c;
    }
  }
  std::vector<Point2> points;
  points.reserve(n);
  for (std::size_t p : members) points.push_back(network_.nodes()[pool_[p]]);
  return GraphProblem(std::move(name), std::move(points), std::move(cost));
}

std::vector<std::size_t> StopTable::route(std::size_t p, std::size_t q) const {
  const std::size_t m = pool_.size();
  if (p >= m || q >= m) throw std::out_of_range("StopTable: pool position out of range");
  if (p == q) return {pool_[p]};
  const std::size_t slot = pair_slot(p, q);
  if (route_start_[slot] == NO_ROUTE)
    throw std::logic_error("StopTable: no route between stops " + std::to_string(p) + " and " +
                           std::to_string(q) + " yet; call ensure first");
  const auto first = route_nodes_.begin() + route_start_[slot];
  std::vector<std::size_t> path(first, first + route_size_[slot]);
  if (p > q) std::reverse(path.begin(), path.end());
  return path;
}

std::size_t StopTable::memory_bytes() const {
  return dist_.size() * sizeof(double) + route_nodes_.capacity() * sizeof(std::uint32_t) +
         (route_start_.size() + route_size_.size()) * sizeof(std::uint32_t) + computed_.size() +
         pool_.size() * sizeof(std::size_t);
}

}  // namespace ethorithm
