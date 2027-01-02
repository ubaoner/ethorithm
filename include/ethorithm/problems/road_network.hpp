#ifndef ETHORITHM_PROBLEMS_ROAD_NETWORK_HPP
#define ETHORITHM_PROBLEMS_ROAD_NETWORK_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "ethorithm/problems/graph_problem.hpp"

namespace ethorithm {

// An undirected road edge between node indices a and b with a length (e.g. metres).
struct RoadEdge {
  std::size_t a;
  std::size_t b;
  double length;
};

// A street graph. Builds shortest-path tour problems between chosen stops.
class RoadNetwork {
 public:
  // Throws std::invalid_argument: empty nodes, edge index out of range, negative/non-finite length.
  RoadNetwork(std::vector<Point2> nodes, std::vector<RoadEdge> edges);

  // Returned by edge_index for two nodes without a direct edge.
  static constexpr std::size_t npos = static_cast<std::size_t>(-1);

  std::size_t node_count() const { return nodes_.size(); }
  std::size_t edge_count() const { return edge_count_; }
  const std::vector<Point2>& nodes() const { return nodes_; }

  // Index (in constructor order) of the shortest edge joining nodes a and b, in either direction;
  // npos when they are not neighbours or an index is out of range.
  std::size_t edge_index(std::size_t a, std::size_t b) const;

  // Shortest-path GraphProblem between stops (node indices). Throws std::invalid_argument
  // for < 3 or > GraphProblem::MAX_COMPUTED_SIZE stops, more than 1,000,000,000 stops times nodes, duplicate stops, an
  // out-of-range stop, or an unreachable pair; the message names the stop index ("stop 4 (node 1234) is unreachable
  // from stop 0").
  // Remembers the stops for route().
  GraphProblem tour_problem(std::string name, const std::vector<std::size_t>& stops) const;

  // Node path from stop a to stop b (inclusive); a and b are positions in the stops vector
  // of the last tour_problem call. Throws std::logic_error before any tour_problem call and
  // std::out_of_range for an invalid stop.
  std::vector<std::size_t> route(std::size_t a, std::size_t b) const;

  // Dijkstra from `source`: fills dist (size node_count, +inf where unreachable) and pred (size node_count,
  // npos for the source and unreachable nodes). With targets, stops once every target is settled; the
  // distances and predecessors of settled nodes are final either way. Throws std::invalid_argument for a source or
  // target that is not a node.
  void shortest_paths(std::size_t source, std::vector<double>& dist, std::vector<std::size_t>& pred,
                      const std::vector<std::size_t>* targets = nullptr) const;

 private:
  struct Arc {
    std::size_t to;
    double length;
    std::size_t edge;
  };
  std::vector<Point2> nodes_;
  std::vector<std::vector<Arc>> adjacency_;
  std::size_t edge_count_ = 0;
  // State of the last tour_problem call.
  mutable std::vector<std::size_t> stops_;
  mutable std::vector<std::vector<std::size_t>> predecessor_;  // per stop, size node_count
};

// Shortest-path distances and street routes among a fixed pool of stops on a RoadNetwork, computed on demand
// and sliced per selection. ensure() runs one Dijkstra per pool member not yet computed and keeps its distances
// to every pool member plus the node paths to them (each pair stored once, as uint32 node ids); the predecessor
// tree is dropped. subproblem() builds a GraphProblem for any subset of computed members with the same
// arithmetic as RoadNetwork::tour_problem, so its costs equal tour_problem's bit for bit.
// Holds a reference: the RoadNetwork must outlive the table. A temporary one is refused at compile time.
class StopTable {
 public:
  // pool_nodes: road node index per pool position. Throws std::invalid_argument for an empty pool, more than
  // GraphProblem::MAX_COMPUTED_SIZE stops, an out-of-range node or a duplicate node.
  StopTable(const RoadNetwork& network, std::vector<std::size_t> pool_nodes);
  StopTable(const RoadNetwork&& network, std::vector<std::size_t> pool_nodes) = delete;

  std::size_t pool_size() const { return pool_.size(); }
  std::size_t computed_count() const { return computed_count_; }
  bool computed(std::size_t p) const;  // std::out_of_range for a bad position
  const std::vector<std::size_t>& pool_nodes() const { return pool_; }

  // Computes every listed pool position not yet computed. Throws std::out_of_range for a bad position and
  // std::invalid_argument when a pool member cannot be reached ("stop 7 (node 1234) is unreachable from
  // stop 2", positions in the pool); the table is unchanged for the member that failed.
  void ensure(const std::vector<std::size_t>& members);
  // Background fill: computes at most max_new more members, lowest positions first. Returns how many it did.
  std::size_t ensure_some(std::size_t max_new);

  // Tour problem over pool positions in the given order (>= 3, distinct, all computed). Throws
  // std::invalid_argument for fewer than 3 or duplicate members, std::out_of_range for a bad position and
  // std::logic_error for a member that is not computed yet.
  GraphProblem subproblem(std::string name, const std::vector<std::size_t>& members) const;

  // Shortest-path distance between two computed pool positions (the subproblem cost).
  double distance(std::size_t p, std::size_t q) const;

  // Node path from pool position p to q, inclusive (reverse(route(q, p)) == route(p, q)). Needs p or q
  // computed; throws std::logic_error otherwise and std::out_of_range for a bad position.
  std::vector<std::size_t> route(std::size_t p, std::size_t q) const;

  // Bytes held by distances, routes and their index.
  std::size_t memory_bytes() const;

 private:
  void compute(std::size_t p);
  std::size_t pair_slot(std::size_t p, std::size_t q) const;  // index of the unordered pair

  const RoadNetwork& network_;
  std::vector<std::size_t> pool_;
  std::vector<char> computed_;
  std::size_t computed_count_ = 0;
  std::vector<double> dist_;              // pool * pool; row p valid once p is computed
  std::vector<std::uint32_t> route_nodes_;  // concatenated paths, each oriented low -> high position
  std::vector<std::uint32_t> route_start_;  // per unordered pair slot; kNoRoute when not stored
  std::vector<std::uint32_t> route_size_;
};

}  // namespace ethorithm

#endif  // ETHORITHM_PROBLEMS_ROAD_NETWORK_HPP
