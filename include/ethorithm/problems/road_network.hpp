#ifndef ETHORITHM_PROBLEMS_ROAD_NETWORK_HPP
#define ETHORITHM_PROBLEMS_ROAD_NETWORK_HPP

#include <cstddef>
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

  std::size_t node_count() const { return nodes_.size(); }

  // Shortest-path GraphProblem between stops (node indices). Throws std::invalid_argument
  // for < 3 stops, duplicate stops, an out-of-range stop, or an unreachable pair; the message
  // names the stop index ("stop 4 (node 1234) is unreachable from stop 0").
  // Remembers the stops for route().
  GraphProblem tour_problem(std::string name, const std::vector<std::size_t>& stops) const;

  // Node path from stop a to stop b (inclusive); a and b are positions in the stops vector
  // of the last tour_problem call. Throws std::logic_error before any tour_problem call and
  // std::out_of_range for an invalid stop.
  std::vector<std::size_t> route(std::size_t a, std::size_t b) const;

 private:
  std::vector<Point2> nodes_;
  std::vector<std::vector<std::pair<std::size_t, double>>> adjacency_;
  // State of the last tour_problem call.
  mutable std::vector<std::size_t> stops_;
  mutable std::vector<std::vector<std::size_t>> predecessor_;  // per stop, size node_count
};

}  // namespace ethorithm

#endif  // ETHORITHM_PROBLEMS_ROAD_NETWORK_HPP
