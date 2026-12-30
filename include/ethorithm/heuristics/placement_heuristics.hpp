#ifndef ETHORITHM_HEURISTICS_PLACEMENT_HEURISTICS_HPP
#define ETHORITHM_HEURISTICS_PLACEMENT_HEURISTICS_HPP

#include <cstddef>
#include <vector>

#include "ethorithm/problems/graph_problem.hpp"
#include "ethorithm/rng.hpp"

namespace ethorithm {
namespace heuristics {

constexpr std::size_t MAX_KMEANS_STARTS = 10'000;

// Stations at the centres of the groups of homes that k-means finds: the best of `starts` runs by the sum of squared
// distances. The result is a layout as in problems/placement.hpp, stations ordered by x, then y.
//
// k-means minimises squared distances, not the average trip, so its answer is a good simple rule and not the best
// layout. Each run starts from random homes that tend to be far apart (k-means++). Then every home joins its nearest
// centre and every centre moves to the mean of its homes, in turn, until no home changes its group. A group that loses
// all its homes keeps its centre. The same seed gives the same layout on the same build.
//
// Throws std::invalid_argument, starting with the field's name, for: homes that placement_problem refuses; no stations,
// more than MAX_STATIONS or more than homes; no starts or more than MAX_KMEANS_STARTS.
std::vector<double> kmeans_placement(const std::vector<Point2>& homes, std::size_t stations, Seed seed,
                                     std::size_t starts = 10);

}  // namespace heuristics
}  // namespace ethorithm

#endif  // ETHORITHM_HEURISTICS_PLACEMENT_HEURISTICS_HPP
