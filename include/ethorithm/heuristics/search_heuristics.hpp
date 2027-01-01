#ifndef ETHORITHM_HEURISTICS_SEARCH_HEURISTICS_HPP
#define ETHORITHM_HEURISTICS_SEARCH_HEURISTICS_HPP

#include <cstddef>
#include <vector>

#include "ethorithm/problems/continuous_problem.hpp"
#include "ethorithm/problems/graph_problem.hpp"
#include "ethorithm/rng.hpp"

namespace ethorithm {
namespace heuristics {

constexpr std::size_t MAX_MEASUREMENTS = 1'000'000;

// Every measurement of a search, in order. All four lists have one entry per measurement.
struct SearchTrace {
  std::vector<Point2> points;
  std::vector<double> values;           // as the problem gave them, NaN too
  std::vector<double> best_values;      // the lowest value so far, never NaN; +infinity until there is a lower one
  std::vector<std::size_t> best_index;  // which measurement gave it (ties: the first); 0 while it is +infinity
};

// Two simple searches to compare an optimizer with, for any problem with 2 dimensions. Neither learns from what it
// measures.

// Sweeps the box lane by lane, as a single aircraft searches an area. The box is cut into lanes * per_lane equal
// rectangles, and the middle of each is measured once. Lanes run along the first dimension and follow each other from
// the lower to the upper bound of the second. The first lane goes from the lower to the upper bound, the next one back,
// and so on.
//
// Throws std::invalid_argument, starting with the field's name, for: a problem without exactly 2 dimensions; no lanes
// or no points per lane; more than MAX_MEASUREMENTS points in all.
SearchTrace lane_sweep(const ContinuousProblem& problem, std::size_t lanes, std::size_t per_lane);

// Measures `count` places drawn at random, each place in the box as likely as any other. The same seed gives the same
// places on the same build, and a longer search starts with the places of a shorter one.
//
// Throws std::invalid_argument, starting with the field's name, for: a problem without exactly 2 dimensions; a count of
// 0 or more than MAX_MEASUREMENTS.
SearchTrace random_search(const ContinuousProblem& problem, std::size_t count, Seed seed);

}  // namespace heuristics
}  // namespace ethorithm

#endif  // ETHORITHM_HEURISTICS_SEARCH_HEURISTICS_HPP
