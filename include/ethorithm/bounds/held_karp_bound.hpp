#ifndef ETHORITHM_BOUNDS_HELD_KARP_BOUND_HPP
#define ETHORITHM_BOUNDS_HELD_KARP_BOUND_HPP

#include <cstddef>
#include <limits>

#include "ethorithm/problems/graph_problem.hpp"

namespace ethorithm {
namespace bounds {

struct HeldKarpBound {
  double lower_bound;      // no closed tour is shorter than this
  std::size_t iterations;  // 1-trees computed
  bool tour_found;         // the best 1-tree was itself a tour: lower_bound is the optimum and `tour` holds it
  Tour tour;               // starts at 0 when tour_found, empty otherwise
};

// The Held-Karp lower bound: minimum 1-trees (a spanning tree on stops 1..n-1 plus the two cheapest legs at
// stop 0) under Lagrangian penalties on the stops, raised by subgradient ascent until max_iterations, a tour
// appears, the bound meets upper_bound or the step size dies. Any penalties give a valid bound; the ascent
// only makes it tighter. upper_bound (a known tour length) aims the steps; with none, the nearest-neighbour
// tour length is used. Needs symmetric costs: std::invalid_argument otherwise, and when it finds that the costs are so
// large that every tour is longer than 1e300. Deterministic.
HeldKarpBound held_karp_bound(const GraphProblem& p, std::size_t max_iterations = 1000,
                              double upper_bound = std::numeric_limits<double>::infinity());

}  // namespace bounds
}  // namespace ethorithm

#endif  // ETHORITHM_BOUNDS_HELD_KARP_BOUND_HPP
