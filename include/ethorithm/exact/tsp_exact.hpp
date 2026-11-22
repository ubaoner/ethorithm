#ifndef ETHORITHM_EXACT_TSP_EXACT_HPP
#define ETHORITHM_EXACT_TSP_EXACT_HPP

#include <cstddef>

#include "ethorithm/problems/graph_problem.hpp"

namespace ethorithm {
namespace exact {

// Largest problem solve_tsp accepts (Held-Karp needs O(n * 2^n) memory).
constexpr std::size_t MAX_EXACT_STOPS = 18;

struct ExactTour {
  Tour tour;      // starts at node 0
  double length;  // closed tour length
};

// Optimal closed tour starting at node 0 (Held-Karp dynamic programming). Costs are read as
// cost(i, j), so asymmetric problems are handled. Throws std::invalid_argument if
// problem.size() < 3 or > MAX_EXACT_STOPS.
ExactTour solve_tsp(const GraphProblem& problem);

struct ExactCost {
  double steps;         // n^2 * 2^n
  double memory_bytes;  // n * 2^n doubles
};

// Rough work estimate for UI explanations. Valid for any n >= 1; values may be huge.
ExactCost estimate(std::size_t n);

}  // namespace exact
}  // namespace ethorithm

#endif  // ETHORITHM_EXACT_TSP_EXACT_HPP
