// Internal helper shared by the ant algorithms. Not installed and not part of the public API.
#ifndef ETHORITHM_DETAIL_ANT_WALK_HPP
#define ETHORITHM_DETAIL_ANT_WALK_HPP

#include <cstddef>
#include <vector>

#include "ethorithm/problems/graph_problem.hpp"
#include "ethorithm/rng.hpp"

namespace ethorithm {
namespace detail {

// Floor for leg costs and tour lengths before dividing by them; stops may coincide.
constexpr double MIN_COST = 1e-9;

// (1 / cost(i, j))^beta for every pair, n*n row-major: how strongly distance alone draws an ant from i to j.
// It depends only on the problem and beta, so callers compute it once per initialize.
std::vector<double> distance_weights(const GraphProblem& p, double beta);

// One ant's tour of n stops from `start`: each next stop j is drawn with weight
// pheromone(i, j)^alpha * distance_weight(i, j), uniformly when the weights sum to 0 or overflow.
// pheromone, distance_weight: n*n, row-major; the latter from distance_weights().
// choices: when non-null, (n-1)*n doubles receiving the per-decision probabilities.
Tour ant_walk(std::size_t n, const std::vector<double>& pheromone, double alpha,
              const std::vector<double>& distance_weight, std::size_t start, Rng& rng, double* choices);

}  // namespace detail
}  // namespace ethorithm

#endif  // ETHORITHM_DETAIL_ANT_WALK_HPP
