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

// One ant's tour from `start`: each next stop j is drawn with weight pheromone(i, j)^alpha * (1 / cost(i, j))^beta,
// uniformly when the weights sum to 0 or overflow. pheromone: n*n, row-major.
// choices: when non-null, (n-1)*n doubles receiving the per-decision probabilities.
Tour ant_walk(const GraphProblem& p, const std::vector<double>& pheromone, double alpha, double beta,
              std::size_t start, Rng& rng, double* choices);

}  // namespace detail
}  // namespace ethorithm

#endif  // ETHORITHM_DETAIL_ANT_WALK_HPP
