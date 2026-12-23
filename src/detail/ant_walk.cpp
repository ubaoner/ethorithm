#include "detail/ant_walk.hpp"

#include <algorithm>
#include <cmath>

namespace ethorithm {
namespace detail {

std::vector<double> distance_weights(const GraphProblem& p, double beta) {
  std::vector<double> weights;
  weights.reserve(p.costs().size());
  for (double cost : p.costs()) weights.push_back(std::pow(1.0 / std::max(cost, MIN_COST), beta));
  return weights;
}

Tour ant_walk(std::size_t n, const std::vector<double>& pheromone, double alpha,
              const std::vector<double>& distance_weight, std::size_t start, Rng& rng, double* choices) {
  Tour tour;
  tour.reserve(n);
  std::vector<bool> visited(n, false);
  std::vector<std::size_t> candidates;
  std::vector<double> cumulative;
  candidates.reserve(n);
  cumulative.reserve(n);
  tour.push_back(start);
  visited[start] = true;
  while (tour.size() < n) {
    const std::size_t i = tour.back();
    candidates.clear();
    cumulative.clear();
    double total = 0.0;
    for (std::size_t j = 0; j < n; ++j) {
      if (visited[j]) continue;
      const double trail = pheromone[i * n + j];
      // The default alpha is 1, where the power is the trail itself.
      const double w = (alpha == 1.0 ? trail : std::pow(trail, alpha)) * distance_weight[i * n + j];
      candidates.push_back(j);
      total += w;
      cumulative.push_back(total);
    }
    std::size_t chosen = candidates.size() - 1;
    const bool weighted = total > 0.0 && std::isfinite(total);
    if (choices) {
      // Row for this decision: widths of the cumulative intervals, i.e. the exact intervals the roulette uses.
      double* row = choices + (tour.size() - 1) * n;
      std::fill(row, row + n, 0.0);
      for (std::size_t k = 0; k < candidates.size(); ++k) {
        const double w = cumulative[k] - (k == 0 ? 0.0 : cumulative[k - 1]);
        row[candidates[k]] = weighted ? w / total : 1.0 / static_cast<double>(candidates.size());
      }
    }
    if (weighted) {
      const double r = rng.uniform() * total;
      for (std::size_t k = 0; k < candidates.size(); ++k) {
        if (r < cumulative[k]) {
          chosen = k;
          break;
        }
      }
    } else {
      chosen = rng.uniform_index(candidates.size());
    }
    const std::size_t next = candidates[chosen];
    tour.push_back(next);
    visited[next] = true;
  }
  return tour;
}

}  // namespace detail
}  // namespace ethorithm
