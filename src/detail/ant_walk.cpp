#include "detail/ant_walk.hpp"

#include <algorithm>
#include <cmath>

namespace ethorithm {
namespace detail {

Tour ant_walk(const GraphProblem& p, const std::vector<double>& pheromone, double alpha, double beta,
              std::size_t start, Rng& rng, double* choices) {
  const std::size_t n = p.size();
  Tour tour;
  tour.reserve(n);
  std::vector<bool> visited(n, false);
  std::vector<std::size_t> candidates;
  std::vector<double> cumulative;
  tour.push_back(start);
  visited[start] = true;
  while (tour.size() < n) {
    const std::size_t i = tour.back();
    candidates.clear();
    cumulative.clear();
    double total = 0.0;
    for (std::size_t j = 0; j < n; ++j) {
      if (visited[j]) continue;
      const double eta = 1.0 / std::max(p.cost(i, j), MIN_COST);
      const double w = std::pow(pheromone[i * n + j], alpha) * std::pow(eta, beta);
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
