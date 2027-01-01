#include "ethorithm/exact/tsp_exact.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ethorithm {
namespace exact {

ExactTour solve_tsp(const GraphProblem& problem) {
  const std::size_t n = problem.size();
  if (n < 3 || n > MAX_EXACT_STOPS) {
    throw std::invalid_argument("problem: exact solver supports 3 to " +
                                std::to_string(MAX_EXACT_STOPS) + " stops");
  }
  // Subsets of nodes 1..n-1 (bit k is node k+1); the implicit start is node 0.
  const std::size_t m = n - 1;
  const std::size_t subsets = std::size_t{1} << m;
  const double inf = std::numeric_limits<double>::infinity();
  // dp[mask * m + j]: cheapest path from 0 through exactly `mask`, ending at node j+1.
  std::vector<double> dp(subsets * m, inf);
  std::vector<std::uint8_t> parent(subsets * m, 0);  // previous bit index

  for (std::size_t j = 0; j < m; ++j) dp[(std::size_t{1} << j) * m + j] = problem.cost(0, j + 1);

  for (std::size_t mask = 1; mask < subsets; ++mask) {
    for (std::size_t j = 0; j < m; ++j) {
      if (!(mask & (std::size_t{1} << j))) continue;
      const double base = dp[mask * m + j];
      if (base == inf) continue;
      for (std::size_t k = 0; k < m; ++k) {
        if (mask & (std::size_t{1} << k)) continue;
        const std::size_t next = mask | (std::size_t{1} << k);
        const double cand = base + problem.cost(j + 1, k + 1);
        if (cand < dp[next * m + k]) {
          dp[next * m + k] = cand;
          parent[next * m + k] = static_cast<std::uint8_t>(j);
        }
      }
    }
  }

  const std::size_t full = subsets - 1;
  double best = inf;
  std::size_t last = 0;
  for (std::size_t j = 0; j < m; ++j) {
    const double total = dp[full * m + j] + problem.cost(j + 1, 0);
    if (total < best) {
      best = total;
      last = j;
    }
  }

  if (best == inf) throw std::invalid_argument("problem: the costs are too large, the length of every tour overflows");

  Tour reversed;
  reversed.reserve(n);
  std::size_t mask = full;
  std::size_t j = last;
  for (std::size_t i = 0; i < m; ++i) {
    reversed.push_back(j + 1);
    const std::size_t prev = parent[mask * m + j];
    mask &= ~(std::size_t{1} << j);
    j = prev;
  }
  Tour tour;
  tour.reserve(n);
  tour.push_back(0);
  tour.insert(tour.end(), reversed.rbegin(), reversed.rend());
  return {std::move(tour), best};
}

ExactCost estimate(std::size_t n) {
  // An order-of-magnitude estimate; the clamp keeps n^2 * 2^n inside the range of a double.
  const std::size_t clamped = std::min<std::size_t>(n, 1000);
  const double dn = static_cast<double>(clamped);
  const double pow2 = std::ldexp(1.0, static_cast<int>(clamped));
  return {dn * dn * pow2, dn * pow2 * static_cast<double>(sizeof(double))};
}

}  // namespace exact
}  // namespace ethorithm
