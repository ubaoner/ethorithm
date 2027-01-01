#include "ethorithm/bounds/held_karp_bound.hpp"

#include <cmath>
#include <stdexcept>
#include <vector>

#include "detail/tour_search.hpp"

namespace ethorithm {
namespace bounds {

HeldKarpBound held_karp_bound(const GraphProblem& p, std::size_t max_iterations, double upper_bound) {
  if (!p.is_symmetric()) throw std::invalid_argument("held_karp_bound needs symmetric costs");
  if (std::isnan(upper_bound)) throw std::invalid_argument("held_karp_bound: upper_bound is NaN");
  const detail::Costs m = detail::costs_of(p);
  detail::check_tree_cost(m, "held_karp_bound");
  double upper = upper_bound;
  if (!std::isfinite(upper)) upper = detail::tour_length(m, detail::nearest_neighbour(m, 0));
  std::vector<double> pi(p.size(), 0.0);
  const std::size_t iterations = max_iterations == 0 ? 1 : max_iterations;
  detail::AscentResult r = detail::ascend(m, pi, nullptr, upper, iterations, 2.0);
  HeldKarpBound out{r.bound, r.iterations, r.tour, {}};
  if (r.tour) out.tour = detail::tour_from_tree(p.size(), r.tree);
  return out;
}

}  // namespace bounds
}  // namespace ethorithm
