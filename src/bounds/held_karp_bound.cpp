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
  const std::vector<double> capped = detail::cap_costs(detail::costs_of(p));
  const detail::Costs m = capped.empty() ? detail::costs_of(p) : detail::Costs{p.size(), capped.data()};
  detail::check_tree_cost(m, "held_karp_bound");
  double upper = upper_bound;
  if (!std::isfinite(upper)) upper = detail::tour_length(m, detail::nearest_neighbour(m, 0));
  std::vector<double> pi(p.size(), 0.0);
  const std::size_t iterations = max_iterations == 0 ? 1 : max_iterations;
  detail::AscentResult r = detail::ascend(m, pi, nullptr, upper, iterations, 2.0, detail::cheapest_leg(m));
  HeldKarpBound out{r.bound, r.iterations, r.tour, {}};
  if (r.tour) {
    out.tour = detail::tour_from_tree(p.size(), r.tree);
    // It is the shortest for the capped costs. Over a capped leg, its real length is longer, and so is any other's.
    if (!capped.empty() && detail::tour_length(detail::costs_of(p), out.tour) > detail::MAX_TREE_COST)
      detail::refuse_tree_cost("held_karp_bound");
  }
  return out;
}

}  // namespace bounds
}  // namespace ethorithm
