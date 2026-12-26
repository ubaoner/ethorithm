#include "ethorithm/exact/knapsack_exact.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <string>

#include "detail/knapsack_data.hpp"

namespace ethorithm {
namespace exact {

ExactLoad solve_knapsack(const std::vector<std::int64_t>& weights, const std::vector<double>& values,
                         std::int64_t limit) {
  detail::check_knapsack(weights, values, limit);
  const std::size_t parcels = weights.size();
  if (parcels > MAX_EXACT_ITEMS)
    throw std::invalid_argument("weights must hold at most " + std::to_string(MAX_EXACT_ITEMS) +
                                " parcels for the exact solver");
  // Room beyond the total weight is never used, so a generous limit costs nothing.
  const std::int64_t capacity = std::min(limit, std::accumulate(weights.begin(), weights.end(), std::int64_t{0}));
  if (capacity > MAX_EXACT_LIMIT)
    throw std::invalid_argument("limit and the total weight are both above " + std::to_string(MAX_EXACT_LIMIT) +
                                ", too large for the exact solver; use a larger unit");

  // For each room w: the most value that fits, and which parcels give it (bit i is parcel i).
  std::vector<double> value(static_cast<std::size_t>(capacity) + 1, 0.0);
  std::vector<std::uint64_t> taken(value.size(), 0);
  for (std::size_t i = 0; i < parcels; ++i) {
    // Downwards, so value[w - weights[i]] is still the answer without parcel i.
    for (std::int64_t w = capacity; w >= weights[i]; --w) {
      const auto at = static_cast<std::size_t>(w);
      const auto rest = static_cast<std::size_t>(w - weights[i]);
      const double with_parcel = value[rest] + values[i];
      if (with_parcel > value[at]) {
        value[at] = with_parcel;
        taken[at] = taken[rest] | (std::uint64_t{1} << i);
      }
    }
  }

  ExactLoad best;
  best.picks.assign(parcels, 0);
  best.value = value.back();
  for (std::size_t i = 0; i < parcels; ++i) {
    if (!((taken.back() >> i) & 1u)) continue;
    best.picks[i] = 1;
    best.weight += weights[i];
  }
  best.proven = true;
  return best;
}

}  // namespace exact
}  // namespace ethorithm
