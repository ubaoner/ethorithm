#ifndef ETHORITHM_EXACT_KNAPSACK_EXACT_HPP
#define ETHORITHM_EXACT_KNAPSACK_EXACT_HPP

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ethorithm {
namespace exact {

// Most parcels solve_knapsack accepts: one bit of a 64-bit mask each.
constexpr std::size_t MAX_EXACT_ITEMS = 64;
// Largest weight it works through (time and memory grow with it): the smaller of the limit and the total weight.
constexpr std::int64_t MAX_EXACT_LIMIT = 500'000;

struct ExactLoad {
  std::vector<std::uint8_t> picks;  // one entry per parcel: 1 taken, 0 left behind
  double value = 0.0;
  std::int64_t weight = 0;
  bool proven = false;  // no legal load is worth more, as summed in double; always true from solve_knapsack
};

// The most valuable load within the limit (dynamic programming over weight). Deterministic.
// Throws std::invalid_argument for input knapsack_problem refuses, for more than MAX_EXACT_ITEMS parcels, and when
// the limit and the parcels' total weight are both above MAX_EXACT_LIMIT. It never approximates.
ExactLoad solve_knapsack(const std::vector<std::int64_t>& weights, const std::vector<double>& values,
                         std::int64_t limit);

}  // namespace exact
}  // namespace ethorithm

#endif  // ETHORITHM_EXACT_KNAPSACK_EXACT_HPP
