#ifndef ETHORITHM_DETAIL_KNAPSACK_DATA_HPP
#define ETHORITHM_DETAIL_KNAPSACK_DATA_HPP

#include <cstdint>
#include <vector>

namespace ethorithm {
namespace detail {

// What every user of a van's data requires of it. Throws std::invalid_argument, starting with the field's name.
void check_knapsack(const std::vector<std::int64_t>& weights, const std::vector<double>& values, std::int64_t limit);

}  // namespace detail
}  // namespace ethorithm

#endif  // ETHORITHM_DETAIL_KNAPSACK_DATA_HPP
