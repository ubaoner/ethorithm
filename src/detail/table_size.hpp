// Internal: limits on the largest tables the optimizers hold. Not installed and not part of the public API.
//
// Some systems hand out memory they do not have and end the process once it is used. So a request that is far too large
// is refused before it is made, instead of waiting for std::bad_alloc.
#ifndef ETHORITHM_DETAIL_TABLE_SIZE_HPP
#define ETHORITHM_DETAIL_TABLE_SIZE_HPP

#include <cstddef>
#include <initializer_list>
#include <stdexcept>
#include <string>

namespace ethorithm {
namespace detail {

constexpr std::size_t MAX_COORDINATES = 100'000'000;         // of all agents together: 0.8 GB per table
constexpr std::size_t MAX_CHROMOSOME_BITS = 1'000'000'000;   // of all agents together, one byte each
constexpr std::size_t MAX_RECORDED_CHOICES = 1'000'000'000;  // explain recording of the ants: 8 GB
constexpr std::size_t MAX_ROUTE_NODES = 1'000'000'000;       // stops * nodes of RoadNetwork::tour_problem: 8 GB

// Throws std::invalid_argument, starting with `what`, when the product of the factors is above `most`. The product
// itself is never computed, because it could wrap around. No factor may be 0.
inline void check_table(const std::string& what, std::initializer_list<std::size_t> factors, std::size_t most) {
  std::size_t room = most;
  for (const std::size_t factor : factors) {
    room /= factor;
    if (room == 0) throw std::invalid_argument(what + ": must be at most " + std::to_string(most));
  }
}

}  // namespace detail
}  // namespace ethorithm

#endif  // ETHORITHM_DETAIL_TABLE_SIZE_HPP
