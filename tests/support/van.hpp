#ifndef ETHORITHM_TEST_VAN_HPP
#define ETHORITHM_TEST_VAN_HPP

#include <cstdint>
#include <vector>

namespace ethorithm_test {

// Twelve parcels to choose from, and a van that carries VAN_LIMIT.
inline const std::vector<std::int64_t> VAN_WEIGHTS = {12, 7, 11, 8, 9, 6, 14, 3, 10, 5, 13, 4};
inline const std::vector<double> VAN_VALUES = {24, 13, 23, 15, 16, 11, 28, 5, 19, 9, 27, 7};
constexpr std::int64_t VAN_LIMIT = 50;
// The only best load: value 102, weight exactly 50 (checked by trying all 4096).
inline const std::vector<std::uint8_t> VAN_BEST = {1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0};

}  // namespace ethorithm_test

#endif  // ETHORITHM_TEST_VAN_HPP
