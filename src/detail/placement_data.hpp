#ifndef ETHORITHM_DETAIL_PLACEMENT_DATA_HPP
#define ETHORITHM_DETAIL_PLACEMENT_DATA_HPP

#include <cstddef>
#include <vector>

#include "ethorithm/problems/graph_problem.hpp"

namespace ethorithm {
namespace detail {

// Throw std::invalid_argument, starting with the field's name, for what the placement functions do not accept.
void check_homes(const std::vector<Point2>& homes);
void check_stations(std::size_t stations);

}  // namespace detail
}  // namespace ethorithm

#endif  // ETHORITHM_DETAIL_PLACEMENT_DATA_HPP
