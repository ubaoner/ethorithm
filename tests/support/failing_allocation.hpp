#ifndef ETHORITHM_TESTS_SUPPORT_FAILING_ALLOCATION_HPP
#define ETHORITHM_TESTS_SUPPORT_FAILING_ALLOCATION_HPP

#include <cstddef>

namespace ethorithm::testing {

// Set to n, the operator new call after the next n throws std::bad_alloc, once. Negative: none fails.
extern int allocations_before_failure;

// The most bytes any one operator new call has asked for since a test last set this to 0.
extern std::size_t largest_allocation;

}  // namespace ethorithm::testing

#endif  // ETHORITHM_TESTS_SUPPORT_FAILING_ALLOCATION_HPP
