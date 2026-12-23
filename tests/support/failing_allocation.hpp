#ifndef ETHORITHM_TESTS_SUPPORT_FAILING_ALLOCATION_HPP
#define ETHORITHM_TESTS_SUPPORT_FAILING_ALLOCATION_HPP

namespace ethorithm::testing {

// Set to n, the operator new call after the next n throws std::bad_alloc, once. Negative: none fails.
extern int allocations_before_failure;

}  // namespace ethorithm::testing

#endif  // ETHORITHM_TESTS_SUPPORT_FAILING_ALLOCATION_HPP
