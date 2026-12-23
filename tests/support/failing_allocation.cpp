#include "support/failing_allocation.hpp"

#include <cstddef>
#include <cstdlib>
#include <new>

namespace ethorithm::testing {
int allocations_before_failure = -1;
std::size_t largest_allocation = 0;
}

// Replaces the allocation functions of the whole test program. In a file of its own: inlined into a test, GCC takes
// malloc and free for a mismatch with new and delete.
void* operator new(std::size_t size) {
  int& left = ethorithm::testing::allocations_before_failure;
  if (left >= 0 && left-- == 0) throw std::bad_alloc();
  if (size > ethorithm::testing::largest_allocation) ethorithm::testing::largest_allocation = size;
  if (void* memory = std::malloc(size == 0 ? 1 : size)) return memory;
  throw std::bad_alloc();
}

// The standard one calls the function above, but AddressSanitizer's does not, and would report a mismatch.
void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
  try {
    return operator new(size);
  } catch (const std::bad_alloc&) {
    return nullptr;
  }
}

void operator delete(void* memory) noexcept { std::free(memory); }
void operator delete(void* memory, std::size_t) noexcept { std::free(memory); }
