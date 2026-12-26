#ifndef ETHORITHM_TEST_BREEDING_HASH_HPP
#define ETHORITHM_TEST_BREEDING_HASH_HPP

#include <cstdint>

#include "ethorithm/population.hpp"

namespace ethorithm_test {

// FNV-1a over everything that records how a generation was bred, so a test can pin a whole run in one number.
inline std::uint64_t breeding_hash(const ethorithm::Population& pop) {
  std::uint64_t h = 1469598103934665603ull;
  const auto add = [&h](const auto& values) {
    for (const auto v : values) {
      h ^= static_cast<std::uint64_t>(v);
      h *= 1099511628211ull;
    }
  };
  for (const char* name : {"chromosome", "parents", "crossover_point", "mutated_bits"}) add(pop.channel(name)->data);
  add(pop.roles);
  return h;
}

}  // namespace ethorithm_test

#endif  // ETHORITHM_TEST_BREEDING_HASH_HPP
