#ifndef ETHORITHM_TEST_BEE_HASH_HPP
#define ETHORITHM_TEST_BEE_HASH_HPP

#include <cstdint>
#include <cstring>
#include <vector>

#include "ethorithm/population.hpp"

namespace ethorithm_test {

// FNV-1a over the bit patterns of positions, fitness, roles and the channels source_index, food_positions,
// food_fitness and trials, so a test can pin a whole run in one number: pass the last hash as `h` to go on from it.
// The channels are named one by one, so channels added later do not change the hash.
inline std::uint64_t bee_hash(const ethorithm::Population& pop, std::uint64_t h = 1469598103934665603ull) {
  const auto add = [&h](std::uint64_t bits) {
    h ^= bits;
    h *= 1099511628211ull;
  };
  const auto add_all = [&add](const std::vector<double>& values) {
    for (const double v : values) {
      std::uint64_t bits = 0;
      static_assert(sizeof bits == sizeof v, "a double has 64 bits");
      std::memcpy(&bits, &v, sizeof v);
      add(bits);
    }
  };
  add_all(pop.positions);
  add_all(pop.fitness);
  for (const std::uint8_t role : pop.roles) add(role);
  for (const char* name : {"source_index", "food_positions", "food_fitness", "trials"}) {
    add_all(pop.channel(name)->data);
  }
  return h;
}

}  // namespace ethorithm_test

#endif  // ETHORITHM_TEST_BEE_HASH_HPP
