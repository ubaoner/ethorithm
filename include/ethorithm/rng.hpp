#ifndef ETHORITHM_RNG_HPP
#define ETHORITHM_RNG_HPP

#include <array>
#include <cstddef>
#include <cstdint>

namespace ethorithm {

using Seed = std::uint64_t;

namespace detail {
// Exposed for known-answer testing; not part of the public API.
std::uint64_t splitmix64(std::uint64_t& state);
std::uint64_t xoshiro256ss_next(std::array<std::uint64_t, 4>& s);
}  // namespace detail

// Deterministic xoshiro256** generator seeded via splitmix64.
// All library randomness flows through this class.
class Rng {
 public:
  explicit Rng(Seed seed);

  std::uint64_t next_u64();
  double uniform();                                       // [0, 1)
  double uniform(double lo, double hi);                   // [lo, hi)
  std::size_t uniform_index(std::size_t n);               // [0, n); n == 0 throws invalid_argument
  double normal(double mean = 0.0, double stddev = 1.0);  // Box-Muller, caches spare value

 private:
  std::array<std::uint64_t, 4> state_{};
  bool has_spare_ = false;
  double spare_ = 0.0;
};

}  // namespace ethorithm

#endif  // ETHORITHM_RNG_HPP
