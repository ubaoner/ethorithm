#ifndef ETHORITHM_ALGORITHMS_GA_HPP
#define ETHORITHM_ALGORITHMS_GA_HPP

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include "ethorithm/optimizer.hpp"

namespace ethorithm {

// Genetic algorithm on binary chromosomes: every dimension is bits_per_dimension bits, decoded linearly into its
// bounds. Each step the `elitism` best survive as they are, and every other agent is replaced by one child of two
// tournament winners: single-point crossover, then bit flips. A NaN objective value counts as +infinity.
//
// An elite keeps its row, so agent i before and after the step is the same individual; children take the other
// rows. Of equally good agents, the one in the lower row survives.
//
// population() always carries these agent channels, with or without explain recording:
//   "chromosome"       all bits of the agent, dimension after dimension, most significant bit first.
//   "parents"          rows of parent 1 and parent 2 in the population as it was BEFORE the step; they may be the
//                      same row. An elite points to itself twice, but so can a child whose two tournaments were both
//                      won by its own row: only the role tells an elite.
//   "crossover_point"  index of the first bit taken from parent 2; 0 means no crossover, a copy of parent 1.
//   "mutated_bits"     1 for every bit flipped after crossover, else 0.
// Before the first step there is no family tree yet: every agent has role "offspring" and points to itself, with
// crossover point 0 and no mutated bits.
//
// During a step, positions, fitness, roles and "chromosome" stay those of the old population until the
// `replacement` phase has run. The other three channels describe the new one: "parents" from the `crossover` phase
// on, "crossover_point" from `mutation` on and "mutated_bits" from `evaluate` on; from `crossover` on they are 0
// until then. So an observer in `evaluate` or `replacement` can rebuild each child from its parents' bits. The new
// roles, and with them which agents are the step's elites, appear only once `replacement` has run. best() counts
// the children as soon as `evaluate` has run.
class Ga final : public ContinuousOptimizer {
 public:
  std::string_view id() const override { return "ga"; }
  std::string_view name() const override { return "Genetic Algorithm"; }
  ParamSchema schema() const override;
  std::vector<std::string_view> phases() const override;
  Population population() const override;
  Solution best() const override;

  // The value of `count` bits (each 0 or 1, most significant first) on a linear scale: all zeros give exactly lo,
  // all ones exactly hi. Needs lo <= hi and a finite hi - lo. Throws std::invalid_argument unless count is 1 to 32.
  static double decode(const std::uint8_t* bits, std::size_t count, double lo, double hi);

 protected:
  void do_initialize(const ResolvedParams& params) override;
  void do_step() override;

 private:
  void require_initialized() const;
  std::size_t tournament();
  // Decodes and evaluates one chromosome, and updates best_. Returns the fitness, never NaN.
  double evaluate(const std::uint8_t* chromosome, std::vector<double>& x);

  std::size_t count_ = 0;
  std::size_t dims_ = 0;
  std::size_t bits_ = 0;   // per dimension
  std::size_t total_ = 0;  // dims * bits
  double crossover_rate_ = 0.0;
  double mutation_rate_ = 0.0;
  std::size_t tournament_size_ = 0;
  std::size_t elitism_ = 0;
  std::vector<std::uint8_t> chromosomes_;  // count * total
  std::vector<double> positions_;          // count * dims
  std::vector<double> fitness_;            // count
  std::vector<std::uint8_t> roles_;        // count
  std::vector<std::size_t> parents_;       // count * 2
  std::vector<std::size_t> cuts_;          // count
  std::vector<std::uint8_t> mutated_;      // count * total
  Solution best_;
};

}  // namespace ethorithm

#endif  // ETHORITHM_ALGORITHMS_GA_HPP
