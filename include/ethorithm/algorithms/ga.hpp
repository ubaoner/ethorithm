#ifndef ETHORITHM_ALGORITHMS_GA_HPP
#define ETHORITHM_ALGORITHMS_GA_HPP

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include "ethorithm/detail/bit_breeding.hpp"
#include "ethorithm/optimizer.hpp"

namespace ethorithm {

// Genetic algorithm on binary chromosomes: every dimension is bits_per_dimension bits, which stand for a whole number
// that is scaled linearly into the bounds. Each step the `elitism` best survive as they are, and every other agent is
// replaced by one child of two tournament winners: single-point crossover, then bit flips. A NaN objective value counts
// as +infinity.
//
// The bits are a Gray code by default: neighbouring numbers differ in one bit, so one flip can always take a
// coordinate to the next place on its grid. With the parameter gray_code 0 they are a plain binary number. There,
// neighbours can differ in many bits, such as 0111 and 1000, and a population on the wrong side of such a place can
// stay there for good.
//
// By default every bit of a child flips with a chance of 3 / (dimensions * bits_per_dimension), so three flips per
// child on average. The parameter mutation_rate sets a fixed chance instead; its default, -1, stands for the automatic
// one.
//
// An elite keeps its row, so agent i before and after the step is the same individual; children take the other
// rows. Of equally good agents, the one in the lower row survives.
//
// population() always carries these agent channels, with or without explain recording:
//   "chromosome"       all bits of the agent, dimension after dimension, most significant bit first, in the coding that
//                      gray_code chose. decode() gives the coordinate.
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

  // The value of `count` bits (each 0 or 1, most significant first) on a linear scale: the number 0 gives exactly lo,
  // the largest exactly hi. gray_code is the run's parameter of that name. If true, the bits are a Gray code, where bit
  // k of the plain number is the exclusive or of the bits 0 to k, and the largest number is 100...0. If false they are
  // the plain number itself, and the largest is 111...1. Throws std::invalid_argument unless count is 1 to 32, every
  // bit 0 or 1, lo <= hi and hi - lo finite.
  static double decode(const std::uint8_t* bits, std::size_t count, double lo, double hi, bool gray_code);

 protected:
  void do_initialize(const ResolvedParams& params) override;
  void do_step() override;

 private:
  void require_initialized() const;
  // Decodes and evaluates one chromosome, and updates best_. Returns the fitness, never NaN.
  double evaluate(const std::uint8_t* chromosome, std::vector<double>& x);

  detail::BitBreeding breeding_;  // the chromosomes, their fitness and family tree
  std::size_t dims_ = 0;
  std::size_t bits_ = 0;           // per dimension
  bool gray_code_ = true;
  std::vector<double> positions_;  // count * dims
  Solution best_;
};

}  // namespace ethorithm

#endif  // ETHORITHM_ALGORITHMS_GA_HPP
