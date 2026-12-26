#ifndef ETHORITHM_ALGORITHMS_GA_BINARY_HPP
#define ETHORITHM_ALGORITHMS_GA_BINARY_HPP

#include <cstdint>
#include <string_view>
#include <vector>

#include "ethorithm/detail/bit_breeding.hpp"
#include "ethorithm/optimizer.hpp"

namespace ethorithm {

// Genetic algorithm for yes/no problems: one gene per choice. Each step the `elitism` best survive as they are, and
// every other agent is replaced by one child of two tournament winners: single-point crossover, then bit flips. A
// NaN score counts as +infinity.
//
// An elite keeps its row and equally good agents are ranked by row, as in Ga.
//
// population() has one dimension per choice, and an agent's position is its chromosome as 0.0 and 1.0. It always
// carries the agent channels "chromosome", "parents", "crossover_point" and "mutated_bits"; ga.hpp says what they
// mean, what they hold before the first step and which of them an observer sees change during a step.
class GaBinary final : public BinaryOptimizer {
 public:
  std::string_view id() const override { return "ga_binary"; }
  std::string_view name() const override { return "Genetic Algorithm (yes/no)"; }
  ParamSchema schema() const override;
  std::vector<std::string_view> phases() const override;
  Population population() const override;
  Solution best() const override;

 protected:
  void do_initialize(const ResolvedParams& params) override;
  void do_step() override;

 private:
  void require_initialized() const;
  // Scores one chromosome and updates best_. Returns the fitness, never NaN.
  double evaluate(const std::uint8_t* chromosome, BinaryProblem::Choices& x);

  detail::BitBreeding breeding_;  // the chromosomes, their fitness and family tree
  Solution best_;
};

}  // namespace ethorithm

#endif  // ETHORITHM_ALGORITHMS_GA_BINARY_HPP
