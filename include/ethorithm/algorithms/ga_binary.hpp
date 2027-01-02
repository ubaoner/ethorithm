#ifndef ETHORITHM_ALGORITHMS_GA_BINARY_HPP
#define ETHORITHM_ALGORITHMS_GA_BINARY_HPP

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include "ethorithm/detail/bit_breeding.hpp"
#include "ethorithm/optimizer.hpp"

namespace ethorithm {

// A child whose parents and cut someone chose; see GaBinary::child_of for what they mean.
struct HandMadeChild {
  std::size_t parent_a = 0;
  std::size_t parent_b = 0;
  std::size_t cut = 0;
};

// Genetic algorithm for yes/no problems: one gene per choice. Each step the `elitism` best survive as they are, and
// every other agent is replaced by one child of two tournament winners: single-point crossover, then bit flips. A
// NaN score counts as +infinity.
//
// By default every choice of a child flips with a chance of 1 / number of choices, so one flip per child on average.
// The parameter mutation_rate sets a fixed chance instead; its default, -1, stands for the automatic one.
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

  // Breeds the next generation from parents you choose, in place of step(). `picks` are rows of population(), at least
  // two different ones; repeats are ignored. The new generation holds, in this order:
  //   - with keep_picks, the picks, unchanged and in the given order. They have the role "elite", and "parents" names
  //     the row each came from, twice.
  //   - `children`, made as child_of() makes them and not mutated. Their parents can be any individuals.
  //   - in all other places, children of two different picks drawn at random, cut at a random point and then mutated at
  //     mutation_rate. With a single choice there is no place to cut, and a child starts as a copy of its first parent.
  // Kept picks alone must leave at least one place free; together with `children` they may fill the population
  // exactly, but not exceed it. crossover_rate, tournament_size and elitism do not apply. Phases, channels, best(),
  // evaluations() and iteration() go on as in step(), and a later step() starts from the new population.
  //
  // Throws std::logic_error before initialize, and std::invalid_argument, starting with the argument's name, for a bad
  // argument. If it throws one of these, or an exception from the score, from an observer's on_phase or for lack of
  // memory, the population with its channels, best(), iteration(), evaluations() and the random state are as they were
  // before the call. An exception from an observer's on_iteration_end comes too late for that: as for step(), the new
  // generation is complete and stays.
  void breed_from(const std::vector<std::size_t>& picks, bool keep_picks = false,
                  const std::vector<HandMadeChild>& children = {});

  // The child of two rows of population(), without mutation. `cut` is what "crossover_point" shows: the index of the
  // first choice taken from parent_b. All before it come from parent_a; 0 means no crossover, a copy of parent_a. The
  // parents may be the same row. Changes nothing, not even the random state.
  //
  // Throws std::logic_error before initialize, and std::invalid_argument, starting with the argument's name, for a row
  // outside the population or a cut that is not below the number of choices.
  BinaryProblem::Choices child_of(std::size_t parent_a, std::size_t parent_b, std::size_t cut) const;

 protected:
  void do_initialize(const ResolvedParams& params) override;
  void do_step() override;

 private:
  void require_initialized() const;
  // Scores one chromosome and updates best_. Returns the fitness, never NaN.
  double evaluate(const std::uint8_t* chromosome, BinaryProblem::Choices& x);
  void evaluate_and_replace();  // the last two phases

  detail::BitBreeding breeding_;  // the chromosomes, their fitness and family tree
  Solution best_;
};

}  // namespace ethorithm

#endif  // ETHORITHM_ALGORITHMS_GA_BINARY_HPP
