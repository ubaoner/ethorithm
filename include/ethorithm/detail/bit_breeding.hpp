// Internal breeding operators of the genetic algorithms, installed only because their classes hold them as a
// member. Not part of the public API: use Ga.
#ifndef ETHORITHM_DETAIL_BIT_BREEDING_HPP
#define ETHORITHM_DETAIL_BIT_BREEDING_HPP

#include <cstddef>
#include <cstdint>
#include <vector>

#include "ethorithm/params.hpp"
#include "ethorithm/population.hpp"
#include "ethorithm/rng.hpp"

namespace ethorithm {
namespace detail {

// A population of bit strings and how one generation is bred from the last: elites, tournaments, single-point
// crossover and bit flips. What the bits mean, how they are scored and when the phases are announced is up to the
// owner.
class BitBreeding {
 public:
  static constexpr std::uint8_t ELITE = 0, OFFSPRING = 1;  // indices into role_names

  // Reads population_size, crossover_rate, mutation_rate, tournament_size and elitism, then draws every bit.
  // Throws std::invalid_argument("elitism: must be less than population_size") before drawing.
  void initialize(const ResolvedParams& params, std::size_t bits, Rng& rng);

  std::size_t count() const { return count_; }
  std::size_t elitism() const { return elitism_; }
  const std::uint8_t* chromosome(std::size_t i) const { return &chromosomes_[i * bits_]; }  // current population
  const std::vector<double>& fitness() const { return fitness_; }
  void set_fitness(std::size_t i, double fitness) { fitness_[i] = fitness; }  // while initializing

  // One step, in this order. The owner announces the phases and evaluates between mutate() and replace().
  void select(Rng& rng);  // elites and parents; also clears the last step's cuts and flips
  void cross(Rng& rng);
  void mutate(Rng& rng);
  bool is_elite_now(std::size_t i) const { return next_roles_[i] == ELITE; }  // of the step in progress; keeps its row
  const std::uint8_t* child(std::size_t i) const { return &children_[i * bits_]; }  // after cross()
  void replace(std::vector<double> next_fitness);

  // Sets fitness, roles, role_names and appends chromosome, parents, crossover_point, mutated_bits.
  void add_to(Population& pop) const;

 private:
  std::size_t tournament(Rng& rng) const;

  std::size_t count_ = 0;
  std::size_t bits_ = 0;  // per individual
  double crossover_rate_ = 0.0;
  double mutation_rate_ = 0.0;
  std::size_t tournament_size_ = 0;
  std::size_t elitism_ = 0;
  std::vector<std::uint8_t> chromosomes_;  // count * bits
  std::vector<double> fitness_;            // count
  std::vector<std::uint8_t> roles_;        // count
  std::vector<std::size_t> parents_;       // count * 2
  std::vector<std::size_t> cuts_;          // count
  std::vector<std::uint8_t> mutated_;      // count * bits
  // The generation being bred, unpublished until replace(): if scoring a child throws, the old one stays whole.
  std::vector<std::uint8_t> children_;    // count * bits
  std::vector<std::uint8_t> next_roles_;  // count
};

}  // namespace detail
}  // namespace ethorithm

#endif  // ETHORITHM_DETAIL_BIT_BREEDING_HPP
