// Internal breeding operators of the genetic algorithms, installed only because their classes hold them as a
// member. Not part of the public API: use Ga or GaBinary.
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
  static constexpr double AUTOMATIC = -1.0;                // mutation_rate; 0 is a rate of its own: no flips

  // Reads population_size, crossover_rate, mutation_rate, tournament_size and elitism, then draws every bit. For the
  // mutation_rate AUTOMATIC, each bit flips with a chance of automatic_flips / bits, or 1 if that is more.
  // Throws std::invalid_argument, starting with the parameter's name, before drawing: for a mutation_rate below 0
  // other than AUTOMATIC, and for an elitism that is not less than population_size.
  void initialize(const ResolvedParams& params, std::size_t bits, double automatic_flips, Rng& rng);

  std::size_t count() const { return count_; }
  std::size_t elitism() const { return elitism_; }
  const std::uint8_t* chromosome(std::size_t i) const { return &chromosomes_[i * bits_]; }  // current population
  const std::vector<double>& fitness() const { return fitness_; }
  void set_fitness(std::size_t i, double fitness) { fitness_[i] = fitness; }  // while initializing

  // One step, in this order. The owner announces the phases and evaluates between mutate() and replace().
  void select(Rng& rng);  // elites and parents; also clears the last step's cuts and flips
  void cross(Rng& rng);
  void mutate(Rng& rng, std::size_t first = 0);  // leaves the rows before `first` alone
  bool is_elite_now(std::size_t i) const { return next_roles_[i] == ELITE; }  // of the step in progress
  // Row of the first parent in the current population, after select(). An elite's own row: the same as i, unless
  // select_from() moved it.
  std::size_t first_parent(std::size_t i) const { return parents_[i * 2]; }
  const std::uint8_t* child(std::size_t i) const { return &children_[i * bits_]; }  // after cross()
  void replace(std::vector<double> next_fitness);

  // Breeding from chosen parents instead: these two take the place of select() and cross(). The first `kept` picks
  // become elites in the first rows. The next rows get the given parents, two per child, and cuts, one per child. Every
  // other row gets two different picks and a random cut. The caller has checked the arguments: at least two picks, none
  // twice, all rows in range and enough of them.
  void select_from(const std::vector<std::size_t>& picks, std::size_t kept, const std::vector<std::size_t>& parents,
                   Rng& rng);
  void cross_from(std::size_t kept, const std::vector<std::size_t>& cuts, Rng& rng);

  // Writes the child of two rows of the current population: the first parent's bits before the cut, the second's from
  // it on. A cut of 0 copies the first parent.
  void splice(std::size_t first, std::size_t second, std::size_t cut, std::uint8_t* child) const;

  // Sets fitness, roles, role_names and appends chromosome, parents, crossover_point, mutated_bits.
  void add_to(Population& pop) const;

 private:
  std::size_t tournament(Rng& rng) const;
  void forget_last_step();  // clears the cuts and flips, which do not belong to the new parents
  std::size_t random_cut(Rng& rng) const { return 1 + rng.uniform_index(bits_ - 1); }  // needs two bits or more
  void build_children();  // from parents_ and cuts_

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
