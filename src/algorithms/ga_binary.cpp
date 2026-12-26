#include "ethorithm/algorithms/ga_binary.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace ethorithm {

ParamSchema GaBinary::schema() const {
  return {
      {"population_size", ParamType::Integer, 2, 1000, 40, "Number of individuals in the population."},
      {"crossover_rate", ParamType::Real, 0.0, 1.0, 0.9,
       "Chance that a child mixes the bits of two parents instead of copying the first."},
      {"mutation_rate", ParamType::Real, 0.0, 1.0, 0.05,
       "Chance that each choice of a child flips. About 1 / number of choices is a good start."},
      {"tournament_size", ParamType::Integer, 2, 10, 3,
       "Individuals drawn for each tournament; the best of them becomes a parent."},
      {"elitism", ParamType::Integer, 0, 10, 1,
       "Number of best individuals that survive unchanged. Must be less than population_size."},
  };
}

std::vector<std::string_view> GaBinary::phases() const {
  return {"selection", "crossover", "mutation", "evaluate", "replacement"};
}

void GaBinary::require_initialized() const {
  if (!initialized()) throw std::logic_error("GaBinary: not initialized");
}

Population GaBinary::population() const {
  require_initialized();
  Population pop;
  pop.dimensions = problem().size();
  // The chromosomes lie one after the other.
  const std::uint8_t* genes = breeding_.chromosome(0);
  pop.positions.assign(genes, genes + breeding_.count() * pop.dimensions);
  breeding_.add_to(pop);
  return pop;
}

Solution GaBinary::best() const {
  require_initialized();
  return best_;
}

double GaBinary::evaluate(const std::uint8_t* chromosome, BinaryProblem::Choices& x) {
  x.assign(chromosome, chromosome + problem().size());
  double fitness = problem().evaluate(x);
  // NaN compares false with everything, so it would break the sort for elites and could win tournaments.
  if (std::isnan(fitness)) fitness = std::numeric_limits<double>::infinity();
  // The first individual counts even at infinity, so best() is always a full set of choices.
  if (best_.position.empty() || fitness < best_.fitness) {
    best_ = Solution{std::vector<double>(x.begin(), x.end()), fitness};
  }
  return fitness;
}

void GaBinary::do_initialize(const ResolvedParams& params) {
  breeding_.initialize(params, problem().size(), rng());
  best_ = Solution{};
  BinaryProblem::Choices x;
  for (std::size_t i = 0; i < breeding_.count(); ++i) {
    breeding_.set_fitness(i, evaluate(breeding_.chromosome(i), x));
  }
  count_evaluations(breeding_.count());
}

void GaBinary::do_step() {
  announce("selection");
  breeding_.select(rng());

  announce("crossover");
  breeding_.cross(rng());

  announce("mutation");
  breeding_.mutate(rng());

  announce("evaluate");
  std::vector<double> next_fitness = breeding_.fitness();  // elites keep their row and fitness
  BinaryProblem::Choices x;
  for (std::size_t i = 0; i < breeding_.count(); ++i) {
    if (!breeding_.is_elite_now(i)) next_fitness[i] = evaluate(breeding_.child(i), x);
  }
  count_evaluations(breeding_.count() - breeding_.elitism());

  announce("replacement");
  breeding_.replace(std::move(next_fitness));
}

}  // namespace ethorithm
