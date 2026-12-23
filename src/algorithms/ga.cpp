#include "ethorithm/algorithms/ga.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace ethorithm {

namespace {

// Indices into role_names.
constexpr std::uint8_t ELITE = 0;
constexpr std::uint8_t OFFSPRING = 1;

}  // namespace

ParamSchema Ga::schema() const {
  return {
      {"population_size", ParamType::Integer, 2, 1000, 40, "Number of individuals in the population."},
      {"bits_per_dimension", ParamType::Integer, 4, 32, 16,
       "Bits that encode each coordinate. More bits give a finer grid of positions."},
      {"crossover_rate", ParamType::Real, 0.0, 1.0, 0.9,
       "Chance that a child mixes the bits of two parents instead of copying the first."},
      {"mutation_rate", ParamType::Real, 0.0, 1.0, 0.01, "Chance that each bit of a child flips."},
      {"tournament_size", ParamType::Integer, 2, 10, 3,
       "Individuals drawn for each tournament; the best of them becomes a parent."},
      {"elitism", ParamType::Integer, 0, 10, 1,
       "Number of best individuals that survive unchanged. Must be less than population_size."},
  };
}

std::vector<std::string_view> Ga::phases() const {
  return {"selection", "crossover", "mutation", "evaluate", "replacement"};
}

void Ga::require_initialized() const {
  if (!initialized()) throw std::logic_error("Ga: not initialized");
}

Population Ga::population() const {
  require_initialized();
  const auto numbers = [](const auto& v) { return std::vector<double>(v.begin(), v.end()); };
  Population pop;
  pop.dimensions = dims_;
  pop.positions = positions_;
  pop.fitness = fitness_;
  pop.roles = roles_;
  pop.role_names = {"elite", "offspring"};
  pop.channels.push_back({"chromosome", ChannelScope::Agent, total_, numbers(chromosomes_)});
  pop.channels.push_back({"parents", ChannelScope::Agent, 2, numbers(parents_)});
  pop.channels.push_back({"crossover_point", ChannelScope::Agent, 1, numbers(cuts_)});
  pop.channels.push_back({"mutated_bits", ChannelScope::Agent, total_, numbers(mutated_)});
  return pop;
}

Solution Ga::best() const {
  require_initialized();
  return best_;
}

double Ga::decode(const std::uint8_t* bits, std::size_t count, double lo, double hi) {
  if (count < 1 || count > 32) throw std::invalid_argument("count: must be between 1 and 32 bits");
  std::uint64_t value = 0;
  for (std::size_t b = 0; b < count; ++b) value = value << 1 | bits[b];
  const std::uint64_t max = (std::uint64_t{1} << count) - 1;
  if (value == max) return hi;  // lo + (hi - lo) can round to a neighbour of hi
  const double fraction = static_cast<double>(value) / static_cast<double>(max);
  return std::min(hi, lo + (hi - lo) * fraction);
}

double Ga::evaluate(const std::uint8_t* chromosome, std::vector<double>& x) {
  const auto& p = problem();
  for (std::size_t d = 0; d < dims_; ++d) {
    x[d] = decode(chromosome + d * bits_, bits_, p.lower()[d], p.upper()[d]);
  }
  double fitness = p.evaluate(x);
  // NaN compares false with everything, so it would break the sort for elites and could win tournaments.
  if (std::isnan(fitness)) fitness = std::numeric_limits<double>::infinity();
  // The first individual counts even at infinity, so best() is always a point inside the bounds.
  if (best_.position.empty() || fitness < best_.fitness) best_ = Solution{x, fitness};
  return fitness;
}

std::size_t Ga::tournament() {
  std::size_t winner = rng().uniform_index(count_);
  for (std::size_t k = 1; k < tournament_size_; ++k) {
    const std::size_t rival = rng().uniform_index(count_);
    if (fitness_[rival] < fitness_[winner]) winner = rival;
  }
  return winner;
}

void Ga::do_initialize(const ResolvedParams& params) {
  count_ = params.integer("population_size");
  bits_ = params.integer("bits_per_dimension");
  crossover_rate_ = params.real("crossover_rate");
  mutation_rate_ = params.real("mutation_rate");
  tournament_size_ = params.integer("tournament_size");
  elitism_ = params.integer("elitism");
  if (elitism_ >= count_) throw std::invalid_argument("elitism: must be less than population_size");
  dims_ = problem().dimensions();
  total_ = dims_ * bits_;

  chromosomes_.assign(count_ * total_, 0);
  for (auto& bit : chromosomes_) bit = static_cast<std::uint8_t>(rng().uniform_index(2));
  positions_.assign(count_ * dims_, 0.0);
  fitness_.assign(count_, 0.0);
  roles_.assign(count_, OFFSPRING);
  parents_.assign(count_ * 2, 0);
  cuts_.assign(count_, 0);
  mutated_.assign(count_ * total_, 0);
  best_ = Solution{};
  std::vector<double> x(dims_);
  for (std::size_t i = 0; i < count_; ++i) {
    fitness_[i] = evaluate(&chromosomes_[i * total_], x);
    std::copy(x.begin(), x.end(), positions_.begin() + static_cast<std::ptrdiff_t>(i * dims_));
    parents_[i * 2] = parents_[i * 2 + 1] = i;
  }
  count_evaluations(count_);
}

void Ga::do_step() {
  announce("selection");
  std::vector<std::size_t> order(count_);
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::stable_sort(order.begin(), order.end(),
                   [this](std::size_t a, std::size_t b) { return fitness_[a] < fitness_[b]; });
  std::vector<std::uint8_t> next_roles(count_, OFFSPRING);
  for (std::size_t k = 0; k < elitism_; ++k) next_roles[order[k]] = ELITE;
  for (std::size_t i = 0; i < count_; ++i) {
    const bool elite = next_roles[i] == ELITE;
    parents_[i * 2] = elite ? i : tournament();
    parents_[i * 2 + 1] = elite ? i : tournament();
  }
  // The last step's cuts and flips do not belong to these parents.
  std::fill(cuts_.begin(), cuts_.end(), std::size_t{0});
  std::fill(mutated_.begin(), mutated_.end(), std::uint8_t{0});

  announce("crossover");
  std::vector<std::uint8_t> children(count_ * total_);
  for (std::size_t i = 0; i < count_; ++i) {
    if (next_roles[i] == OFFSPRING && rng().uniform() < crossover_rate_) {
      cuts_[i] = 1 + rng().uniform_index(total_ - 1);
    }
    const std::size_t cut = cuts_[i] > 0 ? cuts_[i] : total_;
    const std::uint8_t* first = &chromosomes_[parents_[i * 2] * total_];
    const std::uint8_t* second = &chromosomes_[parents_[i * 2 + 1] * total_];
    std::uint8_t* child = &children[i * total_];
    std::copy(first, first + cut, child);
    std::copy(second + cut, second + total_, child + cut);
  }

  announce("mutation");
  for (std::size_t i = 0; i < count_; ++i) {
    if (next_roles[i] == ELITE) continue;
    for (std::size_t k = i * total_; k < (i + 1) * total_; ++k) {
      if (rng().uniform() < mutation_rate_) {
        children[k] ^= 1;
        mutated_[k] = 1;
      }
    }
  }

  announce("evaluate");
  std::vector<double> next_positions = positions_;  // elites keep their row, position and fitness
  std::vector<double> next_fitness = fitness_;
  std::vector<double> x(dims_);
  for (std::size_t i = 0; i < count_; ++i) {
    if (next_roles[i] == ELITE) continue;
    next_fitness[i] = evaluate(&children[i * total_], x);
    std::copy(x.begin(), x.end(), next_positions.begin() + static_cast<std::ptrdiff_t>(i * dims_));
  }
  count_evaluations(count_ - elitism_);

  announce("replacement");
  chromosomes_.swap(children);
  positions_.swap(next_positions);
  fitness_.swap(next_fitness);
  roles_.swap(next_roles);
}

}  // namespace ethorithm
