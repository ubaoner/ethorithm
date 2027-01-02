#include "ethorithm/algorithms/ga.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "detail/table_size.hpp"

namespace ethorithm {

ParamSchema Ga::schema() const {
  return {
      {"population_size", ParamType::Integer, 2, 1000, 40, "Number of individuals in the population."},
      {"bits_per_dimension", ParamType::Integer, 4, 32, 16,
       "Bits that encode each coordinate. More bits give a finer grid of positions."},
      {"gray_code", ParamType::Integer, 0, 1, 1,
       "1: the bits are a Gray code, where neighbouring positions differ in one bit. 0: a plain binary number."},
      {"crossover_rate", ParamType::Real, 0.0, 1.0, 0.9,
       "Chance that a child mixes the bits of two parents instead of copying the first."},
      {"mutation_rate", ParamType::Real, -1.0, 1.0, detail::BitBreeding::AUTOMATIC,
       "Chance that each bit of a child flips, from 0 to 1. -1: automatic, 3 / number of bits of an individual."},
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
  Population pop;
  pop.dimensions = dims_;
  pop.positions = positions_;
  breeding_.add_to(pop);
  return pop;
}

Solution Ga::best() const {
  require_initialized();
  return best_;
}

namespace {

// Ga::decode without its checks.
double decode_bits(const std::uint8_t* bits, std::size_t count, double lo, double hi, bool gray_code) {
  std::uint64_t value = 0;
  // A Gray bit says whether the plain bit differs from the one before it, which is the last of `value`.
  for (std::size_t b = 0; b < count; ++b) value = value << 1 | (gray_code ? bits[b] ^ (value & 1) : bits[b]);
  const std::uint64_t max = (std::uint64_t{1} << count) - 1;
  if (value == max) return hi;  // lo + (hi - lo) can round to a neighbour of hi
  const double fraction = static_cast<double>(value) / static_cast<double>(max);
  return std::min(hi, lo + (hi - lo) * fraction);
}

}  // namespace

double Ga::decode(const std::uint8_t* bits, std::size_t count, double lo, double hi, bool gray_code) {
  if (count < 1 || count > 32) throw std::invalid_argument("count: must be between 1 and 32 bits");
  for (std::size_t b = 0; b < count; ++b) {
    if (bits[b] > 1) throw std::invalid_argument("bits: must each be 0 or 1");
  }
  // Written so that NaN is refused too.
  if (!(lo <= hi) || !std::isfinite(hi - lo)) throw std::invalid_argument("lo: must not be above hi, with a finite range");
  return decode_bits(bits, count, lo, hi, gray_code);
}

double Ga::evaluate(const std::uint8_t* chromosome, std::vector<double>& x) {
  const auto& p = problem();
  for (std::size_t d = 0; d < dims_; ++d) {
    x[d] = decode_bits(chromosome + d * bits_, bits_, p.lower()[d], p.upper()[d], gray_code_);
  }
  double fitness = p.evaluate(x);
  // NaN compares false with everything, so it would break the sort for elites and could win tournaments.
  if (std::isnan(fitness)) fitness = std::numeric_limits<double>::infinity();
  // The first individual counts even at infinity, so best() is always a point inside the bounds.
  if (best_.position.empty() || fitness < best_.fitness) best_ = Solution{x, fitness};
  return fitness;
}

void Ga::do_initialize(const ResolvedParams& params) {
  bits_ = params.integer("bits_per_dimension");
  gray_code_ = params.integer("gray_code") == 1;
  dims_ = problem().dimensions();
  const std::size_t agents = params.integer("population_size");
  detail::check_table("population_size * dimensions", {agents, dims_}, detail::MAX_COORDINATES);
  detail::check_table("population_size * dimensions * bits_per_dimension", {agents, dims_, bits_},
                      detail::MAX_CHROMOSOME_BITS);
  breeding_.initialize(params, dims_ * bits_, 3.0, rng());
  const std::size_t count = breeding_.count();

  positions_.assign(count * dims_, 0.0);
  best_ = Solution{};
  std::vector<double> x(dims_);
  for (std::size_t i = 0; i < count; ++i) {
    breeding_.set_fitness(i, evaluate(breeding_.chromosome(i), x));
    std::copy(x.begin(), x.end(), positions_.begin() + static_cast<std::ptrdiff_t>(i * dims_));
  }
  count_evaluations(count);
}

void Ga::do_step() {
  announce("selection");
  breeding_.select(rng());

  announce("crossover");
  breeding_.cross(rng());

  announce("mutation");
  breeding_.mutate(rng());

  announce("evaluate");
  std::vector<double> next_positions = positions_;  // elites keep their row, position and fitness
  std::vector<double> next_fitness = breeding_.fitness();
  std::vector<double> x(dims_);
  for (std::size_t i = 0; i < breeding_.count(); ++i) {
    if (breeding_.is_elite_now(i)) continue;
    next_fitness[i] = evaluate(breeding_.child(i), x);
    std::copy(x.begin(), x.end(), next_positions.begin() + static_cast<std::ptrdiff_t>(i * dims_));
  }
  count_evaluations(breeding_.count() - breeding_.elitism());

  announce("replacement");
  positions_.swap(next_positions);
  breeding_.replace(std::move(next_fitness));
}

}  // namespace ethorithm
