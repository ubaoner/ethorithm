#include "ethorithm/detail/bit_breeding.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace ethorithm {
namespace detail {

namespace {

double mutation_rate(double param, double automatic_flips, std::size_t bits) {
  if (param == BitBreeding::AUTOMATIC) return std::min(1.0, automatic_flips / static_cast<double>(bits));
  if (param < 0.0) throw std::invalid_argument("mutation_rate: must be from 0 to 1, or -1 for automatic");
  return param;
}

}  // namespace

void BitBreeding::initialize(const ResolvedParams& params, std::size_t bits, double automatic_flips, Rng& rng) {
  count_ = params.integer("population_size");
  bits_ = bits;
  crossover_rate_ = params.real("crossover_rate");
  mutation_rate_ = mutation_rate(params.real("mutation_rate"), automatic_flips, bits);
  tournament_size_ = params.integer("tournament_size");
  elitism_ = params.integer("elitism");
  if (elitism_ >= count_) throw std::invalid_argument("elitism: must be less than population_size");

  chromosomes_.assign(count_ * bits_, 0);
  for (auto& bit : chromosomes_) bit = static_cast<std::uint8_t>(rng.uniform_index(2));
  fitness_.assign(count_, 0.0);
  roles_.assign(count_, OFFSPRING);
  parents_.assign(count_ * 2, 0);
  for (std::size_t i = 0; i < count_; ++i) parents_[i * 2] = parents_[i * 2 + 1] = i;
  cuts_.assign(count_, 0);
  mutated_.assign(count_ * bits_, 0);
  children_.assign(count_ * bits_, 0);
  next_roles_.assign(count_, OFFSPRING);
}

std::size_t BitBreeding::tournament(Rng& rng) const {
  std::size_t winner = rng.uniform_index(count_);
  for (std::size_t k = 1; k < tournament_size_; ++k) {
    const std::size_t rival = rng.uniform_index(count_);
    if (fitness_[rival] < fitness_[winner]) winner = rival;
  }
  return winner;
}

void BitBreeding::select(Rng& rng) {
  std::vector<std::size_t> order(count_);
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::stable_sort(order.begin(), order.end(),
                   [this](std::size_t a, std::size_t b) { return fitness_[a] < fitness_[b]; });
  next_roles_.assign(count_, OFFSPRING);
  for (std::size_t k = 0; k < elitism_; ++k) next_roles_[order[k]] = ELITE;
  for (std::size_t i = 0; i < count_; ++i) {
    const bool elite = next_roles_[i] == ELITE;
    parents_[i * 2] = elite ? i : tournament(rng);
    parents_[i * 2 + 1] = elite ? i : tournament(rng);
  }
  forget_last_step();
}

void BitBreeding::select_from(const std::vector<std::size_t>& picks, std::size_t kept,
                              const std::vector<std::size_t>& parents, Rng& rng) {
  next_roles_.assign(count_, OFFSPRING);
  for (std::size_t i = 0; i < kept; ++i) {
    next_roles_[i] = ELITE;
    parents_[i * 2] = parents_[i * 2 + 1] = picks[i];
  }
  std::copy(parents.begin(), parents.end(), parents_.begin() + static_cast<std::ptrdiff_t>(kept * 2));
  for (std::size_t i = kept + parents.size() / 2; i < count_; ++i) {
    const std::size_t one = rng.uniform_index(picks.size());
    std::size_t other = rng.uniform_index(picks.size() - 1);
    if (other >= one) ++other;  // skips `one`, so the two differ and every other pick is equally likely
    parents_[i * 2] = picks[one];
    parents_[i * 2 + 1] = picks[other];
  }
  forget_last_step();
}

void BitBreeding::forget_last_step() {
  std::fill(cuts_.begin(), cuts_.end(), std::size_t{0});
  std::fill(mutated_.begin(), mutated_.end(), std::uint8_t{0});
}

void BitBreeding::cross(Rng& rng) {
  for (std::size_t i = 0; i < count_; ++i) {
    // A single bit has no place to cut.
    if (bits_ > 1 && next_roles_[i] == OFFSPRING && rng.uniform() < crossover_rate_) {
      cuts_[i] = random_cut(rng);
    }
  }
  build_children();
}

void BitBreeding::cross_from(std::size_t kept, const std::vector<std::size_t>& cuts, Rng& rng) {
  std::copy(cuts.begin(), cuts.end(), cuts_.begin() + static_cast<std::ptrdiff_t>(kept));
  if (bits_ > 1) {
    for (std::size_t i = kept + cuts.size(); i < count_; ++i) cuts_[i] = random_cut(rng);
  }
  build_children();
}

void BitBreeding::build_children() {
  for (std::size_t i = 0; i < count_; ++i) {
    splice(parents_[i * 2], parents_[i * 2 + 1], cuts_[i], &children_[i * bits_]);
  }
}

void BitBreeding::splice(std::size_t first_row, std::size_t second_row, std::size_t cut, std::uint8_t* child) const {
  if (cut == 0) cut = bits_;
  const std::uint8_t* first = chromosome(first_row);
  const std::uint8_t* second = chromosome(second_row);
  std::copy(first, first + cut, child);
  std::copy(second + cut, second + bits_, child + cut);
}

void BitBreeding::mutate(Rng& rng, std::size_t first) {
  for (std::size_t i = first; i < count_; ++i) {
    if (next_roles_[i] == ELITE) continue;
    for (std::size_t k = i * bits_; k < (i + 1) * bits_; ++k) {
      if (rng.uniform() < mutation_rate_) {
        children_[k] ^= 1;
        mutated_[k] = 1;
      }
    }
  }
}

void BitBreeding::replace(std::vector<double> next_fitness) {
  chromosomes_.swap(children_);
  fitness_ = std::move(next_fitness);
  roles_.swap(next_roles_);
}

void BitBreeding::add_to(Population& pop) const {
  const auto numbers = [](const auto& v) { return std::vector<double>(v.begin(), v.end()); };
  pop.fitness = fitness_;
  pop.roles = roles_;
  pop.role_names = {"elite", "offspring"};
  pop.channels.push_back({"chromosome", ChannelScope::Agent, bits_, numbers(chromosomes_)});
  pop.channels.push_back({"parents", ChannelScope::Agent, 2, numbers(parents_)});
  pop.channels.push_back({"crossover_point", ChannelScope::Agent, 1, numbers(cuts_)});
  pop.channels.push_back({"mutated_bits", ChannelScope::Agent, bits_, numbers(mutated_)});
}

}  // namespace detail
}  // namespace ethorithm
