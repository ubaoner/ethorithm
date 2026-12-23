#include "ethorithm/algorithms/aco.hpp"

#include <algorithm>
#include <stdexcept>

#include "detail/ant_walk.hpp"

namespace ethorithm {

namespace {
constexpr double MIN_PHEROMONE = 1e-12;
}  // namespace

ParamSchema Aco::schema() const {
  return {
      {"ant_count", ParamType::Integer, 1, 500, 20, "Number of ants that build a tour each iteration."},
      {"alpha", ParamType::Real, 0.0, 5.0, 1.0,
       "How strongly ants follow existing pheromone trails."},
      {"beta", ParamType::Real, 0.0, 10.0, 3.0,
       "How strongly ants prefer shorter edges."},
      {"evaporation", ParamType::Real, 0.01, 1.0, 0.5,
       "Fraction of pheromone that evaporates from every edge each iteration."},
      {"deposit", ParamType::Real, 0.01, 1000.0, 1.0,
       "Pheromone strength each ant lays, divided by the length of its tour."},
      {"initial_pheromone", ParamType::Real, 0.001, 10.0, 1.0,
       "Pheromone level on every edge before the first iteration."},
      {"local_search", ParamType::Integer, 0, 1, 0,
       "1: polish each ant's tour with 2-opt + Or-opt before it deposits."},
      {"neighbour_count", ParamType::Integer, 0, 50, 0,
       "With local_search 1, polish faster by only joining stops to this many of their nearest. Must be well above the "
       "size of the largest group of stops close together. 0: try every move."},
  };
}

std::vector<std::string_view> Aco::phases() const {
  return {"construct_tours", "evaporate", "deposit"};
}

void Aco::require_initialized() const {
  if (!initialized()) throw std::logic_error("Aco: not initialized");
}

Population Aco::population() const {
  require_initialized();
  Population pop = ants_population();
  if (explain()) add_explain_channels(pop);
  return pop;
}

Solution Aco::best() const {
  require_initialized();
  return best_;
}

void Aco::do_initialize(const ResolvedParams& params) {
  initialize_ants(params);
  evaporation_ = params.real("evaporation");
  deposit_ = params.real("deposit");
  pheromone_.assign(n_ * n_, params.real("initial_pheromone"));
}

void Aco::do_step() {
  announce("construct_tours");
  construct_tours();
  if (explain()) {
    for (std::size_t a = 0; a < ants_; ++a) explain_deposit_[a] = deposit_ / std::max(lengths_[a], detail::MIN_COST);
  }

  announce("evaporate");
  for (double& t : pheromone_) t = std::max((1.0 - evaporation_) * t, MIN_PHEROMONE);

  announce("deposit");
  for (std::size_t a = 0; a < ants_; ++a) {
    const double amount = deposit_ / std::max(lengths_[a], detail::MIN_COST);
    for (std::size_t k = 0; k < n_; ++k) {
      const std::size_t i = tours_[a * n_ + k];
      const std::size_t j = tours_[a * n_ + (k + 1) % n_];
      pheromone_[i * n_ + j] += amount;
      if (symmetric_) pheromone_[j * n_ + i] += amount;
    }
  }
}

}  // namespace ethorithm
