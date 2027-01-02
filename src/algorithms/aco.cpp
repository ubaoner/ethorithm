#include "ethorithm/algorithms/aco.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "detail/ant_walk.hpp"
#include "detail/tour_search.hpp"

namespace ethorithm {

namespace {
constexpr double AUTOMATIC = 0.0;  // initial_pheromone; no trail can start at 0
constexpr double SMALLEST_START = 0.001;
// Evaporation stops here, so that no trail dies out. With an automatic start it is a share of that start.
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
      {"initial_pheromone", ParamType::Real, AUTOMATIC, 10.0, AUTOMATIC,
       "Pheromone level on every edge before the first iteration, from 0.001 to 10. 0: automatic, ant_count / length "
       "of a nearest-neighbour tour, so that the unit of the map does not matter."},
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
  double start = params.real("initial_pheromone");
  if (start != AUTOMATIC && start < SMALLEST_START)
    throw std::invalid_argument("initial_pheromone: must be from 0.001 to 10, or 0 for automatic");
  initialize_ants(params);
  evaporation_ = params.real("evaporation");
  deposit_ = params.real("deposit");
  min_pheromone_ = MIN_PHEROMONE;
  if (start == AUTOMATIC) {
    // This tour only sets the scale of the trails: it is neither an evaluation nor best().
    const auto& p = problem();
    const double length = p.tour_length(detail::nearest_neighbour(detail::costs_of(p), 0));
    // A length that overflows says nothing about the scale.
    start = std::isfinite(length) ? static_cast<double>(ants_) / std::max(length, detail::MIN_COST) : 1.0;
    min_pheromone_ = MIN_PHEROMONE * start;
  }
  pheromone_.assign(n_ * n_, start);
}

void Aco::do_step() {
  announce("construct_tours");
  construct_tours();
  if (explain()) {
    for (std::size_t a = 0; a < ants_; ++a) explain_deposit_[a] = deposit_ / std::max(lengths_[a], detail::MIN_COST);
  }

  announce("evaporate");
  for (double& t : pheromone_) t = std::max((1.0 - evaporation_) * t, min_pheromone_);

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
