#include "ethorithm/detail/ant_colony.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

#include "detail/ant_walk.hpp"
#include "detail/neighbour_search.hpp"
#include "detail/table_size.hpp"
#include "detail/tour_search.hpp"

namespace ethorithm {
namespace detail {

void AntColony::initialize_ants(const ResolvedParams& params) {
  const auto& p = problem();
  ants_ = params.integer("ant_count");
  alpha_ = params.real("alpha");
  polish_ = params.integer("local_search") == 1;
  symmetric_ = p.is_symmetric();
  if (polish_ && !symmetric_)
    throw std::invalid_argument("local_search: the 2-opt polish needs symmetric costs");
  n_ = p.size();
  distance_weights_ = distance_weights(p, params.real("beta"));
  const std::size_t neighbour_count = params.integer("neighbour_count");
  near_.reset();
  if (polish_ && neighbour_count > 0) near_.emplace(p, neighbour_count);
  tours_.assign(ants_ * n_, 0);
  starts_.assign(ants_, 0);
  lengths_.assign(ants_, std::numeric_limits<double>::infinity());
  best_ = Solution{{}, std::numeric_limits<double>::infinity()};
  AntColony::on_explain_changed();
}

void AntColony::construct_tours() {
  const auto& p = problem();
  for (std::size_t a = 0; a < ants_; ++a) {
    const std::size_t start = rng().uniform_index(n_);
    double* choices = explain() ? &explain_choices_[a * (n_ - 1) * n_] : nullptr;
    Tour tour = ant_walk(n_, pheromone_, alpha_, distance_weights_, start, rng(), choices);
    // explain_choices describes this walk, not the polished tour published below.
    if (explain())
      std::copy(tour.begin(), tour.end(), explain_raw_tours_.begin() + static_cast<std::ptrdiff_t>(a * n_));
    // Either polish keeps `start` first.
    if (near_) {
      local_search(costs_of(p), *near_, tour);
    } else if (polish_) {
      local_search(costs_of(p), tour);
    }
    starts_[a] = start;
    std::copy(tour.begin(), tour.end(), tours_.begin() + static_cast<std::ptrdiff_t>(a * n_));
    lengths_[a] = p.tour_length(tour);
    count_evaluations();
    if (lengths_[a] < best_.fitness) {
      best_.fitness = lengths_[a];
      best_.position.assign(tour.begin(), tour.end());
    }
  }
}

Population AntColony::ants_population() const {
  const auto& pts = problem().points();
  Population pop;
  pop.dimensions = 2;
  pop.positions.assign(ants_ * 2, 0.0);
  for (std::size_t a = 0; a < ants_; ++a) {
    pop.positions[a * 2] = pts[starts_[a]].x;
    pop.positions[a * 2 + 1] = pts[starts_[a]].y;
  }
  pop.fitness = lengths_;
  pop.roles.assign(ants_, 0);
  pop.role_names = {"ant"};
  std::vector<double> tour_data(tours_.begin(), tours_.end());
  pop.channels.push_back({"tour", ChannelScope::Agent, n_, std::move(tour_data)});
  pop.channels.push_back({"pheromone", ChannelScope::Global, n_ * n_, pheromone_});
  return pop;
}

void AntColony::add_explain_channels(Population& pop) const {
  pop.channels.push_back({"explain_choices", ChannelScope::Agent, (n_ - 1) * n_, explain_choices_});
  pop.channels.push_back({"explain_deposit", ChannelScope::Agent, 1, explain_deposit_});
  pop.channels.push_back({"explain_raw_tours", ChannelScope::Agent, n_, explain_raw_tours_});
}

void AntColony::on_explain_changed() {
  if (explain()) {
    check_table("explain recording, ants * (stops - 1) * stops", {ants_, n_ - 1, n_}, MAX_RECORDED_CHOICES);
    explain_choices_.assign(ants_ * (n_ - 1) * n_, 0.0);
    explain_deposit_.assign(ants_, 0.0);
    explain_raw_tours_.assign(ants_ * n_, 0.0);
  } else {
    std::vector<double>().swap(explain_choices_);
    std::vector<double>().swap(explain_deposit_);
    std::vector<double>().swap(explain_raw_tours_);
  }
}

}  // namespace detail
}  // namespace ethorithm
