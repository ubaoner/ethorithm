#include "ethorithm/algorithms/mmas.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "detail/ant_walk.hpp"
#include "detail/neighbour_search.hpp"
#include "detail/tour_search.hpp"

namespace ethorithm {

ParamSchema Mmas::schema() const {
  return {
      {"ant_count", ParamType::Integer, 1, 500, 20, "Number of ants that build a tour each iteration."},
      {"alpha", ParamType::Real, 0.0, 5.0, 1.0,
       "How strongly ants follow existing pheromone trails."},
      {"beta", ParamType::Real, 0.0, 10.0, 5.0,
       "How strongly ants prefer shorter edges."},
      {"evaporation", ParamType::Real, 0.01, 1.0, 0.1,
       "Fraction of pheromone that evaporates from every edge each iteration."},
      {"global_best_every", ParamType::Integer, 1, 1000, 5,
       "Every this many iterations the best tour so far lays the trail, otherwise the iteration's best ant."},
      {"local_search", ParamType::Integer, 0, 1, 0,
       "1: polish each ant's tour with 2-opt + Or-opt before the best one deposits."},
      {"neighbour_count", ParamType::Integer, 0, 50, 0,
       "With local_search 1, polish faster by only joining stops to this many of their nearest. Must be well above the "
       "size of the largest group of stops close together. 0: try every move."},
  };
}

std::vector<std::string_view> Mmas::phases() const {
  return {"construct_tours", "evaporate", "deposit", "clamp"};
}

void Mmas::require_initialized() const {
  if (!initialized()) throw std::logic_error("Mmas: not initialized");
}

Population Mmas::population() const {
  require_initialized();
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
  pop.channels.push_back({"trail_limits", ChannelScope::Global, 2, {tau_min_, tau_max_}});
  if (explain()) {
    pop.channels.push_back({"explain_choices", ChannelScope::Agent, (n_ - 1) * n_, explain_choices_});
    pop.channels.push_back({"explain_deposit", ChannelScope::Agent, 1, explain_deposit_});
    pop.channels.push_back({"explain_raw_tours", ChannelScope::Agent, n_, explain_raw_tours_});
    pop.channels.push_back({"explain_deposit_source", ChannelScope::Global, 1, explain_deposit_source_});
  }
  return pop;
}

void Mmas::reset_explain_storage() {
  if (explain()) {
    explain_choices_.assign(ants_ * (n_ - 1) * n_, 0.0);
    explain_deposit_.assign(ants_, 0.0);
    explain_raw_tours_.assign(ants_ * n_, 0.0);
    explain_deposit_source_.assign(1, 0.0);
  } else {
    std::vector<double>().swap(explain_choices_);
    std::vector<double>().swap(explain_deposit_);
    std::vector<double>().swap(explain_raw_tours_);
    std::vector<double>().swap(explain_deposit_source_);
  }
}

void Mmas::on_explain_changed() { reset_explain_storage(); }

Solution Mmas::best() const {
  require_initialized();
  return best_;
}

void Mmas::update_limits(double length) {
  // A leg reinforced by the best tour every round converges to 1 / (evaporation * length). The lower limit is
  // Stuetzle and Hoos': once converged, and leaving distances aside, an ant rebuilds the best tour with
  // probability of about 0.05.
  tau_max_ = 1.0 / (evaporation_ * std::max(length, detail::MIN_COST));
  const double n = static_cast<double>(n_);
  const double r = std::pow(0.05, 1.0 / n);
  tau_min_ = std::min(tau_max_, tau_max_ * (1.0 - r) / ((n / 2.0 - 1.0) * r));
}

void Mmas::do_initialize(const ResolvedParams& params) {
  const auto& p = problem();
  ants_ = params.integer("ant_count");
  alpha_ = params.real("alpha");
  evaporation_ = params.real("evaporation");
  global_best_every_ = params.integer("global_best_every");
  polish_ = params.integer("local_search") == 1;
  symmetric_ = p.is_symmetric();
  if (polish_ && !symmetric_)
    throw std::invalid_argument("local_search: the 2-opt polish needs symmetric costs");
  n_ = p.size();
  distance_weights_ = detail::distance_weights(p, params.real("beta"));
  const std::size_t neighbour_count = params.integer("neighbour_count");
  near_.reset();
  if (polish_ && neighbour_count > 0) near_.emplace(p, neighbour_count);
  // This tour only sets the scale of the trails: it is neither an evaluation nor best().
  update_limits(p.tour_length(detail::nearest_neighbour(detail::costs_of(p), 0)));
  pheromone_.assign(n_ * n_, tau_max_);
  tours_.assign(ants_ * n_, 0);
  starts_.assign(ants_, 0);
  lengths_.assign(ants_, std::numeric_limits<double>::infinity());
  best_ = Solution{{}, std::numeric_limits<double>::infinity()};
  reset_explain_storage();
}

void Mmas::do_step() {
  const auto& p = problem();

  announce("construct_tours");
  for (std::size_t a = 0; a < ants_; ++a) {
    const std::size_t start = rng().uniform_index(n_);
    double* choices = explain() ? &explain_choices_[a * (n_ - 1) * n_] : nullptr;
    Tour tour = detail::ant_walk(n_, pheromone_, alpha_, distance_weights_, start, rng(), choices);
    // explain_choices describes this walk, not the polished tour published below.
    if (explain())
      std::copy(tour.begin(), tour.end(), explain_raw_tours_.begin() + static_cast<std::ptrdiff_t>(a * n_));
    // Either polish keeps `start` first.
    if (near_) {
      detail::local_search(detail::costs_of(p), *near_, tour);
    } else if (polish_) {
      detail::local_search(detail::costs_of(p), tour);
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

  // Choose this round's depositor before the next announce, so observers see it from `evaporate` on.
  // iteration() counts finished rounds, so this round's 1-based number is one more. When every length so far
  // overflowed to infinity there is no best tour, and the round's first ant lays an amount of 0.
  const bool from_best = (iteration() + 1) % global_best_every_ == 0 && !best_.position.empty();
  const auto ant = static_cast<std::size_t>(std::min_element(lengths_.begin(), lengths_.end()) - lengths_.begin());
  Tour trail;
  if (from_best) {
    for (double stop : best_.position) trail.push_back(static_cast<std::size_t>(stop));
  } else {
    const auto first = tours_.begin() + static_cast<std::ptrdiff_t>(ant * n_);
    trail.assign(first, first + static_cast<std::ptrdiff_t>(n_));
  }
  const double amount = 1.0 / std::max(from_best ? best_.fitness : lengths_[ant], detail::MIN_COST);
  if (explain()) {
    std::fill(explain_deposit_.begin(), explain_deposit_.end(), 0.0);
    if (!from_best) explain_deposit_[ant] = amount;
    explain_deposit_source_[0] = from_best ? 1.0 : 0.0;
  }

  announce("evaporate");
  for (double& t : pheromone_) t *= 1.0 - evaporation_;  // the clamp below keeps every trail alive

  announce("deposit");
  for (std::size_t k = 0; k < n_; ++k) {
    const std::size_t i = trail[k];
    const std::size_t j = trail[(k + 1) % n_];
    pheromone_[i * n_ + j] += amount;
    if (symmetric_) pheromone_[j * n_ + i] += amount;
  }

  announce("clamp");
  update_limits(best_.fitness);
  for (double& t : pheromone_) t = std::clamp(t, tau_min_, tau_max_);
}

}  // namespace ethorithm
