#include "ethorithm/algorithms/aco.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "detail/tour_search.hpp"

namespace ethorithm {

namespace {
constexpr double MIN_COST = 1e-9;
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
  if (explain()) {
    pop.channels.push_back({"explain_choices", ChannelScope::Agent, (n_ - 1) * n_, explain_choices_});
    pop.channels.push_back({"explain_deposit", ChannelScope::Agent, 1, explain_deposit_});
    pop.channels.push_back({"explain_raw_tours", ChannelScope::Agent, n_, explain_raw_tours_});
  }
  return pop;
}

void Aco::reset_explain_storage() {
  if (explain()) {
    explain_choices_.assign(ants_ * (n_ - 1) * n_, 0.0);
    explain_deposit_.assign(ants_, 0.0);
    explain_raw_tours_.assign(ants_ * n_, 0.0);
  } else {
    std::vector<double>().swap(explain_choices_);
    std::vector<double>().swap(explain_deposit_);
    std::vector<double>().swap(explain_raw_tours_);
  }
}

void Aco::on_explain_changed() { reset_explain_storage(); }

Solution Aco::best() const {
  require_initialized();
  return best_;
}

void Aco::do_initialize(const ResolvedParams& params) {
  const auto& p = problem();
  ants_ = params.integer("ant_count");
  alpha_ = params.real("alpha");
  beta_ = params.real("beta");
  evaporation_ = params.real("evaporation");
  deposit_ = params.real("deposit");
  polish_ = params.integer("local_search") == 1;
  symmetric_ = p.is_symmetric();
  if (polish_ && !symmetric_)
    throw std::invalid_argument("local_search: the 2-opt polish needs symmetric costs");
  n_ = p.size();
  pheromone_.assign(n_ * n_, params.real("initial_pheromone"));
  tours_.assign(ants_ * n_, 0);
  starts_.assign(ants_, 0);
  lengths_.assign(ants_, std::numeric_limits<double>::infinity());
  best_ = Solution{{}, std::numeric_limits<double>::infinity()};
  reset_explain_storage();
}

Tour Aco::build_tour(std::size_t start, double* choices) {
  const auto& p = problem();
  Tour tour;
  tour.reserve(n_);
  std::vector<bool> visited(n_, false);
  std::vector<std::size_t> candidates;
  std::vector<double> cumulative;
  tour.push_back(start);
  visited[start] = true;
  while (tour.size() < n_) {
    const std::size_t i = tour.back();
    candidates.clear();
    cumulative.clear();
    double total = 0.0;
    for (std::size_t j = 0; j < n_; ++j) {
      if (visited[j]) continue;
      const double eta = 1.0 / std::max(p.cost(i, j), MIN_COST);
      const double w = std::pow(pheromone_[i * n_ + j], alpha_) * std::pow(eta, beta_);
      candidates.push_back(j);
      total += w;
      cumulative.push_back(total);
    }
    std::size_t chosen = candidates.size() - 1;
    const bool weighted = total > 0.0 && std::isfinite(total);
    if (choices) {
      // Row for this decision: widths of the cumulative intervals, i.e. the exact intervals the roulette uses.
      double* row = choices + (tour.size() - 1) * n_;
      std::fill(row, row + n_, 0.0);
      for (std::size_t k = 0; k < candidates.size(); ++k) {
        const double w = cumulative[k] - (k == 0 ? 0.0 : cumulative[k - 1]);
        row[candidates[k]] = weighted ? w / total : 1.0 / static_cast<double>(candidates.size());
      }
    }
    if (weighted) {
      const double r = rng().uniform() * total;
      for (std::size_t k = 0; k < candidates.size(); ++k) {
        if (r < cumulative[k]) {
          chosen = k;
          break;
        }
      }
    } else {
      chosen = rng().uniform_index(candidates.size());
    }
    const std::size_t next = candidates[chosen];
    tour.push_back(next);
    visited[next] = true;
  }
  return tour;
}

void Aco::do_step() {
  const auto& p = problem();

  announce("construct_tours");
  for (std::size_t a = 0; a < ants_; ++a) {
    const std::size_t start = rng().uniform_index(n_);
    double* choices = explain() ? &explain_choices_[a * (n_ - 1) * n_] : nullptr;
    Tour tour = build_tour(start, choices);
    // explain_choices describes this walk, not the polished tour published below.
    if (explain())
      std::copy(tour.begin(), tour.end(), explain_raw_tours_.begin() + static_cast<std::ptrdiff_t>(a * n_));
    if (polish_) detail::local_search(detail::costs_of(p), tour);  // keeps `start` first
    starts_[a] = start;
    std::copy(tour.begin(), tour.end(), tours_.begin() + static_cast<std::ptrdiff_t>(a * n_));
    lengths_[a] = p.tour_length(tour);
    count_evaluations();
    if (explain()) explain_deposit_[a] = deposit_ / std::max(lengths_[a], MIN_COST);
    if (lengths_[a] < best_.fitness) {
      best_.fitness = lengths_[a];
      best_.position.assign(tour.begin(), tour.end());
    }
  }

  announce("evaporate");
  for (double& t : pheromone_) t = std::max((1.0 - evaporation_) * t, MIN_PHEROMONE);

  announce("deposit");
  for (std::size_t a = 0; a < ants_; ++a) {
    const double amount = deposit_ / std::max(lengths_[a], MIN_COST);
    for (std::size_t k = 0; k < n_; ++k) {
      const std::size_t i = tours_[a * n_ + k];
      const std::size_t j = tours_[a * n_ + (k + 1) % n_];
      pheromone_[i * n_ + j] += amount;
      if (symmetric_) pheromone_[j * n_ + i] += amount;
    }
  }
}

}  // namespace ethorithm
