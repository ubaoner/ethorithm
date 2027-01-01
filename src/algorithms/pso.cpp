#include "ethorithm/algorithms/pso.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include "detail/table_size.hpp"

namespace ethorithm {

namespace {

// Whether a particle's velocity could become NaN: one pull overflows, and the other one too, the other way. The two best
// positions then lie on either side of it, so its distances to them add up to at most the range. Everything here is in
// units of the largest double.
bool pulls_can_cancel(double range, double momentum, double cognitive, double social) {
  const double width = range / std::numeric_limits<double>::max();
  // The momentum can overflow on its own, and then any one pull the other way is enough.
  if (momentum * width >= 1.0) return std::max(cognitive, social) * width >= 1.0;
  // The distance from which a pull of this strength reaches `room`.
  const auto reach = [](double room, double strength) {
    return strength > 0.0 ? room / strength : std::numeric_limits<double>::infinity();
  };
  return reach(1.0 - momentum * width, cognitive) + reach(1.0, social) <= width;
}

}  // namespace

ParamSchema Pso::schema() const {
  return {
      {"population_size", ParamType::Integer, 2, 1000, 30, "Number of particles in the swarm."},
      {"inertia", ParamType::Real, 0.0, 1.2, 0.7,
       "How much of its previous velocity each particle keeps."},
      {"cognitive", ParamType::Real, 0.0, 4.0, 1.5,
       "How strongly each particle is pulled toward its own best position."},
      {"social", ParamType::Real, 0.0, 4.0, 1.5,
       "How strongly each particle is pulled toward the swarm's best position."},
      {"max_velocity_fraction", ParamType::Real, 0.01, 1.0, 0.2,
       "Speed limit per dimension as a fraction of that dimension's range."},
  };
}

std::vector<std::string_view> Pso::phases() const {
  return {"velocity_update", "position_update", "evaluate", "update_bests"};
}

void Pso::require_initialized() const {
  if (!initialized()) throw std::logic_error("Pso: not initialized");
}

Population Pso::population() const {
  require_initialized();
  Population pop;
  pop.dimensions = dims_;
  pop.positions = positions_;
  pop.fitness = fitness_;
  pop.roles.assign(count_, 0);
  pop.role_names = {"particle"};
  pop.channels.push_back({"velocity", ChannelScope::Agent, dims_, velocities_});
  pop.channels.push_back({"personal_best", ChannelScope::Agent, dims_, personal_best_});
  if (explain()) {
    pop.channels.push_back({"explain_momentum", ChannelScope::Agent, dims_, explain_momentum_});
    pop.channels.push_back({"explain_cognitive", ChannelScope::Agent, dims_, explain_cognitive_});
    pop.channels.push_back({"explain_social", ChannelScope::Agent, dims_, explain_social_});
    pop.channels.push_back({"explain_clamped", ChannelScope::Agent, dims_, explain_clamped_});
  }
  return pop;
}

void Pso::reset_explain_storage() {
  if (explain()) {
    explain_momentum_.assign(count_ * dims_, 0.0);
    explain_cognitive_.assign(count_ * dims_, 0.0);
    explain_social_.assign(count_ * dims_, 0.0);
    explain_clamped_.assign(count_ * dims_, 0.0);
  } else {
    for (auto* v : {&explain_momentum_, &explain_cognitive_, &explain_social_, &explain_clamped_}) {
      std::vector<double>().swap(*v);
    }
  }
}

void Pso::on_explain_changed() { reset_explain_storage(); }

Solution Pso::best() const {
  require_initialized();
  return global_best_;
}

void Pso::do_initialize(const ResolvedParams& params) {
  const auto& p = problem();
  count_ = params.integer("population_size");
  inertia_ = params.real("inertia");
  cognitive_ = params.real("cognitive");
  social_ = params.real("social");
  const double vfrac = params.real("max_velocity_fraction");
  dims_ = p.dimensions();
  detail::check_table("population_size * dimensions", {count_, dims_}, detail::MAX_COORDINATES);
  for (std::size_t d = 0; d < dims_; ++d) {
    if (pulls_can_cancel(p.upper()[d] - p.lower()[d], inertia_ * vfrac, cognitive_, social_))
      throw std::invalid_argument("bounds: the range of dimension " + std::to_string(d) +
                                  " is too wide for this inertia, cognitive and social, their pulls could overflow");
  }

  max_velocity_.assign(dims_, 0.0);
  for (std::size_t d = 0; d < dims_; ++d) {
    max_velocity_[d] = vfrac * (p.upper()[d] - p.lower()[d]);
  }

  positions_.assign(count_ * dims_, 0.0);
  velocities_.assign(count_ * dims_, 0.0);
  fitness_.assign(count_, 0.0);
  for (std::size_t i = 0; i < count_; ++i) {
    for (std::size_t d = 0; d < dims_; ++d) {
      const double range = p.upper()[d] - p.lower()[d];
      positions_[i * dims_ + d] = rng().uniform(p.lower()[d], p.upper()[d]);
      const double v0 = std::min(0.1 * range, max_velocity_[d]);
      velocities_[i * dims_ + d] = rng().uniform(-v0, v0);
    }
  }

  // Until a finite value is found, the swarm is pulled towards this position, so it must be one inside the bounds.
  global_best_ = Solution{{positions_.begin(), positions_.begin() + static_cast<std::ptrdiff_t>(dims_)},
                          std::numeric_limits<double>::infinity()};
  std::vector<double> x(dims_);
  for (std::size_t i = 0; i < count_; ++i) {
    for (std::size_t d = 0; d < dims_; ++d) x[d] = positions_[i * dims_ + d];
    fitness_[i] = p.evaluate(x);
    if (fitness_[i] < global_best_.fitness) {
      global_best_.fitness = fitness_[i];
      global_best_.position = x;
    }
  }
  count_evaluations(count_);
  personal_best_ = positions_;
  personal_best_fitness_ = fitness_;
  // No number compares below NaN, so a particle that starts on one would never get a personal best.
  for (double& f : personal_best_fitness_) {
    if (std::isnan(f)) f = std::numeric_limits<double>::infinity();
  }
  reset_explain_storage();
}

void Pso::do_step() {
  const auto& p = problem();

  announce("velocity_update");
  for (std::size_t i = 0; i < count_; ++i) {
    for (std::size_t d = 0; d < dims_; ++d) {
      const std::size_t k = i * dims_ + d;
      const double r1 = rng().uniform();
      const double r2 = rng().uniform();
      const double momentum = inertia_ * velocities_[k];
      const double cognitive = cognitive_ * r1 * (personal_best_[k] - positions_[k]);
      const double social = social_ * r2 * (global_best_.position[d] - positions_[k]);
      double v = momentum + cognitive + social;
      bool clamped = false;
      if (v > max_velocity_[d]) {
        v = max_velocity_[d];
        clamped = true;
      }
      if (v < -max_velocity_[d]) {
        v = -max_velocity_[d];
        clamped = true;
      }
      velocities_[k] = v;
      if (explain()) {
        explain_momentum_[k] = momentum;
        explain_cognitive_[k] = cognitive;
        explain_social_[k] = social;
        explain_clamped_[k] = clamped ? 1.0 : 0.0;
      }
    }
  }

  announce("position_update");
  for (std::size_t i = 0; i < count_; ++i) {
    for (std::size_t d = 0; d < dims_; ++d) {
      const std::size_t k = i * dims_ + d;
      double x = positions_[k] + velocities_[k];
      if (x < p.lower()[d]) {
        x = p.lower()[d];
        velocities_[k] = 0.0;
      } else if (x > p.upper()[d]) {
        x = p.upper()[d];
        velocities_[k] = 0.0;
      }
      positions_[k] = x;
    }
  }

  announce("evaluate");
  std::vector<double> x(dims_);
  for (std::size_t i = 0; i < count_; ++i) {
    for (std::size_t d = 0; d < dims_; ++d) x[d] = positions_[i * dims_ + d];
    fitness_[i] = p.evaluate(x);
  }
  count_evaluations(count_);

  announce("update_bests");
  for (std::size_t i = 0; i < count_; ++i) {
    if (fitness_[i] < personal_best_fitness_[i]) {
      personal_best_fitness_[i] = fitness_[i];
      for (std::size_t d = 0; d < dims_; ++d) {
        personal_best_[i * dims_ + d] = positions_[i * dims_ + d];
      }
    }
    if (fitness_[i] < global_best_.fitness) {
      global_best_.fitness = fitness_[i];
      global_best_.position.assign(
          positions_.begin() + static_cast<std::ptrdiff_t>(i * dims_),
          positions_.begin() + static_cast<std::ptrdiff_t>((i + 1) * dims_));
    }
  }
}

}  // namespace ethorithm
