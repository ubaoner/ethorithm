#include "ethorithm/optimizer.hpp"

#include <stdexcept>

namespace ethorithm {

void OptimizerBase::step() {
  if (!initialized_) throw std::logic_error("optimizer: step() called before initialize()");
  do_step();
  ++iteration_;
  if (observer_) observer_->on_iteration_end(*this);
}

void OptimizerBase::set_explain(bool on) {
  if (explain_ == on) return;
  explain_ = on;
  if (initialized_) on_explain_changed();
}

void OptimizerBase::announce(std::string_view phase) {
  if (observer_) observer_->on_phase(phase, *this);
}

Rng& OptimizerBase::rng() {
  if (!rng_) throw std::logic_error("optimizer: rng() called before initialize()");
  return *rng_;
}

void OptimizerBase::begin_initialize(Seed seed) {
  rng_.emplace(seed);
  iteration_ = 0;
  evaluations_ = 0;
  initialized_ = true;
}

void OptimizerBase::abort_initialize() {
  initialized_ = false;
  iteration_ = 0;
  evaluations_ = 0;
  rng_.reset();
}

template class Optimizer<ContinuousProblem>;
template class Optimizer<GraphProblem>;

}  // namespace ethorithm
