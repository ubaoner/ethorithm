#include "ethorithm/optimizer.hpp"

#include <stdexcept>

namespace ethorithm {

void OptimizerBase::step() {
  if (!initialized_) throw std::logic_error("optimizer: step() called before initialize()");
  const Changing changing(*this);
  do_step();
  end_iteration();
}

void OptimizerBase::end_iteration() {
  ++iteration_;
  if (observer_) observer_->on_iteration_end(*this);
}

void OptimizerBase::set_explain(bool on) {
  if (explain_ == on) return;
  explain_ = on;
  if (!initialized_) return;
  try {
    on_explain_changed();
  } catch (...) {
    // With the flag on and storage missing, the next step would write out of bounds. Off is always safe.
    explain_ = false;
    if (on) {
      try {
        on_explain_changed();  // releases what was allocated before the failure
      } catch (...) {
        // The caller gets the first error.
      }
    }
    throw;
  }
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
template class Optimizer<BinaryProblem>;

}  // namespace ethorithm
