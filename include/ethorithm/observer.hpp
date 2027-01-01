#ifndef ETHORITHM_OBSERVER_HPP
#define ETHORITHM_OBSERVER_HPP

#include <string_view>

namespace ethorithm {

class OptimizerBase;

// Receives synchronous callbacks from an optimizer. Callbacks may query the
// optimizer (population(), best(), iteration(), ...) but must not step or
// re-initialize it: that throws std::logic_error.
//
// Timing (N = optimizer.iteration() before the step):
//  - on_phase is called at the START of a phase: population() shows the state
//    before that phase's work. During the phases of step N+1, iteration()
//    returns N.
//  - on_iteration_end is called after the iteration counter is incremented, so
//    iteration() returns N+1.
//  - Neither callback is invoked from initialize().
class Observer {
 public:
  virtual ~Observer() = default;
  virtual void on_phase(std::string_view /*phase*/, const OptimizerBase& /*optimizer*/) {}
  virtual void on_iteration_end(const OptimizerBase& /*optimizer*/) {}
};

}  // namespace ethorithm

#endif  // ETHORITHM_OBSERVER_HPP
