#ifndef ETHORITHM_OPTIMIZER_HPP
#define ETHORITHM_OPTIMIZER_HPP

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "ethorithm/observer.hpp"
#include "ethorithm/params.hpp"
#include "ethorithm/population.hpp"
#include "ethorithm/problems/binary_problem.hpp"
#include "ethorithm/problems/continuous_problem.hpp"
#include "ethorithm/problems/graph_problem.hpp"
#include "ethorithm/rng.hpp"

namespace ethorithm {

// Problem-agnostic optimizer interface.
class OptimizerBase {
 public:
  virtual ~OptimizerBase() = default;

  virtual std::string_view id() const = 0;
  virtual std::string_view name() const = 0;
  virtual ParamSchema schema() const = 0;
  virtual std::vector<std::string_view> phases() const = 0;  // in execution order
  virtual Population population() const = 0;                 // throws logic_error before initialize
  virtual Solution best() const = 0;                         // throws logic_error before initialize

  // Throws std::logic_error if not initialized. Runs one iteration, then
  // increments iteration() and notifies the observer.
  void step();

  std::size_t iteration() const { return iteration_; }
  std::size_t evaluations() const { return evaluations_; }
  bool initialized() const { return initialized_; }

  // nullptr detaches. Not owned; must outlive its attachment.
  void set_observer(Observer* observer) { observer_ = observer; }

  // Opt-in explain recording: when on, population() carries extra channels
  // named "explain_*". Off by default; turning it on never changes the random
  // sequence or results. May be called before or after initialize. If it throws
  // (out of memory), recording is off and the run can go on.
  void set_explain(bool on);
  bool explain() const { return explain_; }

 protected:
  OptimizerBase() = default;
  OptimizerBase(const OptimizerBase&) = default;
  OptimizerBase& operator=(const OptimizerBase&) = default;

  void announce(std::string_view phase);  // no-op without observer
  void count_evaluations(std::size_t n = 1) { evaluations_ += n; }
  void restore_evaluations(std::size_t n) { evaluations_ = n; }  // undoes the count of a generation that failed
  void end_iteration();  // increments iteration() and notifies the observer; step() calls it after do_step()
  Rng& rng();                              // throws logic_error before initialize
  void begin_initialize(Seed seed);        // resets iteration, evaluations, rng; marks initialized
  void abort_initialize();                 // back to not-initialized: resets counters, drops rng
  virtual void do_step() = 0;
  // Called by set_explain when the flag changes; derived classes allocate
  // (zero-filled) or release their explain storage if already initialized. If
  // allocating throws, it is called once more with explain() false, to release.
  virtual void on_explain_changed() {}

 private:
  Observer* observer_ = nullptr;
  std::optional<Rng> rng_;
  std::size_t iteration_ = 0;
  std::size_t evaluations_ = 0;
  bool initialized_ = false;
  bool explain_ = false;
};

template <class Problem>
class Optimizer : public OptimizerBase {
 public:
  // Resolves params against schema() (throws std::invalid_argument before any
  // state changes), copies problem, calls begin_initialize(seed), then
  // do_initialize. Re-callable at any time. If do_initialize (or the problem
  // copy) throws, the optimizer is left not initialized and the exception is
  // rethrown, so it can never step on half-built state.
  void initialize(const Problem& problem, const Params& params, Seed seed) {
    ResolvedParams resolved = resolve(schema(), params);
    try {
      problem_ = problem;
      begin_initialize(seed);
      do_initialize(resolved);
    } catch (...) {
      abort_initialize();
      problem_.reset();
      throw;
    }
  }

  // Throws std::logic_error before initialize.
  const Problem& problem() const {
    if (!problem_) throw std::logic_error("optimizer: problem() called before initialize()");
    return *problem_;
  }

 protected:
  Optimizer() = default;
  // Protected, so that assigning through a base reference cannot copy only the base's part of an optimizer.
  Optimizer(const Optimizer&) = default;
  Optimizer(Optimizer&&) = default;
  Optimizer& operator=(const Optimizer&) = default;
  Optimizer& operator=(Optimizer&&) = default;

  virtual void do_initialize(const ResolvedParams& params) = 0;

 private:
  std::optional<Problem> problem_;
};

extern template class Optimizer<ContinuousProblem>;
extern template class Optimizer<GraphProblem>;
extern template class Optimizer<BinaryProblem>;

using ContinuousOptimizer = Optimizer<ContinuousProblem>;
using GraphOptimizer = Optimizer<GraphProblem>;
using BinaryOptimizer = Optimizer<BinaryProblem>;

}  // namespace ethorithm

#endif  // ETHORITHM_OPTIMIZER_HPP
