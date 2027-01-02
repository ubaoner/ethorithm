#ifndef ETHORITHM_DETAIL_CHECKPOINT_HPP
#define ETHORITHM_DETAIL_CHECKPOINT_HPP

#include <functional>

namespace ethorithm {
namespace detail {

// Internal, not part of the public API: lets a caller such as the Python package do something else during a long call,
// or end it. While it exists, the exact solver and the local search call `hook` now and then on this thread. If `hook`
// throws, the exception comes out of the call, and the solver must not be run again. A BranchAndBound keeps the best
// tour it had, and done() stays false.
class AtCheckpoints {
 public:
  explicit AtCheckpoints(std::function<void()> hook);
  ~AtCheckpoints();
  AtCheckpoints(const AtCheckpoints&) = delete;
  AtCheckpoints& operator=(const AtCheckpoints&) = delete;

 private:
  std::function<void()> hook_;
  const std::function<void()>* before_;
};

// Calls the hook of this thread, if there is one.
void checkpoint();

}  // namespace detail
}  // namespace ethorithm

#endif  // ETHORITHM_DETAIL_CHECKPOINT_HPP
