#include "ethorithm/detail/checkpoint.hpp"

#include <utility>

namespace ethorithm {
namespace detail {

namespace {
thread_local const std::function<void()>* current = nullptr;
}  // namespace

AtCheckpoints::AtCheckpoints(std::function<void()> hook) : hook_(std::move(hook)), before_(current) {
  current = &hook_;
}

AtCheckpoints::~AtCheckpoints() { current = before_; }

void checkpoint() {
  if (current) (*current)();
}

}  // namespace detail
}  // namespace ethorithm
