#ifndef ETHORITHM_ALGORITHMS_NEAREST_UNTANGLE_HPP
#define ETHORITHM_ALGORITHMS_NEAREST_UNTANGLE_HPP

#include <cstddef>
#include <string_view>
#include <vector>

#include "ethorithm/optimizer.hpp"

namespace ethorithm {

// The classic baseline as an optimizer you can step: initialize builds the nearest-neighbour tour (from the
// `start` stop), and every iteration applies up to `moves_per_iteration` improving local-search moves (a
// 2-opt reversal when one exists, else an Or-opt move), until none is left. Its final tour equals
// heuristics::local_search(p, heuristics::nearest_neighbour(p, start)). One walker; no randomness.
// Needs symmetric costs (std::invalid_argument at initialize otherwise).
class NearestUntangle final : public GraphOptimizer {
 public:
  std::string_view id() const override { return "nearest_untangle"; }
  std::string_view name() const override { return "Nearest Neighbour + Local Search"; }
  ParamSchema schema() const override;
  std::vector<std::string_view> phases() const override;
  Population population() const override;
  Solution best() const override;

  // True once no improving move is left (the tour is 2-opt and Or-opt optimal).
  bool converged() const { return converged_; }

 protected:
  void do_initialize(const ResolvedParams& params) override;
  void do_step() override;

 private:
  void require_initialized() const;

  std::size_t n_ = 0;
  std::size_t start_ = 0;
  std::size_t moves_per_iteration_ = 1;
  Tour tour_;
  double length_ = 0.0;
  std::size_t cursor_ = 0;
  bool converged_ = false;
};

}  // namespace ethorithm

#endif  // ETHORITHM_ALGORITHMS_NEAREST_UNTANGLE_HPP
