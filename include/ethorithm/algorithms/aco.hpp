#ifndef ETHORITHM_ALGORITHMS_ACO_HPP
#define ETHORITHM_ALGORITHMS_ACO_HPP

#include <string_view>
#include <vector>

#include "ethorithm/detail/ant_colony.hpp"

namespace ethorithm {

// Ant Colony Optimization (Ant System) for tour problems. With the local_search param set to 1, each ant's
// tour is polished with 2-opt + Or-opt (heuristics::local_search, keeping the ant's start first) before its
// length counts and it deposits; that needs symmetric costs. With 0 (the default) nothing changes.
// neighbour_count above 0 makes that polish faster with heuristics::NeighbourLists of that length, which must be
// well above the size of the largest group of stops close together.
class Aco final : public detail::AntColony {
 public:
  std::string_view id() const override { return "aco"; }
  std::string_view name() const override { return "Ant Colony Optimization"; }
  ParamSchema schema() const override;
  std::vector<std::string_view> phases() const override;
  Population population() const override;
  Solution best() const override;

 protected:
  void do_initialize(const ResolvedParams& params) override;
  void do_step() override;

 private:
  void require_initialized() const;

  double evaporation_ = 0.0;
  double deposit_ = 0.0;
};

}  // namespace ethorithm

#endif  // ETHORITHM_ALGORITHMS_ACO_HPP
