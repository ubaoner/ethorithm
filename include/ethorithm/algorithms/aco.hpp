#ifndef ETHORITHM_ALGORITHMS_ACO_HPP
#define ETHORITHM_ALGORITHMS_ACO_HPP

#include <cstddef>
#include <optional>
#include <string_view>
#include <vector>

#include "ethorithm/heuristics/tsp_heuristics.hpp"
#include "ethorithm/optimizer.hpp"

namespace ethorithm {

// Ant Colony Optimization (Ant System) for tour problems. With the local_search param set to 1, each ant's
// tour is polished with 2-opt + Or-opt (heuristics::local_search, keeping the ant's start first) before its
// length counts and it deposits; that needs symmetric costs. With 0 (the default) nothing changes.
// neighbour_count above 0 makes that polish faster with heuristics::NeighbourLists of that length, which must be
// well above the size of the largest group of stops close together.
class Aco : public GraphOptimizer {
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
  void on_explain_changed() override;

 private:
  void require_initialized() const;
  void reset_explain_storage();

  std::size_t ants_ = 0;
  std::size_t n_ = 0;
  double alpha_ = 0.0;
  double evaporation_ = 0.0;
  double deposit_ = 0.0;
  bool polish_ = false;  // local_search param: 2-opt + Or-opt on each ant's tour before it deposits
  std::optional<heuristics::NeighbourLists> near_;  // neighbour_count param: set when the polish uses lists
  bool symmetric_ = true;  // symmetric costs: each leg's deposit goes on both directions
  std::vector<double> distance_weights_;  // n * n, (1 / cost)^beta; set by do_initialize
  std::vector<double> pheromone_;   // n * n
  std::vector<std::size_t> tours_;  // ants * n
  std::vector<std::size_t> starts_; // ants
  std::vector<double> lengths_;     // ants
  Solution best_{{}, 0.0};
  // Explain storage; empty while explain is off.
  std::vector<double> explain_choices_;  // ants * (n-1) * n
  std::vector<double> explain_deposit_;  // ants
  std::vector<double> explain_raw_tours_;  // ants * n, the walk before local search
};

}  // namespace ethorithm

#endif  // ETHORITHM_ALGORITHMS_ACO_HPP
