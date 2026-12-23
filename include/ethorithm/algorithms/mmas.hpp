#ifndef ETHORITHM_ALGORITHMS_MMAS_HPP
#define ETHORITHM_ALGORITHMS_MMAS_HPP

#include <cstddef>
#include <optional>
#include <string_view>
#include <vector>

#include "ethorithm/heuristics/tsp_heuristics.hpp"
#include "ethorithm/optimizer.hpp"

namespace ethorithm {

// MAX-MIN Ant System for tour problems. The ants walk as in Aco, but only one tour lays trail each round: the
// round's best, or the best so far in every global_best_every-th round. Every trail is then clamped into
// [min, max], so no leg dominates or dies out; population() carries these as the global channel "trail_limits".
// During a round "trail_limits" still holds the previous round's limits until the `clamp` phase has run.
// With four stops or fewer the two limits meet, so all trails stay equal and only distance guides the ants.
//
// Explain channels are Aco's, with "explain_deposit" 0 for every ant that does not lay trail (all of them when
// the best tour so far does), plus the global "explain_deposit_source": 0 for the round's best, 1 for the best
// so far. local_search and neighbour_count work as in Aco; the polish needs symmetric costs.
class Mmas : public GraphOptimizer {
 public:
  std::string_view id() const override { return "mmas"; }
  std::string_view name() const override { return "MAX-MIN Ant System"; }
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
  // Sets tau_min_ and tau_max_ from the length of a good tour.
  void update_limits(double length);

  std::size_t ants_ = 0;
  std::size_t n_ = 0;
  double alpha_ = 0.0;
  double evaporation_ = 0.0;
  std::size_t global_best_every_ = 1;
  bool polish_ = false;  // local_search param: 2-opt + Or-opt on each ant's tour before its length counts
  std::optional<heuristics::NeighbourLists> near_;  // neighbour_count param: set when the polish uses lists
  bool symmetric_ = true;  // symmetric costs: each leg's deposit goes on both directions
  double tau_min_ = 0.0;
  double tau_max_ = 0.0;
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
  std::vector<double> explain_deposit_source_;  // 1
};

}  // namespace ethorithm

#endif  // ETHORITHM_ALGORITHMS_MMAS_HPP
