// Internal base of the ant algorithms, installed only because their classes derive from it. Not part of the
// public API: use Aco or Mmas.
#ifndef ETHORITHM_DETAIL_ANT_COLONY_HPP
#define ETHORITHM_DETAIL_ANT_COLONY_HPP

#include <cstddef>
#include <optional>
#include <vector>

#include "ethorithm/heuristics/tsp_heuristics.hpp"
#include "ethorithm/optimizer.hpp"

namespace ethorithm {
namespace detail {

// What the ant algorithms have in common: the ants, their tours and the trails they follow. How trails start
// and change, and which ants lay them, is up to the derived class.
class AntColony : public GraphOptimizer {
 protected:
  AntColony() = default;
  // Protected for the same reason as Optimizer's: this is a base of Aco and Mmas.
  AntColony(const AntColony&) = default;
  AntColony(AntColony&&) = default;
  AntColony& operator=(const AntColony&) = default;
  AntColony& operator=(AntColony&&) = default;

  // Reads ant_count, alpha, beta, local_search and neighbour_count, and resets everything below except
  // pheromone_, which the derived class must fill. Throws std::invalid_argument for local_search 1 with
  // asymmetric costs.
  void initialize_ants(const ResolvedParams& params);

  // Every ant walks a tour, polished if asked for, and best_ is updated.
  void construct_tours();

  // The ants with the channels "tour" and "pheromone".
  Population ants_population() const;

  // Appends the explain channels all ant algorithms share. Call only while explain is on.
  void add_explain_channels(Population& pop) const;

  void on_explain_changed() override;

  std::size_t ants_ = 0;
  std::size_t n_ = 0;
  bool symmetric_ = true;  // symmetric costs: each leg's deposit goes on both directions
  std::vector<double> pheromone_;   // n * n
  std::vector<std::size_t> tours_;  // ants * n
  std::vector<double> lengths_;     // ants
  Solution best_{{}, 0.0};
  std::vector<double> explain_deposit_;  // ants, filled by the derived class; empty while explain is off

 private:
  double alpha_ = 0.0;
  std::vector<double> distance_weights_;  // n * n, (1 / cost)^beta
  bool polish_ = false;  // local_search param: 2-opt + Or-opt on each ant's tour before its length counts
  std::optional<heuristics::NeighbourLists> near_;  // neighbour_count param: set when the polish uses lists
  std::vector<std::size_t> starts_;  // ants
  // Explain storage; empty while explain is off.
  std::vector<double> explain_choices_;    // ants * (n-1) * n
  std::vector<double> explain_raw_tours_;  // ants * n, the walk before local search
};

}  // namespace detail
}  // namespace ethorithm

#endif  // ETHORITHM_DETAIL_ANT_COLONY_HPP
