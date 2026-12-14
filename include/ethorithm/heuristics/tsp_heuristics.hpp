#ifndef ETHORITHM_HEURISTICS_TSP_HEURISTICS_HPP
#define ETHORITHM_HEURISTICS_TSP_HEURISTICS_HPP

#include <cstddef>

#include "ethorithm/problems/graph_problem.hpp"
#include "ethorithm/rng.hpp"

namespace ethorithm {
namespace heuristics {

// Classic tour construction and improvement for symmetric tour problems (cost(i, j) == cost(j, i) within a
// relative 1e-9; every function throws std::invalid_argument otherwise). Neighbourhoods are the plain O(n^2)
// ones and every scan runs in a fixed order, so results are identical across compilers and WebAssembly.
// A move is taken only when it shortens the tour by more than 1e-9 x its length.
// Tours given to the improvers must be permutations of [0, n) (std::invalid_argument otherwise); they come
// back rotated so that stop 0 is first.

struct LocalSearchStats {
  std::size_t two_opt_moves = 0;  // segment reversals ("untangling" two crossing legs)
  std::size_t or_opt_moves = 0;   // runs of 1 to 3 stops moved elsewhere
};

// Greedy tour from `start`: always walk to the closest unvisited stop (ties: the lowest index).
// Returned starting at `start`. Throws std::out_of_range for a bad start.
Tour nearest_neighbour(const GraphProblem& p, std::size_t start = 0);

// 2-opt, first improvement, until no reversal of a stretch of the tour shortens it.
void two_opt(const GraphProblem& p, Tour& tour, LocalSearchStats* stats = nullptr);

// Or-opt, first improvement, until no run of 1, 2 or 3 consecutive stops can be moved to another place in
// the tour (either way round) to shorten it.
void or_opt(const GraphProblem& p, Tour& tour, LocalSearchStats* stats = nullptr);

// 2-opt until none is left, then one Or-opt move, and again, until neither improves: the result is
// optimal for both neighbourhoods.
void local_search(const GraphProblem& p, Tour& tour, LocalSearchStats* stats = nullptr);

// Many local searches from different starting tours; the best one is the "best known" tour.
// Restart 0 is the nearest-neighbour tour from stop 0; odd restarts are randomised nearest-neighbour tours
// (random start, then a random pick among the 3 closest unvisited stops); even restarts (from 2) are random
// permutations. Each is improved with local_search. Deterministic for a seed: run(3); run(5) equals run(8).
class MultiStart {
 public:
  MultiStart(const GraphProblem& p, Seed seed);  // std::invalid_argument for asymmetric costs

  void run(std::size_t restarts);
  std::size_t restarts() const { return restarts_; }
  const Tour& best_tour() const;  // std::logic_error before the first restart
  double best_length() const;     // +inf before the first restart

 private:
  GraphProblem problem_;
  Rng rng_;
  std::size_t restarts_ = 0;
  Tour best_;
  double best_length_;
};

}  // namespace heuristics
}  // namespace ethorithm

#endif  // ETHORITHM_HEURISTICS_TSP_HEURISTICS_HPP
