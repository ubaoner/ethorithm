#ifndef ETHORITHM_EXACT_BRANCH_AND_BOUND_HPP
#define ETHORITHM_EXACT_BRANCH_AND_BOUND_HPP

#include <cstddef>
#include <vector>

#include "ethorithm/problems/graph_problem.hpp"

namespace ethorithm {
namespace exact {

// Exact tours for symmetric problems beyond Held-Karp's reach: depth-first branch-and-bound on Held-Karp
// 1-tree bounds. Branching follows Volgenant and Jonker (at a stop of degree > 2 in the 1-tree: drop one of
// its tree legs; or keep it and drop a second; or keep both); penalties are warm-started from the parent and
// legs that cannot be in a tour shorter than the best known are removed at the root (reduced costs).
// Incremental: run() expands at most max_nodes search nodes and returns, so the caller sets the time budget.
// The search proves the best tour optimal when done() turns true. Deterministic.
class BranchAndBound {
 public:
  // upper_bound_tour: any tour (a permutation of [0, n)), ideally a good one. Throws std::invalid_argument
  // for asymmetric costs, a bad tour, or costs so large that even the cheapest 1-tree is above 1e300. Copies the costs.
  BranchAndBound(const GraphProblem& p, Tour upper_bound_tour);

  // Throws std::invalid_argument when the search ends and every tour is longer than 1e300; done() stays false.
  void run(std::size_t max_nodes);
  bool done() const { return done_; }       // search finished: best_tour() is proven optimal
  const Tour& best_tour() const { return best_; }  // starts at 0
  double best_length() const { return best_length_; }
  // Global lower bound: no tour is shorter. 0 before the first run() (costs are never negative). Never falls
  // while running; equals best_length() when done.
  double lower_bound() const;
  std::size_t nodes() const { return nodes_; }  // search nodes expanded so far

 private:
  struct Fix {
    std::size_t a;
    std::size_t b;
    signed char state;  // 1 forced, -1 excluded
  };
  struct Node {
    std::vector<Fix> fixes;
    std::vector<double> pi;
    double bound;  // valid lower bound for every tour in this node (inherited from the parent)
  };

  void root();
  void expand(Node node);
  bool apply(const std::vector<Fix>& fixes, std::vector<signed char>& fix) const;  // false: infeasible
  void offer(Tour t);
  double length(const Tour& t) const;

  std::size_t n_;
  std::vector<double> cost_;       // no leg above 1e300, so that sums cannot overflow
  std::vector<double> real_cost_;  // as given; empty if they are the same
  double cheapest_leg_;
  std::vector<signed char> base_;  // permanent exclusions found at the root (and the diagonal)
  std::vector<Node> stack_;
  Tour best_;
  double best_length_;
  double root_bound_;
  std::size_t nodes_ = 0;
  bool started_ = false;
  bool done_ = false;
};

}  // namespace exact
}  // namespace ethorithm

#endif  // ETHORITHM_EXACT_BRANCH_AND_BOUND_HPP
