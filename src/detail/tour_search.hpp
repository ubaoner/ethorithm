// Internal helpers shared by the tour heuristics, the Held-Karp bound, branch-and-bound and the ACO polish.
// Not installed and not part of the public API. Costs must be symmetric; callers check.
#ifndef ETHORITHM_DETAIL_TOUR_SEARCH_HPP
#define ETHORITHM_DETAIL_TOUR_SEARCH_HPP

#include <cstddef>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "ethorithm/problems/graph_problem.hpp"

namespace ethorithm {
namespace detail {

// A read-only view of an n*n row-major cost matrix.
struct Costs {
  std::size_t n;
  const double* c;
  double operator()(std::size_t i, std::size_t j) const { return c[i * n + j]; }
};

inline Costs costs_of(const GraphProblem& p) { return {p.size(), p.costs().data()}; }

double tour_length(Costs m, const Tour& t);

// Throws std::invalid_argument unless t is a permutation of [0, n).
void check_permutation(std::size_t n, const Tour& t);

// Rotates t in place so that `first` leads.
void rotate_to(Tour& t, std::size_t first);

Tour nearest_neighbour(Costs m, std::size_t start);

enum class Move { None, TwoOpt, OrOpt };

// One first-improvement move: a 2-opt reversal if one shortens the tour (scanning from position `cursor`,
// cyclically, and leaving `cursor` at the move found), else an Or-opt move, else None. The stop at
// position 0 stays at position 0.
Move improve_once(Costs m, Tour& t, std::size_t& cursor);
bool two_opt_move(Costs m, Tour& t, std::size_t& cursor);
bool or_opt_move(Costs m, Tour& t);

// improve_once until None; returns the number of moves.
std::size_t local_search(Costs m, Tour& t, std::size_t* two_opt_moves = nullptr,
                         std::size_t* or_opt_moves = nullptr);

// ---- Held-Karp 1-trees ----

// Edge fixings for a subproblem: fix[i * n + j] == fix[j * n + i] is 0 (free), 1 (forced) or -1 (excluded).
using Fixings = std::vector<signed char>;

struct OneTree {
  double cost = std::numeric_limits<double>::infinity();  // with penalties, minus 2 * sum(pi)
  std::vector<int> degree;
  std::vector<std::pair<std::size_t, std::size_t>> edges;  // n edges; node 0's two edges last
};

// Minimum 1-tree under weights cost(i, j) + pi[i] + pi[j] containing every forced edge and no excluded one
// (fix may be null). cost is +inf when the fixings leave no 1-tree.
OneTree one_tree(Costs m, const std::vector<double>& pi, const Fixings* fix);

struct AscentResult {
  double bound = -std::numeric_limits<double>::infinity();  // best 1-tree cost seen (a valid lower bound)
  std::size_t iterations = 0;
  bool tour = false;  // the best 1-tree is a tour (all degrees 2), hence optimal under the fixings
  OneTree tree;       // the 1-tree at the best penalties
};

// The longest tour, and the dearest leg, that ascend() works with: beyond it, sums could overflow.
constexpr double MAX_TREE_COST = 1e300;

// Subgradient ascent on the penalties pi (warm start: pi as given; on return pi holds the best penalties).
// Stops after `iterations`, when a tour appears, when the bound reaches `upper` (minus a 1e-9 relative
// tolerance) or when the step size dies. bound is +inf when the fixings are infeasible. Never lets the penalties grow so
// large that rounding could lift the bound above a tour. Needs legs of at most MAX_TREE_COST; see cap_costs().
// cheapest: cheapest_leg(m).
AscentResult ascend(Costs m, std::vector<double>& pi, const Fixings* fix, double upper, std::size_t iterations,
                    double initial_step, double cheapest);

// The cost of the cheapest leg that costs anything, 0 if none does.
double cheapest_leg(Costs m);

// The costs with every leg above MAX_TREE_COST at MAX_TREE_COST; empty if there is no such leg. A bound for these costs
// is one for the real costs too. And the shortest tour is the same, unless every tour is longer than MAX_TREE_COST.
std::vector<double> cap_costs(Costs m);

[[noreturn]] void refuse_tree_cost(const std::string& who);

// Throws std::invalid_argument, starting with `who`, when even the cheapest 1-tree costs more than MAX_TREE_COST.
void check_tree_cost(Costs m, const std::string& who);

// The tour formed by a 1-tree whose degrees are all 2, starting at 0.
Tour tour_from_tree(std::size_t n, const OneTree& tree);

}  // namespace detail
}  // namespace ethorithm

#endif  // ETHORITHM_DETAIL_TOUR_SEARCH_HPP
