#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "ethorithm/exact/tsp_exact.hpp"
#include "ethorithm/heuristics/tsp_heuristics.hpp"
#include "ethorithm/problems/tsp.hpp"
#include "ethorithm/rng.hpp"

using namespace ethorithm;
using namespace ethorithm::heuristics;

namespace {

Tour random_tour(std::size_t n, Rng& rng) {
  Tour t(n);
  std::iota(t.begin(), t.end(), std::size_t{0});
  for (std::size_t i = n - 1; i > 0; --i) std::swap(t[i], t[rng.uniform_index(i + 1)]);
  return t;
}

bool is_permutation_starting_at_zero(const Tour& t, std::size_t n) {
  if (t.size() != n || t.empty() || t[0] != 0) return false;
  std::vector<bool> seen(n, false);
  for (std::size_t c : t) {
    if (c >= n || seen[c]) return false;
    seen[c] = true;
  }
  return true;
}

// Brute force over the full 2-opt and Or-opt neighbourhoods: the best gain any single move offers.
double best_single_move_gain(const GraphProblem& p, const Tour& t) {
  const std::size_t n = t.size();
  const double base = p.tour_length(t);
  double best = 0.0;
  for (std::size_t i = 0; i + 1 < n; ++i)
    for (std::size_t j = i + 1; j < n; ++j) {
      Tour u = t;
      std::reverse(u.begin() + static_cast<long>(i), u.begin() + static_cast<long>(j) + 1);
      best = std::max(best, base - p.tour_length(u));
    }
  for (std::size_t len = 1; len <= 3; ++len)
    for (std::size_t i = 0; i + len <= n; ++i) {
      Tour seg(t.begin() + static_cast<long>(i), t.begin() + static_cast<long>(i + len));
      Tour rest(t.begin(), t.begin() + static_cast<long>(i));
      rest.insert(rest.end(), t.begin() + static_cast<long>(i + len), t.end());
      for (int rev = 0; rev < 2; ++rev) {
        Tour s = seg;
        if (rev) std::reverse(s.begin(), s.end());
        for (std::size_t k = 0; k <= rest.size(); ++k) {
          Tour u(rest.begin(), rest.begin() + static_cast<long>(k));
          u.insert(u.end(), s.begin(), s.end());
          u.insert(u.end(), rest.begin() + static_cast<long>(k), rest.end());
          best = std::max(best, base - p.tour_length(u));
        }
      }
    }
  return best;
}

}  // namespace

TEST(Heuristics, NearestNeighbourKnownOrder) {
  // Points on a line at 0, 1, 3, 7, 15: from 0 the nearest is always the next to the right.
  const GraphProblem p = GraphProblem::from_points("line", {{0, 0}, {15, 0}, {3, 0}, {1, 0}, {7, 0}});
  EXPECT_EQ(nearest_neighbour(p, 0), (Tour{0, 3, 2, 4, 1}));
  EXPECT_EQ(nearest_neighbour(p, 4), (Tour{4, 2, 3, 0, 1}));
  EXPECT_THROW(nearest_neighbour(p, 5), std::out_of_range);
}

TEST(Heuristics, TwoOptUncrossesSquare) {
  const GraphProblem p = GraphProblem::from_points("square", {{0, 0}, {1, 0}, {1, 1}, {0, 1}});
  Tour t{0, 2, 1, 3};  // crossing diagonals
  LocalSearchStats stats;
  two_opt(p, t, &stats);
  EXPECT_DOUBLE_EQ(p.tour_length(t), 4.0);
  EXPECT_EQ(stats.two_opt_moves, 1u);
  EXPECT_TRUE(is_permutation_starting_at_zero(t, 4));
}

TEST(Heuristics, OrOptMovesSingleton) {
  // A stop visited out of place on a line: moving it alone fixes the tour; no 2-opt move does better first.
  const GraphProblem p = GraphProblem::from_points(
      "line", {{0, 0}, {1, 0}, {2, 0}, {3, 0}, {4, 0}, {5, 0}, {2.5, 3}});
  Tour t{0, 6, 1, 2, 3, 4, 5};
  LocalSearchStats stats;
  or_opt(p, t, &stats);
  EXPECT_GE(stats.or_opt_moves, 1u);
  EXPECT_EQ(stats.two_opt_moves, 0u);
  EXPECT_LT(p.tour_length(t), p.tour_length(Tour{0, 6, 1, 2, 3, 4, 5}));
  EXPECT_TRUE(is_permutation_starting_at_zero(t, 7));
}

TEST(Heuristics, LocalSearchNeverWorse) {
  Rng rng(11);
  for (Seed s = 1; s <= 20; ++s) {
    const GraphProblem p = tsp::random(50, s);
    Tour t = random_tour(50, rng);
    const double before = p.tour_length(t);
    local_search(p, t);
    EXPECT_LE(p.tour_length(t), before);
    EXPECT_TRUE(is_permutation_starting_at_zero(t, 50));
  }
}

TEST(Heuristics, LocalSearchIsTwoOptAndOrOptOptimal) {
  Rng rng(5);
  for (Seed s = 1; s <= 5; ++s) {
    const GraphProblem p = tsp::random(25, s + 40);
    Tour t = random_tour(25, rng);
    local_search(p, t);
    EXPECT_LE(best_single_move_gain(p, t), 1e-9 * p.tour_length(t)) << "seed " << s;
  }
}

TEST(Heuristics, MultiStartDeterministic) {
  const GraphProblem p = tsp::random(40, 3);
  MultiStart a(p, 7);
  a.run(3);
  a.run(5);
  MultiStart b(p, 7);
  b.run(8);
  EXPECT_EQ(a.restarts(), 8u);
  EXPECT_EQ(a.best_tour(), b.best_tour());
  EXPECT_EQ(a.best_length(), b.best_length());
  EXPECT_TRUE(is_permutation_starting_at_zero(a.best_tour(), 40));
  EXPECT_DOUBLE_EQ(p.tour_length(a.best_tour()), a.best_length());
}

TEST(Heuristics, MultiStartNeverWorseThanPolishedNN) {
  for (Seed s = 1; s <= 10; ++s) {
    const GraphProblem p = tsp::random(60, s);
    Tour nn = nearest_neighbour(p, 0);
    local_search(p, nn);
    MultiStart ms(p, 1);
    ms.run(1);
    EXPECT_EQ(ms.best_length(), p.tour_length(nn));  // restart 0 is exactly NN + local search
    ms.run(15);
    EXPECT_LE(ms.best_length(), p.tour_length(nn));
  }
  MultiStart empty(tsp::random(10, 1), 1);
  EXPECT_THROW(empty.best_tour(), std::logic_error);
  EXPECT_TRUE(std::isinf(empty.best_length()));
}

TEST(Heuristics, MatchesExactOnSmall) {
  int equal = 0;
  for (Seed s = 1; s <= 10; ++s) {
    const GraphProblem p = tsp::random(12, s + 100);
    const double opt = exact::solve_tsp(p).length;
    MultiStart ms(p, s);
    ms.run(8);
    EXPECT_GE(ms.best_length(), opt - 1e-9);
    if (std::fabs(ms.best_length() - opt) <= 1e-9 * opt) ++equal;
  }
  EXPECT_GE(equal, 9);
}

TEST(Heuristics, RejectsAsymmetric) {
  std::vector<double> cost{0, 1, 2, 5, 0, 1, 2, 1, 0};
  const GraphProblem p("asym", {{0, 0}, {1, 0}, {0, 1}}, cost);
  EXPECT_THROW(nearest_neighbour(p, 0), std::invalid_argument);
  Tour t{0, 1, 2};
  EXPECT_THROW(two_opt(p, t), std::invalid_argument);
  EXPECT_THROW(or_opt(p, t), std::invalid_argument);
  EXPECT_THROW(local_search(p, t), std::invalid_argument);
  EXPECT_THROW(MultiStart(p, 1), std::invalid_argument);
}

TEST(Heuristics, RejectsBadTour) {
  const GraphProblem p = tsp::random(6, 1);
  Tour short_tour{0, 1, 2};
  EXPECT_THROW(local_search(p, short_tour), std::invalid_argument);
  Tour repeated{0, 1, 2, 3, 4, 4};
  EXPECT_THROW(local_search(p, repeated), std::invalid_argument);
}

TEST(Heuristics, ToursComeBackRotatedToStopZero) {
  const GraphProblem p = tsp::random(20, 9);
  Tour t{5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 0, 1, 2, 3, 4};
  local_search(p, t);
  EXPECT_TRUE(is_permutation_starting_at_zero(t, 20));
}

TEST(Heuristics, MultiStartHasATourEvenWhenEveryLengthOverflows) {
  const GraphProblem p("huge", std::vector<Point2>(5, Point2{0, 0}), std::vector<double>(25, 1e308));
  MultiStart ms(p, 1);
  ms.run(3);
  EXPECT_TRUE(is_permutation_starting_at_zero(ms.best_tour(), 5));
  EXPECT_EQ(ms.best_length(), std::numeric_limits<double>::infinity());
}
