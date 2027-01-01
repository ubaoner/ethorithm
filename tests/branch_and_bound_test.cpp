#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "ethorithm/exact/branch_and_bound.hpp"
#include "ethorithm/exact/tsp_exact.hpp"
#include "ethorithm/heuristics/tsp_heuristics.hpp"
#include "ethorithm/problems/tsp.hpp"
#include "support/fixtures.hpp"

using namespace ethorithm;

namespace {
Tour identity(std::size_t n) {
  Tour t(n);
  std::iota(t.begin(), t.end(), std::size_t{0});
  return t;
}

Tour polished_nn(const GraphProblem& p) {
  Tour t = heuristics::nearest_neighbour(p, 0);
  heuristics::local_search(p, t);
  return t;
}
}  // namespace

TEST(BranchAndBound, MatchesHeldKarp) {
  for (Seed s = 1; s <= 40; ++s) {
    const std::size_t n = 8 + (s % 11);  // 8..18
    const GraphProblem p = tsp::random(n, s + 500);
    exact::BranchAndBound bnb(p, identity(n));  // a poor starting tour on purpose
    bnb.run(1000000);
    ASSERT_TRUE(bnb.done()) << "seed " << s;
    const double opt = exact::solve_tsp(p).length;
    EXPECT_NEAR(bnb.best_length(), opt, 1e-9 * opt) << "seed " << s;
    EXPECT_NEAR(p.tour_length(bnb.best_tour()), bnb.best_length(), 1e-9 * opt);
    EXPECT_EQ(bnb.best_tour()[0], 0u);
    EXPECT_EQ(bnb.lower_bound(), bnb.best_length());
  }
}

TEST(BranchAndBound, MatchesProvenBerlin) {
  struct Case {
    const char* file;
    double optimum;  // proven with the HiGHS MIP solver (tests/data/README.md)
  };
  for (const Case& c : {Case{"berlin_random_60_1060.txt", 36854.9}, Case{"berlin_random_60_7060.txt", 38934.8}}) {
    const GraphProblem p = ethorithm_test::load_matrix_fixture(c.file);
    heuristics::MultiStart ms(p, 1);
    ms.run(16);
    exact::BranchAndBound bnb(p, ms.best_tour());
    bnb.run(200000);
    ASSERT_TRUE(bnb.done()) << c.file << " after " << bnb.nodes() << " nodes";
    EXPECT_NEAR(bnb.best_length(), c.optimum, 1e-6) << c.file;
    EXPECT_NEAR(p.tour_length(bnb.best_tour()), c.optimum, 1e-6) << c.file;
  }
}

TEST(BranchAndBound, ScaleInvariant) {
  const double scale = 1e13;
  for (Seed s = 1; s <= 20; ++s) {
    const std::size_t n = 12 + (s % 9);  // 12..20
    const GraphProblem p = tsp::random(n, s + 700);
    std::vector<double> scaled = p.costs();
    for (double& c : scaled) c *= scale;
    const GraphProblem q("scaled", p.points(), scaled);
    exact::BranchAndBound a(p, identity(n));
    exact::BranchAndBound b(q, identity(n));
    a.run(1000000);
    b.run(1000000);
    ASSERT_TRUE(a.done()) << "seed " << s;
    ASSERT_TRUE(b.done()) << "seed " << s;
    EXPECT_EQ(a.best_tour(), b.best_tour()) << "seed " << s;
    EXPECT_NEAR(b.best_length() / scale, a.best_length(), 1e-9 * a.best_length()) << "seed " << s;
  }
}

TEST(BranchAndBound, IncrementalEqualsOneShot) {
  const GraphProblem p = tsp::random(30, 77);
  exact::BranchAndBound once(p, polished_nn(p));
  once.run(1000000);
  exact::BranchAndBound steps(p, polished_nn(p));
  while (!steps.done()) steps.run(3);
  EXPECT_EQ(once.best_tour(), steps.best_tour());
  EXPECT_EQ(once.best_length(), steps.best_length());
  EXPECT_EQ(once.nodes(), steps.nodes());
}

TEST(BranchAndBound, LowerBoundMonotone) {
  const GraphProblem p = tsp::random(40, 21);
  exact::BranchAndBound bnb(p, identity(40));
  double last = -INFINITY;
  for (int k = 0; k < 2000 && !bnb.done(); ++k) {
    bnb.run(1);
    EXPECT_GE(bnb.lower_bound(), last);
    EXPECT_LE(bnb.lower_bound(), bnb.best_length());
    last = bnb.lower_bound();
  }
}

TEST(BranchAndBound, LowerBoundIsValidBeforeRunning) {
  const GraphProblem p = tsp::random(30, 7);
  exact::BranchAndBound bnb(p, heuristics::nearest_neighbour(p, 0));
  double last = bnb.lower_bound();
  EXPECT_EQ(last, 0.0);  // nothing is proven yet; costs are never negative
  std::vector<double> bounds{last};
  for (int k = 0; k < 100000 && !bnb.done(); ++k) {
    bnb.run(1);
    EXPECT_GE(bnb.lower_bound(), last) << "after " << bnb.nodes() << " nodes";
    last = bnb.lower_bound();
    bounds.push_back(last);
  }
  ASSERT_TRUE(bnb.done());
  // A bound is only valid if it stays at or below the optimum, known once the search is done.
  for (double b : bounds) EXPECT_LE(b, bnb.best_length() * (1 + 1e-9));
  EXPECT_EQ(bnb.lower_bound(), bnb.best_length());
}

TEST(BranchAndBound, RespectsNodeBudget) {
  const GraphProblem p = tsp::random(60, 13);
  exact::BranchAndBound bnb(p, identity(60));
  EXPECT_EQ(bnb.nodes(), 0u);
  bnb.run(5);
  EXPECT_LE(bnb.nodes(), 5u);
  const std::size_t before = bnb.nodes();
  bnb.run(7);
  EXPECT_LE(bnb.nodes(), before + 7);
  bnb.run(0);
  EXPECT_LE(bnb.nodes(), before + 7);
}

TEST(BranchAndBound, RejectsBadInput) {
  const GraphProblem asym("asym", {{0, 0}, {1, 0}, {0, 1}}, {0, 1, 2, 5, 0, 1, 2, 1, 0});
  EXPECT_THROW(exact::BranchAndBound(asym, identity(3)), std::invalid_argument);
  const GraphProblem p = tsp::random(6, 1);
  EXPECT_THROW(exact::BranchAndBound(p, Tour{0, 1, 2}), std::invalid_argument);
  EXPECT_THROW(exact::BranchAndBound(p, Tour{0, 1, 2, 3, 4, 4}), std::invalid_argument);
}

// Informational: how many random 60-stop instances are proven within 5 s (ETHORITHM_PERF_TESTS=1).
TEST(BranchAndBound, ProofRateAt60) {
  if (std::getenv("ETHORITHM_PERF_TESTS") == nullptr) GTEST_SKIP() << "set ETHORITHM_PERF_TESTS=1";
  int proven = 0;
  const int runs = 10;
  for (Seed s = 1; s <= runs; ++s) {
    const GraphProblem p = tsp::random(60, s + 900);
    heuristics::MultiStart ms(p, 1);
    ms.run(16);
    exact::BranchAndBound bnb(p, ms.best_tour());
    const auto t0 = std::chrono::steady_clock::now();
    while (!bnb.done() && std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 5.0)
      bnb.run(50);
    proven += bnb.done();
    std::cout << "seed " << s << ": " << (bnb.done() ? "proven" : "open") << " after " << bnb.nodes() << " nodes\n";
  }
  std::cout << proven << "/" << runs << " proven within 5 s\n";
}

// "There is no road here", written as a huge cost, on a leg of the tour the search starts from.
TEST(BranchAndBound, ProvesTheRealOptimumDespiteForbiddenLegs) {
  Rng rng(5);
  for (int round = 0; round < 400; ++round) {
    const std::size_t n = 4 + rng.uniform_index(8);
    const double price = std::pow(10.0, 6.0 + static_cast<double>(rng.uniform_index(303)));
    SCOPED_TRACE(testing::Message() << "round " << round << " stops " << n << " price " << price);
    const GraphProblem base = tsp::random(n, static_cast<Seed>(round));
    std::vector<double> cost = base.costs();
    for (std::size_t k = 1 + rng.uniform_index(3); k > 0; --k) {
      const std::size_t i = rng.uniform_index(n);
      const std::size_t j = (i + 1) % n;
      cost[i * n + j] = cost[j * n + i] = price;
    }
    const GraphProblem p("forbidden legs", base.points(), cost);
    const double opt = exact::solve_tsp(p).length;
    exact::BranchAndBound bnb(p, identity(n));
    if (opt > 1e300) {  // two forbidden legs at one of four stops: no tour avoids both
      EXPECT_THROW(bnb.run(100000), std::invalid_argument);
      continue;
    }
    bnb.run(100000);
    ASSERT_TRUE(bnb.done());
    ASSERT_LE(bnb.best_length(), opt * (1 + 1e-8));
    ASSERT_GE(bnb.best_length(), opt * (1 - 1e-8));
  }
}

TEST(BranchAndBound, FindsTheTourThatAvoidsAnEnormousLeg) {
  // The only leg that costs anything is between stops 2 and 3. Sums with it overflowed, and a tour over it was "proven".
  std::vector<double> cost(25, 0.0);
  cost[2 * 5 + 3] = cost[3 * 5 + 2] = 1e308;
  const GraphProblem p("one wall", tsp::circle(5).points(), cost);
  exact::BranchAndBound bnb(p, identity(5));
  EXPECT_EQ(bnb.best_length(), 1e308);
  bnb.run(1000);
  ASSERT_TRUE(bnb.done());
  EXPECT_EQ(bnb.best_length(), 0.0);
  EXPECT_EQ(bnb.lower_bound(), 0.0);
}

TEST(BranchAndBound, NeverProvesATourLongerThanItCanSearchFor) {
  // Stop 3 is only reached over enormous legs, but a 1-tree can leave one of them out.
  std::vector<double> cost(16, 1.0);
  for (std::size_t i = 0; i < 4; ++i) cost[i * 5] = 0.0;
  for (std::size_t i : {1, 2}) cost[i * 4 + 3] = cost[3 * 4 + i] = 1e308;
  const GraphProblem p("far away", tsp::circle(4).points(), cost);
  exact::BranchAndBound bnb(p, identity(4));
  EXPECT_THROW(bnb.run(1000), std::invalid_argument);
  EXPECT_FALSE(bnb.done());
  EXPECT_LE(bnb.lower_bound(), 1e308);
  EXPECT_THROW(bnb.run(1000), std::invalid_argument);
}

TEST(BranchAndBound, RefusesCostsWhoseSumOverflows) {
  const GraphProblem p("huge", {{0, 0}, {1, 0}, {1, 1}, {0, 1}}, std::vector<double>(16, 1e308));
  EXPECT_THROW(exact::BranchAndBound(p, identity(4)), std::invalid_argument);
}
