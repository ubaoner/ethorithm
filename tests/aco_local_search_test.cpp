#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "ethorithm/algorithms/aco.hpp"
#include "ethorithm/heuristics/tsp_heuristics.hpp"
#include "ethorithm/problems/tsp.hpp"

using namespace ethorithm;

namespace {
struct Golden {
  std::size_t n;
  Seed seed;
  double best;
  std::uint64_t tour_hash;
};

// Captured from ethorithm v0.3.0 (before the local_search param existed): tsp::random(n, 7), 300 iterations, default
// params of that time, when every trail started at 1. FNV-1a over the best tour's stop indices.
const Golden GOLDEN[] = {
    {15, 1, 34.36431727293963, 9713449788228040808ull},
    {15, 2, 34.36431727293963, 9713449788228040808ull},
    {15, 3, 34.36431727293963, 16839710702719175858ull},
    {15, 4, 34.36431727293963, 9553754056391391768ull},
    {15, 5, 34.36431727293963, 9553754056391391768ull},
    {15, 6, 34.36431727293963, 16839710702719175858ull},
    {15, 7, 34.36431727293963, 9553754056391391768ull},
    {15, 8, 34.36431727293963, 16839710702719175858ull},
    {15, 9, 34.36431727293963, 9713449788228040808ull},
    {15, 10, 34.36431727293963, 9713449788228040808ull},
    {50, 1, 53.524734448402093, 3589881173923289192ull},
    {50, 2, 53.495433353107657, 16573271255327987260ull},
    {50, 3, 53.299031025744213, 18086379264684254028ull},
    {50, 4, 53.551287512896486, 11256859040646861790ull},
    {50, 5, 53.563804095182881, 14316105100941265710ull},
    {50, 6, 53.426978813346707, 16878227995641004204ull},
    {50, 7, 53.426978813346693, 9882241430442395506ull},
    {50, 8, 53.551287512896494, 5418346993255274234ull},
    {50, 9, 53.299031025744213, 9979766495823867928ull},
    {50, 10, 53.517963067806051, 15731165669170193796ull},
    {15, 1, 34.36431727293963, 9713449788228040808ull},
    {15, 2, 34.36431727293963, 9713449788228040808ull},
    {15, 3, 34.36431727293963, 16839710702719175858ull},
    {15, 4, 34.36431727293963, 9553754056391391768ull},
    {15, 5, 34.36431727293963, 9553754056391391768ull},
    {15, 6, 34.36431727293963, 16839710702719175858ull},
    {15, 7, 34.36431727293963, 9553754056391391768ull},
    {15, 8, 34.36431727293963, 16839710702719175858ull},
    {15, 9, 34.36431727293963, 9713449788228040808ull},
    {15, 10, 34.36431727293963, 9713449788228040808ull},
    {50, 1, 53.524734448402093, 3589881173923289192ull},
    {50, 2, 53.495433353107657, 16573271255327987260ull},
    {50, 3, 53.299031025744213, 18086379264684254028ull},
    {50, 4, 53.551287512896486, 11256859040646861790ull},
    {50, 5, 53.563804095182881, 14316105100941265710ull},
    {50, 6, 53.426978813346707, 16878227995641004204ull},
    {50, 7, 53.426978813346693, 9882241430442395506ull},
    {50, 8, 53.551287512896494, 5418346993255274234ull},
    {50, 9, 53.299031025744213, 9979766495823867928ull},
    {50, 10, 53.517963067806051, 15731165669170193796ull},
};

// The same runs with today's default params.
const Golden DEFAULT_GOLDEN[] = {
    {15, 1, 34.36431727293963, 16839710702719175858ull},
    {15, 2, 34.36431727293963, 9553754056391391768ull},
    {50, 1, 53.299031025744213, 18086379264684254028ull},
    {50, 2, 53.409082657556347, 2133836123696140034ull},
    {50, 3, 53.381433276917946, 6779626356759859652ull},
};

// The tour itself is pinned on Linux only. Other platforms' maths libraries may round a last digit
// differently, which can lead to another tour of the same length.
#if defined(__linux__)
constexpr bool PINS_TOUR = true;
#else
constexpr bool PINS_TOUR = false;
#endif

std::uint64_t tour_hash(const std::vector<double>& tour) {
  std::uint64_t h = 1469598103934665603ull;
  for (double v : tour) {
    h ^= static_cast<std::uint64_t>(v);
    h *= 1099511628211ull;
  }
  return h;
}
}  // namespace

void expect_golden(const Golden& g, const Params& params) {
  Aco aco;
  aco.initialize(tsp::random(g.n, 7), params, g.seed);
  for (int r = 0; r < 300; ++r) aco.step();
  EXPECT_EQ(aco.best().fitness, g.best) << "n=" << g.n << " seed=" << g.seed;
  const std::uint64_t hash = tour_hash(aco.best().position);
  EXPECT_TRUE(!PINS_TOUR || hash == g.tour_hash)
      << "n=" << g.n << " seed=" << g.seed << " hash=" << hash << " expected=" << g.tour_hash;
}

TEST(AcoLocalSearch, LocalSearchOffIsBitIdentical) {
  const Params old = Params().set("initial_pheromone", 1);
  for (const Golden& g : GOLDEN) {
    expect_golden(g, old);
    // Seed 1 also runs with local_search set to 0 explicitly.
    if (g.seed == 1) expect_golden(g, Params(old).set("local_search", 0));
  }
}

TEST(AcoLocalSearch, DefaultResultsArePinned) {
  for (const Golden& g : DEFAULT_GOLDEN) expect_golden(g, {});
}

TEST(AcoLocalSearch, LocalSearchOnNeverWorseRoundBest) {
  const GraphProblem p = tsp::random(40, 3);
  for (Seed s = 1; s <= 5; ++s) {
    Aco plain;
    Aco polished;
    Params on;
    on.set("local_search", 1);
    plain.initialize(p, Params{}, s);
    polished.initialize(p, on, s);
    // Same seed: the first round builds the same raw tours; polishing can only shorten each of them.
    plain.step();
    polished.step();
    const auto a = plain.population().fitness;
    const auto b = polished.population().fitness;
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t k = 0; k < a.size(); ++k) EXPECT_LE(b[k], a[k] + 1e-9);
    EXPECT_LE(*std::min_element(b.begin(), b.end()), *std::min_element(a.begin(), a.end()));
    // Every polished tour is a local optimum and keeps its ant's start first.
    const auto pop = polished.population();
    const auto& tours = pop.channels[0].data;
    for (std::size_t k = 0; k < a.size(); ++k) {
      Tour t(tours.begin() + static_cast<long>(k * 40), tours.begin() + static_cast<long>((k + 1) * 40));
      EXPECT_DOUBLE_EQ(pop.positions[k * 2], p.points()[t[0]].x);
      const double before = p.tour_length(t);
      heuristics::local_search(p, t);
      EXPECT_NEAR(p.tour_length(t), before, 1e-9 * before);
    }
  }
}

TEST(AcoLocalSearch, CatalogListsParam) {
  Aco aco;
  const auto schema = aco.schema();
  const auto it = std::find_if(schema.begin(), schema.end(), [](const ParamSpec& s) { return s.name == "local_search"; });
  ASSERT_NE(it, schema.end());
  EXPECT_EQ(it->type, ParamType::Integer);
  EXPECT_EQ(it->min, 0);
  EXPECT_EQ(it->max, 1);
  EXPECT_EQ(it->default_value, 0);
}

TEST(AcoLocalSearch, PolishNeedsSymmetricCosts) {
  const GraphProblem asym("asym", {{0, 0}, {1, 0}, {0, 1}}, {0, 1, 2, 5, 0, 1, 2, 1, 0});
  Aco aco;
  Params on;
  on.set("local_search", 1);
  EXPECT_THROW(aco.initialize(asym, on, 1), std::invalid_argument);
  EXPECT_NO_THROW(aco.initialize(asym, Params{}, 1));
}
