#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ethorithm/algorithms/pso.hpp"
#include "ethorithm/problems/signal_search.hpp"
#include "ethorithm/rng.hpp"

using namespace ethorithm;

namespace {

constexpr double INF = std::numeric_limits<double>::infinity();
constexpr double NOT_A_NUMBER = std::numeric_limits<double>::quiet_NaN();

// A 4 km map whose height is a function of x and y in km.
Terrain shaped(const std::function<double(double, double)>& height, std::size_t cells = 16) {
  Terrain terrain{4.0, cells, {}};
  for (std::size_t j = 0; j <= cells; ++j) {
    for (std::size_t i = 0; i <= cells; ++i) {
      const double step = 4.0 / static_cast<double>(cells);
      terrain.heights_m.push_back(height(step * static_cast<double>(i), step * static_cast<double>(j)));
    }
  }
  return terrain;
}

Terrain flat() {
  return shaped([](double, double) { return 100.0; });
}

// A wall from south to north in the middle of the map, 200 m high at x = 2 and gone 250 m to either side.
Terrain walled() {
  return shaped([](double x, double) { return x == 2.0 ? 300.0 : 100.0; });
}

// The call throws std::invalid_argument, and the message starts with the field's name.
void expect_refused(const std::string& field, const std::function<void()>& call) {
  try {
    call();
    ADD_FAILURE() << "accepted a bad " << field;
  } catch (const std::invalid_argument& error) {
    EXPECT_EQ(std::string(error.what()).rfind(field + " ", 0), 0u) << error.what();
  }
}

double highest(const Terrain& terrain) {
  return *std::max_element(terrain.heights_m.begin(), terrain.heights_m.end());
}

// How far the ridges rise above the same hills without them.
double rise(const Terrain& with, const Terrain& without) {
  double most = 0.0;
  for (std::size_t k = 0; k < with.heights_m.size(); ++k)
    most = std::max(most, with.heights_m[k] - without.heights_m[k]);
  return most;
}

}  // namespace

// ---- Terrain ----

TEST(Terrain, HeightsAreInterpolatedBetweenTheCorners) {
  Terrain terrain = flat();
  const std::size_t row = 17;
  // The square from (0.25, 0.5) to (0.5, 0.75) km.
  terrain.heights_m[2 * row + 1] = 10.0;
  terrain.heights_m[2 * row + 2] = 20.0;
  terrain.heights_m[3 * row + 1] = 30.0;
  terrain.heights_m[3 * row + 2] = 80.0;
  EXPECT_DOUBLE_EQ(terrain_height(terrain, 0.25, 0.5), 10.0);
  EXPECT_DOUBLE_EQ(terrain_height(terrain, 0.5, 0.5), 20.0);
  EXPECT_DOUBLE_EQ(terrain_height(terrain, 0.25, 0.75), 30.0);
  EXPECT_DOUBLE_EQ(terrain_height(terrain, 0.5, 0.75), 80.0);
  EXPECT_DOUBLE_EQ(terrain_height(terrain, 0.375, 0.5), 15.0);
  EXPECT_DOUBLE_EQ(terrain_height(terrain, 0.25, 0.625), 20.0);
  EXPECT_DOUBLE_EQ(terrain_height(terrain, 0.375, 0.625), 35.0);
}

TEST(Terrain, EveryCornerAndEdgeHasItsHeight) {
  for (const double size : {0.1, 0.7, 4.0, MAX_TERRAIN_SIZE}) {
    SCOPED_TRACE(size);
    const Terrain terrain = make_terrain(3, size, 3, 48);
    for (std::size_t j = 0; j <= 48; ++j) {
      for (std::size_t i = 0; i <= 48; ++i) {
        const double x = std::min(size, size * static_cast<double>(i) / 48.0);
        const double y = std::min(size, size * static_cast<double>(j) / 48.0);
        ASSERT_NEAR(terrain_height(terrain, x, y), terrain.heights_m[j * 49 + i], 1e-9) << i << ", " << j;
      }
    }
    EXPECT_EQ(terrain_height(terrain, size, size), terrain.heights_m.back());
  }
}

TEST(MakeTerrain, RidgesStandOnGentleHills) {
  for (Seed seed = 1; seed <= 50; ++seed) {
    SCOPED_TRACE(testing::Message() << "seed " << seed);
    const Terrain open = make_terrain(seed, 4.0, 0);
    ASSERT_EQ(open.heights_m.size(), 129u * 129u);
    EXPECT_EQ(open.size_km, 4.0);
    EXPECT_EQ(open.cells, 128u);
    for (const double h : open.heights_m) ASSERT_TRUE(h >= 0.0 && h <= 30.0) << h;
    EXPECT_GT(highest(open), 10.0);

    const Terrain one = make_terrain(seed, 4.0, 1);
    EXPECT_GT(rise(one, open), 190.0);  // the grid can miss the very top
    EXPECT_LE(rise(one, open), 450.0);
    const Terrain twelve = make_terrain(seed, 4.0, MAX_RIDGES);
    for (std::size_t k = 0; k < one.heights_m.size(); ++k) {
      ASSERT_GE(one.heights_m[k], open.heights_m[k]);
      ASSERT_GE(twelve.heights_m[k], one.heights_m[k]);  // more ridges only add to the first ones
    }
    EXPECT_LE(highest(twelve), 480.0);
  }
}

// Longer than wide: of all directions, the ridge reaches at least half as far again in the longest one as in the one
// across it.
TEST(MakeTerrain, RidgesAreElongated) {
  for (Seed seed = 1; seed <= 20; ++seed) {
    SCOPED_TRACE(testing::Message() << "seed " << seed);
    const Terrain open = make_terrain(seed, 4.0, 0);
    const Terrain one = make_terrain(seed, 4.0, 1);
    // The spread of the ridge's mass along its two main axes, from its second moments.
    double mass = 0.0, mx = 0.0, my = 0.0;
    const auto each = [&](const std::function<void(double, double, double)>& use) {
      for (std::size_t k = 0; k < one.heights_m.size(); ++k)
        use(static_cast<double>(k % 129), static_cast<double>(k / 129), one.heights_m[k] - open.heights_m[k]);
    };
    each([&](double x, double y, double h) { mass += h, mx += h * x, my += h * y; });
    double xx = 0.0, yy = 0.0, xy = 0.0;
    each([&](double x, double y, double h) {
      const double dx = x - mx / mass, dy = y - my / mass;
      xx += h * dx * dx, yy += h * dy * dy, xy += h * dx * dy;
    });
    const double middle = (xx + yy) / 2.0, apart = std::hypot((xx - yy) / 2.0, xy);
    EXPECT_GT(std::sqrt((middle + apart) / (middle - apart)), 1.2);
  }
}

TEST(MakeTerrain, SameSeedSameTerrain) {
  EXPECT_EQ(make_terrain(5).heights_m, make_terrain(5, 4.0, 3, 128).heights_m);
  EXPECT_NE(make_terrain(5).heights_m, make_terrain(6).heights_m);
}

// The library promises the same bits on every platform, so this runs on all of them. The hash changes if a compiler is
// free to round a product and a sum once or twice, as it likes.
TEST(MakeTerrain, SameTerrainOnEveryPlatform) {
  const auto hash = [](const Terrain& terrain) {
    std::uint64_t h = 1469598103934665603ull;  // FNV-1a over the bits of the heights
    for (const double metres : terrain.heights_m) {
      std::uint64_t bits = 0;
      std::memcpy(&bits, &metres, sizeof bits);
      h ^= bits;
      h *= 1099511628211ull;
    }
    return h;
  };
  struct Sample { std::size_t i, j; double metres; };
  const auto check = [](const Terrain& terrain, const std::vector<Sample>& samples) {
    for (const Sample& s : samples)
      EXPECT_NEAR(terrain.heights_m[s.j * 129 + s.i], s.metres, 1e-9) << s.i << ", " << s.j;
  };
  const Terrain first = make_terrain(1);
  check(first, {{0, 0, 21.087654994765515},
                {128, 0, 20.915352496798846},
                {64, 64, 133.59702833524491},
                {40, 48, 207.34837382287634},
                {96, 20, 21.497965031238202},
                {128, 128, 12.13322707132318}});
  EXPECT_EQ(hash(first), 9828777187012819805ull);
  const Terrain second = make_terrain(2);
  check(second, {{0, 0, 3.0653733969118391},
                 {128, 0, 20.584491992667338},
                 {64, 64, 20.414621058777254},
                 {40, 48, 14.79715096831077},
                 {96, 20, 19.586731644889554},
                 {128, 128, 18.6385579806919}});
  EXPECT_EQ(hash(second), 13757389397223970005ull);
  EXPECT_EQ(hash(make_terrain(68, 0.7, MAX_RIDGES, 509)), 7385238726764066151ull);
}

TEST(MakeTerrain, CellsOnlyChangeHowFinelyItIsMeasured) {
  const Terrain coarse = make_terrain(7, 4.0, 3, 32);
  const Terrain fine = make_terrain(7, 4.0, 3, 128);
  for (std::size_t j = 0; j <= 32; ++j) {
    for (std::size_t i = 0; i <= 32; ++i)
      ASSERT_EQ(coarse.heights_m[j * 33 + i], fine.heights_m[4 * j * 129 + 4 * i]);
  }
}

TEST(MakeTerrain, SmallMapsHaveLowerRidges) {
  const Terrain full = make_terrain(2, 4.0);
  const Terrain half = make_terrain(2, 2.0);
  for (std::size_t k = 0; k < full.heights_m.size(); ++k) ASSERT_EQ(half.heights_m[k], full.heights_m[k] / 2.0);
  EXPECT_EQ(make_terrain(2, 100.0).heights_m, full.heights_m);
}

TEST(MakeTerrain, BadInputNamesTheField) {
  for (const double bad : {0.0, -4.0, 0.0999, 1.001e6, INF, -INF, NOT_A_NUMBER}) {
    SCOPED_TRACE(bad);
    expect_refused("size_km", [bad] { make_terrain(1, bad); });
  }
  expect_refused("ridges", [] { make_terrain(1, 4.0, MAX_RIDGES + 1); });
  expect_refused("ridges", [] { make_terrain(1, 4.0, SIZE_MAX); });
  for (const std::size_t bad : {std::size_t{0}, std::size_t{15}, std::size_t{513}, SIZE_MAX}) {
    expect_refused("cells", [bad] { make_terrain(1, 4.0, 3, bad); });
  }
  EXPECT_NO_THROW(make_terrain(1, MIN_TERRAIN_SIZE, 0, MIN_TERRAIN_CELLS));
  EXPECT_EQ(make_terrain(1, MAX_TERRAIN_SIZE, MAX_RIDGES, MAX_TERRAIN_CELLS).heights_m.size(), 513u * 513u);
}

// ---- The loss ----

TEST(SignalLoss, OnOpenGroundOnlyDistanceCounts) {
  const Terrain terrain = flat();
  EXPECT_EQ(signal_loss_db(terrain, 1.0, 1.0, 1.0, 1.0), 0.0);
  EXPECT_EQ(signal_loss_db(terrain, 1.0, 1.0, 1.0005, 1.0), 0.0);  // half a metre counts as one
  EXPECT_NEAR(signal_loss_db(terrain, 1.0, 1.0, 1.01, 1.0), 20.0, 1e-9);
  EXPECT_NEAR(signal_loss_db(terrain, 1.0, 1.0, 1.06, 1.08), 40.0, 1e-9);
  EXPECT_NEAR(signal_loss_db(terrain, 1.0, 1.0, 1.6, 1.8), 60.0, 1e-9);
}

TEST(SignalLoss, AnEvenSlopeBlocksNothing) {
  const Terrain slope = shaped([](double x, double y) { return 200.0 * x + 50.0 * y; });
  EXPECT_NEAR(signal_loss_db(slope, 0.1, 0.1, 3.9, 3.9), signal_loss_db(flat(), 0.1, 0.1, 3.9, 3.9), 1e-9);
}

TEST(SignalLoss, ARidgeInBetweenAddsLoss) {
  const double open = signal_loss_db(flat(), 1.0, 2.0, 3.0, 2.0);
  EXPECT_NEAR(open, 20.0 * std::log10(2000.0), 1e-9);

  // By the definition: the ground above the line at 64 evenly spaced places.
  double metres = 0.0;
  for (int k = 1; k <= 64; ++k) {
    const double x = 1.0 + 2.0 * k / 65.0;
    metres += std::max(0.0, 200.0 * (1.0 - std::fabs(x - 2.0) / 0.25) - 2.0);
  }
  const double blocked = metres * OBSTRUCTION_DB_PER_METRE;
  ASSERT_GT(blocked, 1.0);
  ASSERT_LT(blocked, MAX_OBSTRUCTION_DB);
  EXPECT_NEAR(signal_loss_db(walled(), 1.0, 2.0, 3.0, 2.0), open + blocked, 1e-9);

  // Both on the same side of the wall: nothing in between.
  EXPECT_EQ(signal_loss_db(walled(), 1.0, 1.0, 1.0, 3.0), signal_loss_db(flat(), 1.0, 1.0, 1.0, 3.0));
}

TEST(SignalLoss, ObstructionIsCapped) {
  const Terrain high = shaped([](double x, double) { return x == 2.0 ? MAX_TERRAIN_HEIGHT : 0.0; });
  EXPECT_NEAR(signal_loss_db(high, 1.0, 2.0, 3.0, 2.0),
              signal_loss_db(flat(), 1.0, 2.0, 3.0, 2.0) + MAX_OBSTRUCTION_DB, 1e-9);
}

TEST(SignalLoss, IsTheSameInBothDirections) {
  Rng rng(1);
  for (Seed seed = 1; seed <= 20; ++seed) {
    const Terrain terrain = make_terrain(seed);
    for (int i = 0; i < 200; ++i) {
      const double ax = rng.uniform(0.0, 4.0), ay = rng.uniform(0.0, 4.0);
      const double bx = i % 10 == 0 ? ax : rng.uniform(0.0, 4.0), by = rng.uniform(0.0, 4.0);
      ASSERT_EQ(signal_loss_db(terrain, ax, ay, bx, by), signal_loss_db(terrain, bx, by, ax, ay));
    }
  }
}

TEST(SignalLoss, LowestAtThePhoneOnRandomTerrains) {
  Rng rng(2);
  for (Seed seed = 1; seed <= 100; ++seed) {
    SCOPED_TRACE(testing::Message() << "seed " << seed);
    const Terrain terrain = make_terrain(seed, 4.0, seed % (MAX_RIDGES + 1), 64);
    const double px = rng.uniform(0.0, 4.0), py = rng.uniform(0.0, 4.0);
    ASSERT_EQ(signal_loss_db(terrain, px, py, px, py), 0.0);
    const auto check = [&](double x, double y, double loss) {
      const double metres = 1000.0 * std::hypot(x - px, y - py);
      ASSERT_TRUE(std::isfinite(loss) && loss >= 0.0);
      // Nowhere less than on open ground, so nothing beyond a metre is as good as the phone.
      ASSERT_GE(loss, 20.0 * std::log10(std::max(metres, 1.0)) - 1e-9) << x << ", " << y;
    };
    const std::vector<double> field = signal_field(terrain, px, py, 41);
    for (std::size_t k = 0; k < field.size(); ++k)
      check(static_cast<double>(k % 41) * 0.1, static_cast<double>(k / 41) * 0.1, field[k]);
    for (int i = 0; i < 1000; ++i) {
      const double x = rng.uniform(0.0, 4.0), y = rng.uniform(0.0, 4.0);
      check(x, y, signal_loss_db(terrain, px, py, x, y));
    }
    for (int i = 0; i < 200; ++i) {  // around the phone
      const double x = std::clamp(px + rng.uniform(-0.01, 0.01), 0.0, 4.0);
      const double y = std::clamp(py + rng.uniform(-0.01, 0.01), 0.0, 4.0);
      check(x, y, signal_loss_db(terrain, px, py, x, y));
    }
  }
}

// Places that are better than all around them, and are not the phone.
TEST(SignalLoss, RidgesMakeMisleadingPockets) {
  const auto pockets = [](const Terrain& terrain) {
    const std::size_t n = 81;
    const std::vector<double> field = signal_field(terrain, 3.1, 2.7, n);
    std::size_t count = 0;
    for (std::size_t j = 1; j + 1 < n; ++j) {
      for (std::size_t i = 1; i + 1 < n; ++i) {
        bool lowest = true;
        for (std::size_t b = j - 1; b <= j + 1; ++b) {
          for (std::size_t a = i - 1; a <= i + 1; ++a)
            if ((a != i || b != j) && field[b * n + a] <= field[j * n + i]) lowest = false;
        }
        count += lowest;
      }
    }
    return count;
  };
  EXPECT_EQ(pockets(flat()), 1u);  // the phone
  EXPECT_GT(pockets(make_terrain(1)), 1u);
}

TEST(SignalField, IsTheLossOnAnEvenGridOverTheMap) {
  const Terrain terrain = make_terrain(4, 3.3);
  for (const std::size_t n : {std::size_t{2}, std::size_t{3}, std::size_t{50}}) {
    const std::vector<double> field = signal_field(terrain, 1.1, 2.2, n);
    ASSERT_EQ(field.size(), n * n);
    const auto at = [n](std::size_t i) {
      return i == n - 1 ? 3.3 : 3.3 * static_cast<double>(i) / static_cast<double>(n - 1);
    };
    for (std::size_t j = 0; j < n; ++j) {
      for (std::size_t i = 0; i < n; ++i)
        ASSERT_NEAR(field[j * n + i], signal_loss_db(terrain, 1.1, 2.2, at(i), at(j)), 1e-9);
    }
  }
}

// ---- The problem ----

TEST(SignalSearch, ProblemIsTheMapAndKnowsThePhone) {
  const ContinuousProblem problem = signal_search_problem(make_terrain(1, 2.5), 0.5, 2.0);
  EXPECT_EQ(problem.name(), "signal_search");
  EXPECT_EQ(problem.lower(), (std::vector<double>{0.0, 0.0}));
  EXPECT_EQ(problem.upper(), (std::vector<double>{2.5, 2.5}));
  EXPECT_EQ(problem.known_minimizer(), (std::vector<double>{0.5, 2.0}));
  EXPECT_EQ(problem.evaluate(problem.known_minimizer()), 0.0);
}

TEST(SignalSearch, ValueIsTheLossAndTheTerrainIsACopy) {
  auto terrain = std::make_unique<Terrain>(make_terrain(1));
  const ContinuousProblem problem = signal_search_problem(*terrain, 1.0, 3.0);
  const Terrain kept = *terrain;
  std::fill(terrain->heights_m.begin(), terrain->heights_m.end(), NOT_A_NUMBER);
  terrain.reset();
  const ContinuousProblem copy = problem;
  Rng rng(3);
  for (int i = 0; i < 500; ++i) {
    const double x = rng.uniform(0.0, 4.0), y = rng.uniform(0.0, 4.0);
    ASSERT_EQ(problem.evaluate({x, y}), signal_loss_db(kept, 1.0, 3.0, x, y));
    ASSERT_EQ(copy.evaluate({x, y}), problem.evaluate({x, y}));
  }
}

TEST(SignalSearch, PhoneOnTheEdgeAndInACorner) {
  for (const double size : {0.1, 0.7, 4.0, MAX_TERRAIN_SIZE}) {
    const Terrain terrain = make_terrain(6, size);
    for (const auto& [x, y] : std::vector<std::pair<double, double>>{
             {0.0, size / 2}, {size, size / 3}, {size / 2, size}, {0.0, 0.0}, {size, 0.0}, {0.0, size}, {size, size}}) {
      SCOPED_TRACE(testing::Message() << x << ", " << y << " on " << size);
      const ContinuousProblem problem = signal_search_problem(terrain, x, y);
      EXPECT_EQ(problem.evaluate({x, y}), 0.0);
      EXPECT_GT(problem.evaluate({size / 2.1, size / 2.1}), 0.0);
      const std::vector<double> field = signal_field(terrain, x, y, 9);
      for (const double loss : field) EXPECT_TRUE(std::isfinite(loss) && loss >= 0.0);
      Pso pso;
      pso.initialize(problem, {}, 1);
      for (int s = 0; s < 5; ++s) ASSERT_NO_THROW(pso.step());
    }
  }
}

TEST(SignalSearch, TheSwarmFindsThePhone) {
  Pso pso;
  pso.initialize(signal_search_problem(make_terrain(1), 3.1, 2.7), {}, 1);
  for (int s = 0; s < 20; ++s) pso.step();
  // Pinned after a few steps, where rounding in the last digit has not grown yet.
  EXPECT_NEAR(pso.best().fitness, 18.564191185932351, 1e-6);
  EXPECT_NEAR(pso.best().position[0], 3.1051165668032192, 1e-6);
  EXPECT_NEAR(pso.best().position[1], 2.7067579196426332, 1e-6);
  for (int s = 20; s < 100; ++s) pso.step();
  EXPECT_LE(std::hypot(pso.best().position[0] - 3.1, pso.best().position[1] - 2.7), 0.025);
}

TEST(SignalSearch, BadInputNamesTheField) {
  const Terrain terrain = make_terrain(1);
  for (const double bad : {-1e-9, std::nextafter(4.0, 5.0), 1e300, INF, -INF, NOT_A_NUMBER}) {
    SCOPED_TRACE(bad);
    expect_refused("phone_x", [&] { signal_search_problem(terrain, bad, 1.0); });
    expect_refused("phone_y", [&] { signal_search_problem(terrain, 1.0, bad); });
    expect_refused("phone_x", [&] { signal_field(terrain, bad, 1.0, 8); });
    expect_refused("phone_y", [&] { signal_field(terrain, 1.0, bad, 8); });
    expect_refused("phone_x", [&] { signal_loss_db(terrain, bad, 1.0, 1.0, 1.0); });
    expect_refused("phone_y", [&] { signal_loss_db(terrain, 1.0, bad, 1.0, 1.0); });
    expect_refused("x", [&] { signal_loss_db(terrain, 1.0, 1.0, bad, 1.0); });
    expect_refused("y", [&] { signal_loss_db(terrain, 1.0, 1.0, 1.0, bad); });
    expect_refused("x_km", [&] { terrain_height(terrain, bad, 1.0); });
    expect_refused("y_km", [&] { terrain_height(terrain, 1.0, bad); });
    const ContinuousProblem problem = signal_search_problem(terrain, 1.0, 1.0);
    expect_refused("x", [&] { problem.evaluate({bad, 1.0}); });
    expect_refused("y", [&] { problem.evaluate({1.0, bad}); });
  }
  for (const std::size_t bad : {std::size_t{0}, std::size_t{1}, MAX_SIGNAL_FIELD + 1, SIZE_MAX})
    expect_refused("n", [&] { signal_field(terrain, 1.0, 1.0, bad); });
  EXPECT_EQ(signal_field(terrain, 1.0, 1.0, MAX_SIGNAL_FIELD).size(), MAX_SIGNAL_FIELD * MAX_SIGNAL_FIELD);
}

TEST(SignalSearch, BadTerrainIsRefused) {
  const auto refused = [](const std::function<void(Terrain&)>& damage) {
    Terrain terrain = flat();
    damage(terrain);
    expect_refused("terrain", [&] { terrain_height(terrain, 0.0, 0.0); });
    expect_refused("terrain", [&] { signal_loss_db(terrain, 0.0, 0.0, 0.1, 0.0); });
    expect_refused("terrain", [&] { signal_field(terrain, 0.0, 0.0, 2); });
    expect_refused("terrain", [&] { signal_search_problem(terrain, 0.0, 0.0); });
  };
  refused([](Terrain& t) { t = Terrain{}; });
  refused([](Terrain& t) { t.heights_m.clear(); });
  refused([](Terrain& t) { t.heights_m.pop_back(); });
  refused([](Terrain& t) { t.heights_m.push_back(0.0); });
  refused([](Terrain& t) { t.cells = 17; });
  refused([](Terrain& t) { t = {4.0, 15, std::vector<double>(256, 0.0)}; });
  refused([](Terrain& t) { t = {4.0, 513, std::vector<double>(514 * 514, 0.0)}; });
  refused([](Terrain& t) { t = {4.0, SIZE_MAX, {}}; });  // cells + 1 wraps around to 0
  for (const double bad : {0.0, -4.0, 0.0999, 1.001e6, INF, NOT_A_NUMBER})
    refused([bad](Terrain& t) { t.size_km = bad; });
  for (const double bad : {INF, -INF, NOT_A_NUMBER, 1.001e5, -1.001e5, 1e308}) {
    refused([bad](Terrain& t) { t.heights_m[0] = bad; });
    // One that a single question does not meet is found by the functions that take the whole map.
    Terrain far = flat();
    far.heights_m.back() = bad;
    EXPECT_EQ(terrain_height(far, 0.0, 0.0), 100.0);
    expect_refused("terrain", [&] { signal_field(far, 0.0, 0.0, 2); });
    expect_refused("terrain", [&] { signal_search_problem(far, 0.0, 0.0); });
  }
}
