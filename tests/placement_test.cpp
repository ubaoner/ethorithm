#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "ethorithm/algorithms/abc.hpp"
#include "ethorithm/heuristics/placement_heuristics.hpp"
#include "ethorithm/problems/placement.hpp"
#include "ethorithm/rng.hpp"

using namespace ethorithm;

namespace {

constexpr double INF = std::numeric_limits<double>::infinity();
constexpr double NOT_A_NUMBER = std::numeric_limits<double>::quiet_NaN();

const std::vector<Point2> THREE_HOMES = {{0, 0}, {3, 4}, {6, 8}};

std::vector<Point2> scattered_homes(std::size_t count, Seed seed) {
  Rng rng(seed);
  std::vector<Point2> homes;
  for (std::size_t i = 0; i < count; ++i) {
    const double x = rng.uniform(0.0, 4.0);
    const double y = rng.uniform(0.0, 4.0);
    homes.push_back({x, y});
  }
  return homes;
}

std::vector<double> as_numbers(const std::vector<Point2>& homes) {
  std::vector<double> numbers;
  for (const Point2& home : homes) numbers.insert(numbers.end(), {home.x, home.y});
  return numbers;
}

// The call throws std::invalid_argument, and the message starts with the field's name.
void expect_refused(const std::string& field, const std::function<void()>& call) {
  try {
    call();
    ADD_FAILURE() << "accepted a bad " << field;
  } catch (const std::invalid_argument& error) {
    EXPECT_EQ(std::string(error.what()).rfind(field, 0), 0u) << error.what();
  }
}

}  // namespace

TEST(Placement, TripsGoToTheNearestStation) {
  const PlacementTrips one = placement_trips(THREE_HOMES, {0, 0});
  EXPECT_EQ(one.nearest, (std::vector<std::size_t>{0, 0, 0}));
  EXPECT_EQ(one.km, (std::vector<double>{0, 5, 10}));
  EXPECT_DOUBLE_EQ(one.average, 5.0);
  EXPECT_DOUBLE_EQ(one.longest, 10.0);

  const PlacementTrips two = placement_trips(THREE_HOMES, {0, 0, 6, 8});
  EXPECT_EQ(two.nearest, (std::vector<std::size_t>{0, 0, 1}));  // home 1 is 5 km from both
  EXPECT_EQ(two.km, (std::vector<double>{0, 5, 0}));
  EXPECT_DOUBLE_EQ(two.average, 5.0 / 3.0);
  EXPECT_DOUBLE_EQ(two.longest, 5.0);
}

TEST(Placement, ProblemIsTheBoxAroundTheHomes) {
  const ContinuousProblem two = placement_problem(THREE_HOMES, 2);
  EXPECT_EQ(two.name(), "placement");
  EXPECT_TRUE(two.known_minimizer().empty());
  EXPECT_EQ(two.lower(), (std::vector<double>{0, 0, 0, 0}));
  EXPECT_EQ(two.upper(), (std::vector<double>{6, 8, 6, 8}));

  // All homes on one street that runs north.
  const ContinuousProblem street = placement_problem({{2, 0}, {2, 3}}, 1);
  EXPECT_EQ(street.lower(), (std::vector<double>{1.5, 0}));
  EXPECT_EQ(street.upper(), (std::vector<double>{2.5, 3}));
}

TEST(Placement, ValueIsTheAverageTrip) {
  const std::vector<Point2> homes = scattered_homes(50, 1);
  const ContinuousProblem problem = placement_problem(homes, 3);
  Rng rng(2);
  for (int i = 0; i < 100; ++i) {
    std::vector<double> layout;
    for (std::size_t d = 0; d < 6; ++d) layout.push_back(rng.uniform(problem.lower()[d], problem.upper()[d]));
    const PlacementTrips trips = placement_trips(homes, layout);
    EXPECT_EQ(problem.evaluate(layout), trips.average);
    EXPECT_EQ(trips.longest, *std::max_element(trips.km.begin(), trips.km.end()));
    const std::vector<double> swapped = {layout[2], layout[3], layout[0], layout[1], layout[4], layout[5]};
    EXPECT_EQ(problem.evaluate(swapped), trips.average);
  }
}

TEST(Placement, BadInputNamesTheField) {
  expect_refused("homes", [] { placement_problem({}, 1); });
  expect_refused("homes", [] { placement_trips({}, {0, 0}); });
  expect_refused("homes", [] { placement_problem(std::vector<Point2>(MAX_HOMES + 1, Point2{1, 1}), 1); });
  for (const double bad : {NOT_A_NUMBER, INF, -INF, 1.001e6, -1.001e6}) {
    SCOPED_TRACE(bad);
    expect_refused("homes", [bad] { placement_problem({{0, 0}, {bad, 0}}, 1); });
    expect_refused("homes", [bad] { placement_trips({{0, 0}, {0, bad}}, {0, 0}); });
  }
  EXPECT_NO_THROW(placement_problem({{-1e6, 1e6}}, 1));
  EXPECT_NO_THROW(placement_problem(std::vector<Point2>(MAX_HOMES, Point2{1, 1}), MAX_STATIONS));
  for (const std::size_t bad : {std::size_t{0}, MAX_STATIONS + 1}) {
    expect_refused("stations", [bad] { placement_problem(THREE_HOMES, bad); });
  }
  for (const std::vector<double>& bad :
       {std::vector<double>{}, {1}, {1, 2, 3}, {NOT_A_NUMBER, 0}, {0, 0, 0, INF}}) {
    expect_refused("layout", [&bad] { placement_trips(THREE_HOMES, bad); });
  }
  expect_refused("layout", [] { placement_trips(THREE_HOMES, std::vector<double>(2 * MAX_STATIONS + 2, 1.0)); });
  EXPECT_NO_THROW(placement_trips(THREE_HOMES, std::vector<double>(2 * MAX_STATIONS, 1.0)));
}

// Far enough out, a squared distance is infinite and the nearest station is lost. No accepted layout gets there.
TEST(Placement, StationsTooFarAwayAreRefused) {
  for (const double bad : {1e200, -1e200, 2.001e6, -2.001e6}) {
    SCOPED_TRACE(bad);
    expect_refused("layout", [bad] { placement_trips({{0, 0}}, {bad, 0, 1e6, 0}); });
    expect_refused("layout", [bad] { placement_problem({{0, 0}}, 1).evaluate({0, bad}); });
  }
  const PlacementTrips far = placement_trips({{-MAX_HOME_COORDINATE, 0}},
                                             {MAX_STATION_COORDINATE, 0, MAX_STATION_COORDINATE - 1.0, 0});
  EXPECT_EQ(far.nearest[0], 1u);
  EXPECT_EQ(far.km[0], 2999999.0);

  // The box around homes at the very edge reaches half a kilometre beyond it.
  Abc abc;
  abc.initialize(placement_problem({{MAX_HOME_COORDINATE, -MAX_HOME_COORDINATE}}, 1), {}, 1);
  for (int s = 0; s < 20; ++s) ASSERT_NO_THROW(abc.step());
}

TEST(Placement, TheHiveImprovesALayout) {
  Abc abc;
  abc.initialize(placement_problem(scattered_homes(200, 1), 3), {}, 1);
  const std::vector<double> start = abc.population().channel("food_fitness")->data;
  for (int s = 0; s < 100; ++s) abc.step();
  EXPECT_LT(abc.best().fitness, *std::min_element(start.begin(), start.end()));
}

TEST(MakeTown, HomesAreInUnevenClusters) {
  for (Seed seed = 1; seed <= 5; ++seed) {
    SCOPED_TRACE(testing::Message() << "seed " << seed);
    const std::vector<Point2> town = make_town(300, 5, 4.0, seed);
    ASSERT_EQ(town.size(), 300u);
    for (const double km : as_numbers(town)) {
      EXPECT_TRUE(km >= 0.0 && km <= 4.0) << km;
      EXPECT_NEAR(km * 1000.0, std::round(km * 1000.0), 1e-6);  // whole metres
    }
    std::vector<std::size_t> squares(16, 0);  // 1 km each
    for (const Point2& home : town) {
      const auto column = std::min<std::size_t>(static_cast<std::size_t>(home.x), 3);
      const auto line = std::min<std::size_t>(static_cast<std::size_t>(home.y), 3);
      ++squares[line * 4 + column];
    }
    EXPECT_GE(static_cast<double>(*std::max_element(squares.begin(), squares.end())), 3.0 * 300.0 / 16.0);

    EXPECT_EQ(as_numbers(make_town(300, 5, 4.0, seed)), as_numbers(town));
    EXPECT_NE(as_numbers(make_town(300, 5, 4.0, seed + 1)), as_numbers(town));
  }
}

TEST(MakeTown, ExtremesWork) {
  EXPECT_EQ(make_town(1, 1, 4.0, 1).size(), 1u);
  EXPECT_EQ(make_town(50, 50, 4.0, 1).size(), 50u);
  EXPECT_EQ(make_town(MAX_HOMES, MAX_HOMES, 4.0, 1).size(), MAX_HOMES);
  for (const double size : {0.7, MAX_HOME_COORDINATE}) {
    for (const double km : as_numbers(make_town(100, 3, size, 1))) EXPECT_TRUE(km >= 0.0 && km <= size) << km;
  }
}

// Runs on every platform. In the second town, one home moves by a metre if a compiler is free to round a product and a
// sum once or twice, as it likes.
TEST(MakeTown, SameTownOnEveryPlatform) {
  const auto hash = [](const std::vector<Point2>& town) {
    std::uint64_t h = 1469598103934665603ull;  // FNV-1a over the metres
    for (const double km : as_numbers(town)) {
      h ^= static_cast<std::uint64_t>(std::llround(km * 1000.0));
      h *= 1099511628211ull;
    }
    return h;
  };
  EXPECT_EQ(hash(make_town(300, 5, 4.0, 1)), 102900826906487900ull);
  EXPECT_EQ(hash(make_town(MAX_HOMES, 5, MAX_HOME_COORDINATE, 68)), 10290084746162751060ull);
}

// Coordinates are whole metres, so in a town of a metre or two hardly any place is allowed, and below a metre a cluster
// can have none at all. Runs in a thread of its own: a search for a place that never ends then fails the test.
TEST(MakeTown, TinyTownsEnd) {
  std::packaged_task<std::string()> task([] {
    std::string problems;
    for (const double size : {0.00099, 1e-9, 0.0006, 0.001, 0.00149, 0.0015, 0.00199, 0.0025, 0.00299}) {
      for (std::size_t clusters = 1; clusters <= 5; ++clusters) {
        for (Seed seed = 1; seed <= 200; ++seed) {
          const std::string call = "size " + std::to_string(size) + " clusters " + std::to_string(clusters) + " seed " +
                                   std::to_string(seed);
          try {
            const std::vector<double> town = as_numbers(make_town(20, clusters, size, seed));
            if (size < 0.001) problems += "accepted: " + call + "\n";
            for (const double km : town) {
              const bool whole = std::fabs(km * 1000.0 - std::round(km * 1000.0)) < 1e-6;
              if (!(km >= 0.0 && km <= size && whole)) problems += "home at " + std::to_string(km) + ": " + call + "\n";
            }
          } catch (const std::invalid_argument&) {
            if (size >= 0.001) problems += "refused: " + call + "\n";
          }
        }
      }
    }
    return problems;
  });
  std::future<std::string> result = task.get_future();
  std::thread(std::move(task)).detach();
  ASSERT_EQ(result.wait_for(std::chrono::seconds(20)), std::future_status::ready) << "make_town does not end";
  EXPECT_EQ(result.get(), "");
}

TEST(MakeTown, BadInputNamesTheField) {
  expect_refused("homes", [] { make_town(0, 1, 4.0, 1); });
  expect_refused("homes", [] { make_town(MAX_HOMES + 1, 1, 4.0, 1); });
  expect_refused("clusters", [] { make_town(10, 0, 4.0, 1); });
  expect_refused("clusters", [] { make_town(10, 11, 4.0, 1); });
  for (const double bad : {0.0, -1.0, 0.00099, NOT_A_NUMBER, INF, 1.001e6}) {
    SCOPED_TRACE(bad);
    expect_refused("size", [bad] { make_town(10, 1, bad, 1); });
  }
}

// Two pairs of homes far apart. The groups {(0,0), (10,0)} and {(0,2), (10,2)} are stable as well, but bad, so a single
// start can end there.
TEST(KmeansPlacement, KeepsTheBestStart) {
  for (Seed seed = 1; seed <= 20; ++seed) {
    EXPECT_EQ(heuristics::kmeans_placement({{0, 0}, {0, 2}, {10, 0}, {10, 2}}, 2, seed),
              (std::vector<double>{0, 1, 10, 1}))
        << "seed " << seed;
  }
}

TEST(KmeansPlacement, OneStationIsTheMeanOfAllHomes) {
  const std::vector<Point2> homes = scattered_homes(50, 1);
  double x = 0.0, y = 0.0;
  for (const Point2& home : homes) {
    x += home.x / 50.0;
    y += home.y / 50.0;
  }
  const std::vector<double> layout = heuristics::kmeans_placement(homes, 1, 1);
  ASSERT_EQ(layout.size(), 2u);
  EXPECT_NEAR(layout[0], x, 1e-12);
  EXPECT_NEAR(layout[1], y, 1e-12);
}

TEST(KmeansPlacement, EveryStationIsTheCentreOfItsHomes) {
  for (Seed seed = 1; seed <= 5; ++seed) {
    SCOPED_TRACE(testing::Message() << "seed " << seed);
    const std::vector<Point2> town = make_town(300, 5, 4.0, seed);
    const std::vector<double> layout = heuristics::kmeans_placement(town, 4, seed);
    ASSERT_EQ(layout.size(), 8u);
    const PlacementTrips trips = placement_trips(town, layout);
    for (std::size_t s = 0; s < 4; ++s) {
      double x = 0.0, y = 0.0, count = 0.0;
      for (std::size_t i = 0; i < town.size(); ++i) {
        if (trips.nearest[i] != s) continue;
        x += town[i].x;
        y += town[i].y;
        ++count;
      }
      ASSERT_GT(count, 0.0);
      EXPECT_NEAR(layout[2 * s], x / count, 1e-9);
      EXPECT_NEAR(layout[2 * s + 1], y / count, 1e-9);
      if (s > 0) {
        EXPECT_LE(layout[2 * s - 2], layout[2 * s]);  // ordered by x
      }
    }
    EXPECT_EQ(heuristics::kmeans_placement(town, 4, seed), layout);
  }
}

TEST(KmeansPlacement, StationsAreOrderedByXThenY) {
  EXPECT_EQ(heuristics::kmeans_placement({{2, 1}, {1, 5}, {1, 3}}, 3, 1), (std::vector<double>{1, 3, 1, 5, 2, 1}));
}

TEST(KmeansPlacement, AStationForEveryPlaceLeavesNoTrips) {
  // Four places, some with several homes. The mean of equal numbers must be that number.
  const std::vector<Point2> homes = {{0.1, 0.7}, {0.1, 0.7}, {0.1, 0.7}, {1.3, 2.9},
                                     {3.3, 0.3}, {3.3, 0.3}, {2.1, 1.1}};
  for (Seed seed = 1; seed <= 20; ++seed) {
    EXPECT_EQ(placement_trips(homes, heuristics::kmeans_placement(homes, 4, seed)).average, 0.0) << "seed " << seed;
  }
}

TEST(KmeansPlacement, HomesAtOnePlaceAreFine) {
  const std::vector<double> layout = heuristics::kmeans_placement(std::vector<Point2>(5, Point2{1, 2}), 2, 1);
  EXPECT_EQ(layout, (std::vector<double>{1, 2, 1, 2}));
}

TEST(KmeansPlacement, BadInputNamesTheField) {
  expect_refused("homes", [] { heuristics::kmeans_placement({}, 1, 1); });
  expect_refused("homes", [] { heuristics::kmeans_placement({{NOT_A_NUMBER, 0}}, 1, 1); });
  expect_refused("stations", [] { heuristics::kmeans_placement(THREE_HOMES, 0, 1); });
  expect_refused("stations", [] { heuristics::kmeans_placement(THREE_HOMES, 4, 1); });
  expect_refused("stations", [] { heuristics::kmeans_placement(std::vector<Point2>(200, Point2{1, 1}), 101, 1); });
  expect_refused("starts", [] { heuristics::kmeans_placement(THREE_HOMES, 1, 1, 0); });
  expect_refused("starts", [] { heuristics::kmeans_placement(THREE_HOMES, 1, 1, 10'001); });
  EXPECT_NO_THROW(heuristics::kmeans_placement(THREE_HOMES, 1, 1, 10'000));
}
