#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "ethorithm/algorithms/abc.hpp"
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
}

TEST(Placement, TheHiveImprovesALayout) {
  Abc abc;
  abc.initialize(placement_problem(scattered_homes(200, 1), 3), {}, 1);
  const std::vector<double> start = abc.population().channel("food_fitness")->data;
  for (int s = 0; s < 100; ++s) abc.step();
  EXPECT_LT(abc.best().fitness, *std::min_element(start.begin(), start.end()));
}
