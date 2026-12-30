#include "ethorithm/problems/placement.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "detail/placement_data.hpp"

namespace ethorithm {

namespace {

void check_layout(const std::vector<double>& layout) {
  if (layout.empty() || layout.size() % 2 != 0)
    throw std::invalid_argument("layout must hold two numbers, x and y, for each of one or more stations");
  for (const double number : layout) {
    if (!std::isfinite(number)) throw std::invalid_argument("layout must hold finite numbers");
  }
}

// The average trip. The problem and placement_trips() both use this, so their numbers are the same to the last bit.
// Fills in `trips`, unless it is null.
double measure(const std::vector<Point2>& homes, const std::vector<double>& layout, PlacementTrips* trips) {
  check_layout(layout);
  double sum = 0.0;
  for (const Point2& home : homes) {
    std::size_t nearest = 0;
    double least = std::numeric_limits<double>::infinity();
    for (std::size_t s = 0; 2 * s < layout.size(); ++s) {
      const double dx = home.x - layout[2 * s];
      const double dy = home.y - layout[2 * s + 1];
      const double squared = dx * dx + dy * dy;
      if (squared < least) {  // not <=: the lowest index wins a tie
        least = squared;
        nearest = s;
      }
    }
    const double km = std::sqrt(least);
    sum += km;
    if (trips != nullptr) {
      trips->nearest.push_back(nearest);
      trips->km.push_back(km);
      trips->longest = std::max(trips->longest, km);
    }
  }
  return sum / static_cast<double>(homes.size());
}

}  // namespace

namespace detail {

void check_homes(const std::vector<Point2>& homes) {
  if (homes.empty() || homes.size() > MAX_HOMES)
    throw std::invalid_argument("homes must hold between 1 and " + std::to_string(MAX_HOMES) + " homes");
  for (const Point2& home : homes) {
    // Written so that NaN is refused too.
    if (!(std::fabs(home.x) <= MAX_HOME_COORDINATE && std::fabs(home.y) <= MAX_HOME_COORDINATE))
      throw std::invalid_argument("homes must have finite coordinates, at most 1000000 km either way");
  }
}

void check_stations(std::size_t stations) {
  if (stations == 0 || stations > MAX_STATIONS)
    throw std::invalid_argument("stations must be between 1 and " + std::to_string(MAX_STATIONS));
}

}  // namespace detail

ContinuousProblem placement_problem(std::vector<Point2> homes, std::size_t stations) {
  detail::check_homes(homes);
  detail::check_stations(stations);
  Point2 low = homes.front(), high = homes.front();
  for (const Point2& home : homes) {
    low = {std::min(low.x, home.x), std::min(low.y, home.y)};
    high = {std::max(high.x, home.x), std::max(high.y, home.y)};
  }
  // A problem needs some room in every direction.
  const auto widen = [](double& from, double& to) {
    if (from == to) {
      from -= 0.5;
      to += 0.5;
    }
  };
  widen(low.x, high.x);
  widen(low.y, high.y);

  std::vector<double> lower, upper;
  for (std::size_t s = 0; s < stations; ++s) {
    lower.insert(lower.end(), {low.x, low.y});
    upper.insert(upper.end(), {high.x, high.y});
  }
  return ContinuousProblem(
      "placement", std::move(lower), std::move(upper),
      [homes = std::move(homes)](const std::vector<double>& layout) { return measure(homes, layout, nullptr); });
}

PlacementTrips placement_trips(const std::vector<Point2>& homes, const std::vector<double>& layout) {
  detail::check_homes(homes);
  PlacementTrips trips;
  trips.nearest.reserve(homes.size());
  trips.km.reserve(homes.size());
  trips.average = measure(homes, layout, &trips);
  return trips;
}

}  // namespace ethorithm
