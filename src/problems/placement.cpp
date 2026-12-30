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

constexpr double MIN_TOWN_SIZE = 0.001;  // km; homes stand on whole metres
constexpr int MAX_ATTEMPTS = 100;        // to place a home in the town; in a town of many metres, a few are enough

void check_layout(const std::vector<double>& layout) {
  if (layout.empty() || layout.size() % 2 != 0 || layout.size() > 2 * MAX_STATIONS)
    throw std::invalid_argument("layout must hold two numbers, x and y, for each of 1 to " +
                                std::to_string(MAX_STATIONS) + " stations");
  for (const double number : layout) {
    // Written so that NaN is refused too. Within these limits no squared distance overflows.
    if (!(std::fabs(number) <= MAX_STATION_COORDINATE))
      throw std::invalid_argument("layout must hold finite numbers, at most 2000000 km either way");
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

std::vector<Point2> make_town(std::size_t homes, std::size_t clusters, double size, Seed seed) {
  if (homes == 0 || homes > MAX_HOMES)
    throw std::invalid_argument("homes must be between 1 and " + std::to_string(MAX_HOMES));
  if (clusters == 0 || clusters > homes)
    throw std::invalid_argument("clusters must be between 1 and the number of homes");
  if (!(size >= MIN_TOWN_SIZE && size <= MAX_HOME_COORDINATE))  // refuses NaN too
    throw std::invalid_argument("size must be between 0.001 and 1000000 km");

  // The same town on every platform: only operations with one correct result, so not Rng::normal(), which needs the C
  // library's logarithm and cosine. Compilers may turn a * b + c into one rounding instead of two, even across
  // statements, and that can move a home by a metre. So nothing here adds to a product but std::fma, which always rounds
  // once. Rng::uniform(lo, hi) is such a sum too.
  Rng rng(seed);
  const auto share_of_size = [&rng, size](double lo, double hi) {
    return size * std::fma(hi - lo, rng.uniform(), lo);
  };
  struct Cluster {
    Point2 centre;
    double spread;
  };
  std::vector<Cluster> places;
  std::vector<double> cumulative;  // running sums of 1, 1/2, 1/3, ...: the clusters' shares of the homes
  double total = 0.0;
  for (std::size_t c = 0; c < clusters; ++c) {
    const double x = share_of_size(0.15, 0.85);
    const double y = share_of_size(0.15, 0.85);
    const double spread = share_of_size(0.08, 0.16);
    places.push_back({{x, y}, spread});
    total += 1.0 / static_cast<double>(c + 1);
    cumulative.push_back(total);
  }

  // The sum of three uniform numbers is close to a bell curve: most homes are near the centre of their cluster.
  const auto place_near = [&rng, size](double centre, double spread) {
    double metres = 0.0;
    for (int attempt = 0; attempt < MAX_ATTEMPTS; ++attempt) {
      double offset = -1.5;
      for (int i = 0; i < 3; ++i) offset += rng.uniform();
      metres = std::round(std::fma(spread, offset, centre) * 1000.0);
      const double km = metres / 1000.0;
      if (km >= 0.0 && km <= size) return std::fabs(km);  // not -0
    }
    // In a town of a few metres, a cluster can have hardly any whole metre in reach: take the nearest one in the town.
    if (metres < 0.0) return 0.0;
    double last = std::floor(size * 1000.0);
    if (last / 1000.0 > size) last -= 1.0;  // the product was rounded up
    return last / 1000.0;
  };
  std::vector<Point2> town;
  town.reserve(homes);
  for (std::size_t i = 0; i < homes; ++i) {
    std::size_t c = i;  // one home for each cluster first
    if (i >= clusters) {
      const double draw = std::min(rng.uniform() * total, std::nextafter(total, 0.0));
      c = static_cast<std::size_t>(std::upper_bound(cumulative.begin(), cumulative.end(), draw) - cumulative.begin());
    }
    const double x = place_near(places[c].centre.x, places[c].spread);
    const double y = place_near(places[c].centre.y, places[c].spread);
    town.push_back({x, y});
  }
  return town;
}

}  // namespace ethorithm
