#include "ethorithm/heuristics/placement_heuristics.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "detail/placement_data.hpp"

namespace ethorithm {
namespace heuristics {

namespace {

constexpr double INF = std::numeric_limits<double>::infinity();

double squared_distance(const Point2& a, const Point2& b) {
  const double dx = a.x - b.x;
  const double dy = a.y - b.y;
  return dx * dx + dy * dy;
}

// k-means++: the first centre is a random home, each further one a home drawn by its squared distance to the nearest
// centre so far.
std::vector<Point2> starting_centres(const std::vector<Point2>& homes, std::size_t stations, Rng& rng) {
  std::vector<Point2> centres = {homes[rng.uniform_index(homes.size())]};
  std::vector<double> least(homes.size(), INF);
  std::vector<double> cumulative(homes.size());
  while (centres.size() < stations) {
    double total = 0.0;
    for (std::size_t i = 0; i < homes.size(); ++i) {
      least[i] = std::min(least[i], squared_distance(homes[i], centres.back()));
      total += least[i];
      cumulative[i] = total;
    }
    std::size_t chosen = 0;
    if (total > 0.0) {
      // Below the total even if the product rounds up to it, so there is always a home above the draw.
      const double draw = std::min(rng.uniform() * total, std::nextafter(total, 0.0));
      // The first home whose running sum is above the draw; one that already is a centre never is.
      chosen = static_cast<std::size_t>(std::upper_bound(cumulative.begin(), cumulative.end(), draw) -
                                        cumulative.begin());
    } else {  // every home already is a centre
      chosen = rng.uniform_index(homes.size());
    }
    centres.push_back(homes[chosen]);
  }
  return centres;
}

struct Run {
  std::vector<Point2> centres;
  double squares = INF;  // the sum of the squared distances from each home to its centre
};

Run group_homes(const std::vector<Point2>& homes, std::vector<Point2> centres) {
  std::vector<std::size_t> group(homes.size(), 0);
  double last = INF;
  for (;;) {
    double squares = 0.0;
    bool changed = false;
    for (std::size_t i = 0; i < homes.size(); ++i) {
      // Only a centre that is nearer than its own takes a home away, so every change makes the sum smaller.
      std::size_t nearest = group[i];
      double least = squared_distance(homes[i], centres[nearest]);
      for (std::size_t s = 0; s < centres.size(); ++s) {
        const double squared = squared_distance(homes[i], centres[s]);
        if (squared < least) {
          least = squared;
          nearest = s;
        }
      }
      if (nearest != group[i]) changed = true;
      group[i] = nearest;
      squares += least;
    }
    // In the first round all homes may already be in group 0, whose centre has yet to move. After that, a sum that no
    // longer falls means that only rounding still moves homes, which could go on forever.
    const bool first = last == INF;
    if (!first && (!changed || !(squares < last))) return {std::move(centres), squares};
    last = squares;

    // Each mean is taken from the group's first home on, so that homes at one place have exactly that place as mean.
    std::vector<Point2> from(centres.size()), sum(centres.size(), Point2{0.0, 0.0});
    std::vector<std::size_t> count(centres.size(), 0);
    for (std::size_t i = 0; i < homes.size(); ++i) {
      const std::size_t s = group[i];
      if (count[s]++ == 0) from[s] = homes[i];
      sum[s].x += homes[i].x - from[s].x;
      sum[s].y += homes[i].y - from[s].y;
    }
    for (std::size_t s = 0; s < centres.size(); ++s) {
      if (count[s] == 0) continue;  // a group without homes keeps its centre
      const double n = static_cast<double>(count[s]);
      centres[s] = {from[s].x + sum[s].x / n, from[s].y + sum[s].y / n};
    }
  }
}

}  // namespace

std::vector<double> kmeans_placement(const std::vector<Point2>& homes, std::size_t stations, Seed seed,
                                     std::size_t starts) {
  detail::check_homes(homes);
  detail::check_stations(stations);
  if (stations > homes.size()) throw std::invalid_argument("stations must not be more than homes");
  if (starts == 0) throw std::invalid_argument("starts must be at least 1");

  Rng rng(seed);
  Run best;
  for (std::size_t start = 0; start < starts; ++start) {
    Run run = group_homes(homes, starting_centres(homes, stations, rng));
    if (start == 0 || run.squares < best.squares) best = std::move(run);
  }
  std::sort(best.centres.begin(), best.centres.end(),
            [](const Point2& a, const Point2& b) { return a.x != b.x ? a.x < b.x : a.y < b.y; });
  std::vector<double> layout;
  for (const Point2& centre : best.centres) layout.insert(layout.end(), {centre.x, centre.y});
  return layout;
}

}  // namespace heuristics
}  // namespace ethorithm
