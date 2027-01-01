#include "ethorithm/problems/graph_problem.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace ethorithm {

namespace {
std::vector<double> euclidean_costs(const std::vector<Point2>& p) {
  const std::size_t n = p.size();
  std::vector<double> c(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      c[i * n + j] = std::hypot(p[i].x - p[j].x, p[i].y - p[j].y);
      if (!std::isfinite(c[i * n + j]))
        throw std::invalid_argument("points: too far apart, the distance between two of them is not finite");
    }
  }
  return c;
}

void validate_points(const std::vector<Point2>& points) {
  if (points.size() < 3) {
    throw std::invalid_argument("points: a tour needs at least 3 cities");
  }
  for (const auto& pt : points) {
    if (!std::isfinite(pt.x) || !std::isfinite(pt.y)) {
      throw std::invalid_argument("points: coordinates must be finite");
    }
  }
}
}  // namespace

GraphProblem::GraphProblem(std::string name, std::vector<Point2> points, std::vector<double> cost)
    : name_(std::move(name)), points_(std::move(points)), cost_(std::move(cost)) {
  validate_points(points_);
  const std::size_t n = points_.size();
  // Divided, because n * n could wrap around.
  if (cost_.size() % n != 0 || cost_.size() / n != n) {
    throw std::invalid_argument("cost: expected n*n entries");
  }
  for (double c : cost_) {
    if (!std::isfinite(c) || c < 0.0) {
      throw std::invalid_argument("cost: entries must be finite and non-negative");
    }
  }
}

GraphProblem GraphProblem::from_points(std::string name, std::vector<Point2> points) {
  if (points.size() > MAX_COMPUTED_SIZE) {
    throw std::invalid_argument("points: at most " + std::to_string(MAX_COMPUTED_SIZE) +
                                " cities, because the cost matrix holds n * n numbers");
  }
  validate_points(points);
  auto c = euclidean_costs(points);
  return GraphProblem(std::move(name), std::move(points), std::move(c));
}

double GraphProblem::cost(std::size_t from, std::size_t to) const {
  const std::size_t n = size();
  if (from >= n || to >= n) {
    throw std::out_of_range("cost: city index out of range");
  }
  return cost_[from * n + to];
}

bool GraphProblem::is_symmetric() const {
  const std::size_t n = size();
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = i + 1; j < n; ++j) {
      const double a = cost_[i * n + j];
      const double b = cost_[j * n + i];
      // No absolute floor: tiny costs that differ by direction would pass, and local search can loop on them.
      if (std::fabs(a - b) > 1e-9 * std::max(a, b)) return false;
    }
  }
  return true;
}

double GraphProblem::tour_length(const Tour& tour) const {
  const std::size_t n = size();
  if (tour.size() != n) {
    throw std::invalid_argument("tour: must visit every city exactly once");
  }
  std::vector<bool> seen(n, false);
  for (std::size_t c : tour) {
    if (c >= n || seen[c]) {
      throw std::invalid_argument("tour: not a permutation of the cities");
    }
    seen[c] = true;
  }
  double total = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    total += cost_[tour[i] * n + tour[(i + 1) % n]];
  }
  return total;
}

}  // namespace ethorithm
