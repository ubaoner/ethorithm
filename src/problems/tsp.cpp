#include "ethorithm/problems/tsp.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace ethorithm {
namespace tsp {

namespace {
constexpr double PI = 3.14159265358979323846;

void require_positive_finite(double v, const char* field) {
  if (!std::isfinite(v) || !(v > 0.0)) {
    throw std::invalid_argument(std::string(field) + ": must be positive and finite");
  }
}

void require_city_count(std::size_t n) {
  if (n < 3) throw std::invalid_argument("n: a tour needs at least 3 cities");
  if (n > GraphProblem::MAX_COMPUTED_SIZE) {
    throw std::invalid_argument("n: at most " + std::to_string(GraphProblem::MAX_COMPUTED_SIZE) +
                                " cities, because the cost matrix holds n * n numbers");
  }
}
}  // namespace

GraphProblem random(std::size_t n, Seed seed, double width, double height) {
  require_city_count(n);
  require_positive_finite(width, "width");
  require_positive_finite(height, "height");
  Rng rng(seed);
  std::vector<Point2> pts;
  pts.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    const double x = rng.uniform(0.0, width);
    const double y = rng.uniform(0.0, height);
    pts.push_back({x, y});
  }
  return GraphProblem::from_points("random_" + std::to_string(n), std::move(pts));
}

GraphProblem circle(std::size_t n, double radius) {
  require_city_count(n);
  require_positive_finite(radius, "radius");
  std::vector<Point2> pts;
  pts.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    const double a = 2.0 * PI * static_cast<double>(i) / static_cast<double>(n);
    pts.push_back({radius * std::cos(a), radius * std::sin(a)});
  }
  return GraphProblem::from_points("circle_" + std::to_string(n), std::move(pts));
}

GraphProblem grid(std::size_t rows, std::size_t cols, double spacing) {
  constexpr std::size_t most = GraphProblem::MAX_COMPUTED_SIZE;
  if (rows == 0 || cols == 0 || (rows < 3 && cols < 3 && rows * cols < 3)) {
    throw std::invalid_argument("rows/cols: grid needs at least 3 cities");
  }
  if (rows > most / cols) {  // rows * cols could wrap around
    throw std::invalid_argument("rows/cols: at most " + std::to_string(most) +
                                " cities, because the cost matrix holds n * n numbers");
  }
  require_positive_finite(spacing, "spacing");
  std::vector<Point2> pts;
  pts.reserve(rows * cols);
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t c = 0; c < cols; ++c) {
      pts.push_back({static_cast<double>(c) * spacing, static_cast<double>(r) * spacing});
    }
  }
  return GraphProblem::from_points("grid_" + std::to_string(rows) + "x" + std::to_string(cols),
                                   std::move(pts));
}

}  // namespace tsp
}  // namespace ethorithm
