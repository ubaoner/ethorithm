#ifndef ETHORITHM_PROBLEMS_GRAPH_PROBLEM_HPP
#define ETHORITHM_PROBLEMS_GRAPH_PROBLEM_HPP

#include <cstddef>
#include <string>
#include <vector>

namespace ethorithm {

struct Point2 {
  double x;
  double y;
};

// Permutation of node indices; closed (returns to the start).
using Tour = std::vector<std::size_t>;

// A complete weighted graph over 2D points, used for tour problems.
class GraphProblem {
 public:
  // The most points the library computes a cost matrix for: n*n doubles, 3.2 GB. A larger one must come from you.
  static constexpr std::size_t MAX_COMPUTED_SIZE = 20'000;

  // cost is n*n, row-major. Throws std::invalid_argument for fewer than 3 points,
  // non-finite points, a wrongly sized cost matrix, or negative / non-finite costs.
  GraphProblem(std::string name, std::vector<Point2> points, std::vector<double> cost);

  // Euclidean cost between points. Throws std::invalid_argument for fewer than 3 points or more than
  // MAX_COMPUTED_SIZE, non-finite points, and points so far apart that a distance is not finite.
  static GraphProblem from_points(std::string name, std::vector<Point2> points);

  const std::string& name() const { return name_; }
  std::size_t size() const { return points_.size(); }
  const std::vector<Point2>& points() const { return points_; }

  // Throws std::out_of_range for an invalid index.
  double cost(std::size_t from, std::size_t to) const;

  // The whole cost matrix, n*n row-major (cost(i, j) == costs()[i * n + j]).
  const std::vector<double>& costs() const { return cost_; }

  // True when cost(i, j) and cost(j, i) agree within a relative tolerance of 1e-9 for every pair,
  // whatever the scale of the costs. 0 agrees only with 0.
  bool is_symmetric() const;

  // Closed tour length. Throws std::invalid_argument if tour is not a permutation of [0, n).
  double tour_length(const Tour& tour) const;

 private:
  std::string name_;
  std::vector<Point2> points_;
  std::vector<double> cost_;
};

}  // namespace ethorithm

#endif  // ETHORITHM_PROBLEMS_GRAPH_PROBLEM_HPP
