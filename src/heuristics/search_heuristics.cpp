#include "ethorithm/heuristics/search_heuristics.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "ethorithm/detail/checkpoint.hpp"

namespace ethorithm {
namespace heuristics {

namespace {

void check_problem(const ContinuousProblem& problem) {
  if (problem.dimensions() != 2)
    throw std::invalid_argument("problem must have 2 dimensions, not " + std::to_string(problem.dimensions()));
}

void check_count(const char* field, std::size_t count) {
  if (count == 0 || count > MAX_MEASUREMENTS)
    throw std::invalid_argument(std::string(field) + " must be between 1 and " + std::to_string(MAX_MEASUREMENTS));
}

// Measures places one after another.
class Search {
 public:
  Search(const ContinuousProblem& problem, std::size_t count) : problem_(problem) {
    trace_.points.reserve(count);
    trace_.values.reserve(count);
    trace_.best_values.reserve(count);
    trace_.best_index.reserve(count);
  }

  // The place is given in shares of the box, from 0 to 1.
  void measure(double x_share, double y_share) {
    detail::checkpoint();
    place_[0] = inside(0, x_share);
    place_[1] = inside(1, y_share);
    const double value = problem_.evaluate(place_);
    if (value < best_) {  // false for NaN
      best_ = value;
      best_index_ = trace_.values.size();
    }
    trace_.points.push_back({place_[0], place_[1]});
    trace_.values.push_back(value);
    trace_.best_values.push_back(best_);
    trace_.best_index.push_back(best_index_);
  }

  SearchTrace& trace() { return trace_; }

 private:
  double inside(std::size_t d, double share) const {
    const double lower = problem_.lower()[d];
    const double upper = problem_.upper()[d];
    return std::min(lower + share * (upper - lower), upper);  // the sum can be rounded up
  }

  const ContinuousProblem& problem_;
  std::vector<double> place_ = {0.0, 0.0};
  double best_ = std::numeric_limits<double>::infinity();
  std::size_t best_index_ = 0;
  SearchTrace trace_;
};

double middle(std::size_t part, std::size_t parts) {
  return (static_cast<double>(part) + 0.5) / static_cast<double>(parts);
}

}  // namespace

SearchTrace lane_sweep(const ContinuousProblem& problem, std::size_t lanes, std::size_t per_lane) {
  check_problem(problem);
  check_count("lanes", lanes);
  check_count("per_lane", per_lane);
  if (lanes > MAX_MEASUREMENTS / per_lane)
    throw std::invalid_argument("lanes times per_lane must be at most " + std::to_string(MAX_MEASUREMENTS));
  Search search(problem, lanes * per_lane);
  for (std::size_t lane = 0; lane < lanes; ++lane) {
    for (std::size_t k = 0; k < per_lane; ++k) {
      const std::size_t column = lane % 2 == 0 ? k : per_lane - 1 - k;  // every other lane goes back
      search.measure(middle(column, per_lane), middle(lane, lanes));
    }
  }
  return std::move(search.trace());
}

SearchTrace random_search(const ContinuousProblem& problem, std::size_t count, Seed seed) {
  check_problem(problem);
  check_count("count", count);
  Rng rng(seed);
  Search search(problem, count);
  for (std::size_t i = 0; i < count; ++i) {
    const double x = rng.uniform();
    const double y = rng.uniform();
    search.measure(x, y);
  }
  return std::move(search.trace());
}

}  // namespace heuristics
}  // namespace ethorithm
