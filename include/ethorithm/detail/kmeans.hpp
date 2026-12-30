#ifndef ETHORITHM_DETAIL_KMEANS_HPP
#define ETHORITHM_DETAIL_KMEANS_HPP

#include <cstddef>
#include <limits>
#include <vector>

#include "ethorithm/problems/graph_problem.hpp"
#include "ethorithm/rng.hpp"

namespace ethorithm {
namespace detail {

// Internal, not part of the public API: heuristics::kmeans_placement one start at a time, so that a caller such as the
// Python package can do something else in between.
class KmeansStarts {
 public:
  // Throws for the arguments kmeans_placement refuses.
  KmeansStarts(std::vector<Point2> homes, std::size_t stations, Seed seed, std::size_t starts);

  bool done() const { return left_ == 0; }
  void next();                         // one more start; only while not done()
  std::vector<double> layout() const;  // the best start's so far

 private:
  std::vector<Point2> homes_;
  std::size_t stations_;
  Rng rng_;
  std::size_t left_;
  std::vector<Point2> centres_;
  double squares_ = std::numeric_limits<double>::infinity();
};

}  // namespace detail
}  // namespace ethorithm

#endif  // ETHORITHM_DETAIL_KMEANS_HPP
