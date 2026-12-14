// Loads the walking-distance matrices in tests/data (n, then n*n costs) as GraphProblems.
#ifndef ETHORITHM_TESTS_SUPPORT_FIXTURES_HPP
#define ETHORITHM_TESTS_SUPPORT_FIXTURES_HPP

#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "ethorithm/problems/graph_problem.hpp"

namespace ethorithm_test {

inline ethorithm::GraphProblem load_matrix_fixture(const std::string& file) {
  const std::string path = std::string(ETHORITHM_TEST_DATA_DIR) + "/" + file;
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open fixture " + path);
  std::size_t n = 0;
  in >> n;
  std::vector<double> cost(n * n);
  for (double& c : cost) in >> c;
  if (!in) throw std::runtime_error("truncated fixture " + path);
  // Points are not used by tour costs; place the stops on a circle.
  std::vector<ethorithm::Point2> pts;
  for (std::size_t i = 0; i < n; ++i) {
    const double a = 6.283185307179586 * static_cast<double>(i) / static_cast<double>(n);
    pts.push_back({std::cos(a), std::sin(a)});
  }
  return ethorithm::GraphProblem(file, pts, cost);
}

}  // namespace ethorithm_test

#endif  // ETHORITHM_TESTS_SUPPORT_FIXTURES_HPP
