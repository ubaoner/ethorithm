#ifndef ETHORITHM_PROBLEMS_TSP_HPP
#define ETHORITHM_PROBLEMS_TSP_HPP

#include <cstddef>

#include "ethorithm/problems/graph_problem.hpp"
#include "ethorithm/rng.hpp"

namespace ethorithm {
namespace tsp {

// All of them throw std::invalid_argument for bad arguments and for more than GraphProblem::MAX_COMPUTED_SIZE points.

// n uniform points in [0,width]x[0,height]. n >= 3, width/height > 0 and finite.
GraphProblem random(std::size_t n, Seed seed, double width = 10.0, double height = 10.0);

// n points evenly spaced on a circle. n >= 3, radius > 0 and finite.
GraphProblem circle(std::size_t n, double radius = 5.0);

// rows x cols lattice. rows*cols >= 3, spacing > 0 and finite.
GraphProblem grid(std::size_t rows, std::size_t cols, double spacing = 1.0);

}  // namespace tsp
}  // namespace ethorithm

#endif  // ETHORITHM_PROBLEMS_TSP_HPP
