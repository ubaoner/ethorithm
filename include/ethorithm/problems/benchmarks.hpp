#ifndef ETHORITHM_PROBLEMS_BENCHMARKS_HPP
#define ETHORITHM_PROBLEMS_BENCHMARKS_HPP

#include <cstddef>
#include <string>
#include <vector>

#include "ethorithm/problems/continuous_problem.hpp"

namespace ethorithm {
namespace benchmarks {

constexpr std::size_t MAX_DIMS = 1'000'000;

// All of them throw std::invalid_argument for dims == 0 or above MAX_DIMS.
ContinuousProblem sphere(std::size_t dims = 2);
ContinuousProblem rastrigin(std::size_t dims = 2);
ContinuousProblem ackley(std::size_t dims = 2);
ContinuousProblem rosenbrock(std::size_t dims = 2);
ContinuousProblem himmelblau();  // 2D only
ContinuousProblem schwefel(std::size_t dims = 2);

std::vector<std::string> names();

// Throws std::invalid_argument for an unknown name, dims == 0 or above MAX_DIMS, or himmelblau with dims != 2.
ContinuousProblem by_name(const std::string& name, std::size_t dims = 2);

}  // namespace benchmarks
}  // namespace ethorithm

#endif  // ETHORITHM_PROBLEMS_BENCHMARKS_HPP
