#include "ethorithm/problems/continuous_problem.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace ethorithm {

ContinuousProblem::ContinuousProblem(std::string name, std::vector<double> lower,
                                     std::vector<double> upper, Objective objective,
                                     std::vector<double> known_minimizer)
    : name_(std::move(name)),
      lower_(std::move(lower)),
      upper_(std::move(upper)),
      objective_(std::move(objective)),
      known_minimizer_(std::move(known_minimizer)) {
  if (lower_.size() != upper_.size())
    throw std::invalid_argument("lower and upper bounds must have the same size");
  if (lower_.empty()) throw std::invalid_argument("dimensions must be at least 1");
  for (std::size_t i = 0; i < lower_.size(); ++i) {
    if (!std::isfinite(lower_[i]) || !std::isfinite(upper_[i]) ||
        !std::isfinite(upper_[i] - lower_[i]))
      throw std::invalid_argument("bounds must be finite with a finite range in dimension " +
                                  std::to_string(i));
    // Written so NaN bounds are rejected too.
    if (!(lower_[i] < upper_[i]))
      throw std::invalid_argument("lower bound must be less than upper bound in every dimension");
  }
  if (!objective_) throw std::invalid_argument("objective must not be empty");
  if (!known_minimizer_.empty() && known_minimizer_.size() != lower_.size())
    throw std::invalid_argument("known_minimizer size must equal dimensions");
  for (const double x : known_minimizer_) {
    if (!std::isfinite(x)) throw std::invalid_argument("known_minimizer must hold finite numbers");
  }
}

double ContinuousProblem::evaluate(const std::vector<double>& x) const {
  if (x.size() != lower_.size())
    throw std::invalid_argument("x size must equal dimensions");
  return objective_(x);
}

}  // namespace ethorithm
