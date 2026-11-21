#ifndef ETHORITHM_PROBLEMS_CONTINUOUS_PROBLEM_HPP
#define ETHORITHM_PROBLEMS_CONTINUOUS_PROBLEM_HPP

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace ethorithm {

// A box-constrained minimisation problem over R^n.
class ContinuousProblem {
 public:
  using Objective = std::function<double(const std::vector<double>&)>;

  ContinuousProblem(std::string name, std::vector<double> lower, std::vector<double> upper,
                    Objective objective, std::vector<double> known_minimizer = {});

  const std::string& name() const { return name_; }
  std::size_t dimensions() const { return lower_.size(); }
  const std::vector<double>& lower() const { return lower_; }
  const std::vector<double>& upper() const { return upper_; }

  // Throws std::invalid_argument if x.size() != dimensions().
  double evaluate(const std::vector<double>& x) const;

  // Empty if unknown.
  const std::vector<double>& known_minimizer() const { return known_minimizer_; }

 private:
  std::string name_;
  std::vector<double> lower_;
  std::vector<double> upper_;
  Objective objective_;
  std::vector<double> known_minimizer_;
};

}  // namespace ethorithm

#endif  // ETHORITHM_PROBLEMS_CONTINUOUS_PROBLEM_HPP
