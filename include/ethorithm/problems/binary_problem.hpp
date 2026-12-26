#ifndef ETHORITHM_PROBLEMS_BINARY_PROBLEM_HPP
#define ETHORITHM_PROBLEMS_BINARY_PROBLEM_HPP

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace ethorithm {

// n yes/no choices and a score to minimise. To maximise something, return its negative.
class BinaryProblem {
 public:
  using Choices = std::vector<std::uint8_t>;  // one entry per choice: 1 yes, 0 no
  using Score = std::function<double(const Choices&)>;
  static constexpr std::size_t MAX_SIZE = 10000;  // population() copies every choice of every agent as doubles

  // Throws std::invalid_argument for a size of 0 or above MAX_SIZE, or an empty score.
  BinaryProblem(std::string name, std::size_t size, Score score);

  const std::string& name() const { return name_; }
  std::size_t size() const { return size_; }

  // Throws std::invalid_argument unless there are size() choices, each 0 or 1.
  double evaluate(const Choices& choices) const;

 private:
  std::string name_;
  std::size_t size_;
  Score score_;
};

}  // namespace ethorithm

#endif  // ETHORITHM_PROBLEMS_BINARY_PROBLEM_HPP
