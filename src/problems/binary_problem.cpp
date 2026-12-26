#include "ethorithm/problems/binary_problem.hpp"

#include <stdexcept>
#include <string>
#include <utility>

namespace ethorithm {

BinaryProblem::BinaryProblem(std::string name, std::size_t size, Score score)
    : name_(std::move(name)), size_(size), score_(std::move(score)) {
  if (size_ == 0 || size_ > MAX_SIZE)
    throw std::invalid_argument("size must be between 1 and " + std::to_string(MAX_SIZE));
  if (!score_) throw std::invalid_argument("score must not be empty");
}

double BinaryProblem::evaluate(const Choices& choices) const {
  if (choices.size() != size_) throw std::invalid_argument("choices size must equal size");
  for (const std::uint8_t choice : choices) {
    if (choice > 1) throw std::invalid_argument("choices must each be 0 or 1");
  }
  return score_(choices);
}

}  // namespace ethorithm
