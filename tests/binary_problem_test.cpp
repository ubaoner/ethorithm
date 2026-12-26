#include "ethorithm/problems/binary_problem.hpp"

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>

using ethorithm::BinaryProblem;

namespace {

// The message of the std::invalid_argument that f throws, or "" if it does not throw one.
template <class F>
std::string refusal(F f) {
  try {
    f();
  } catch (const std::invalid_argument& e) {
    return e.what();
  }
  return "";
}

}  // namespace

TEST(BinaryProblem, HoldsNameSizeAndScore) {
  const BinaryProblem p("count", 3, [](const BinaryProblem::Choices& x) { return double(x[0] + x[1] + x[2]); });
  EXPECT_EQ(p.name(), "count");
  EXPECT_EQ(p.size(), 3u);
  EXPECT_EQ(p.evaluate({1, 0, 1}), 2.0);
}

TEST(BinaryProblem, SizeLimits) {
  const auto zero = [](const BinaryProblem::Choices&) { return 0.0; };
  EXPECT_NO_THROW(BinaryProblem("one", 1, zero));
  EXPECT_NO_THROW(BinaryProblem("most", BinaryProblem::MAX_SIZE, zero));
  EXPECT_THROW(BinaryProblem("none", 0, zero), std::invalid_argument);
  EXPECT_THROW(BinaryProblem("too many", BinaryProblem::MAX_SIZE + 1, zero), std::invalid_argument);
  EXPECT_THROW(BinaryProblem("no score", 3, nullptr), std::invalid_argument);
}

TEST(BinaryProblem, EvaluateChecksItsChoices) {
  const BinaryProblem p("zero", 2, [](const BinaryProblem::Choices&) { return 0.0; });
  EXPECT_THROW(p.evaluate({1}), std::invalid_argument);
  EXPECT_THROW(p.evaluate({1, 0, 1}), std::invalid_argument);
  EXPECT_THROW(p.evaluate({1, 2}), std::invalid_argument);
}

TEST(BinaryProblem, MessagesNameTheField) {
  const auto zero = [](const BinaryProblem::Choices&) { return 0.0; };
  EXPECT_EQ(refusal([&] { BinaryProblem("none", 0, zero); }).rfind("size", 0), 0u);
  EXPECT_EQ(refusal([] { BinaryProblem("no score", 3, nullptr); }).rfind("score", 0), 0u);
  const BinaryProblem p("zero", 2, zero);
  EXPECT_EQ(refusal([&] { p.evaluate({1}); }).rfind("choices", 0), 0u);
  EXPECT_EQ(refusal([&] { p.evaluate({1, 2}); }).rfind("choices", 0), 0u);
}
