#include "ethorithm/problems/knapsack.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

#include "detail/knapsack_data.hpp"

namespace ethorithm {

namespace {

constexpr double OVERWEIGHT_COST = 1.0;  // above the 0 of an empty van

double default_penalty(const std::vector<double>& values) {
  const double largest = *std::max_element(values.begin(), values.end());
  // Unloading at most one parcel per excess unit makes a load legal, and no parcel is worth more than the largest
  // value: any penalty above that keeps every overweight load worse than the best legal one.
  return largest > 0.0 ? 2.0 * largest : 1.0;
}

}  // namespace

namespace detail {

void check_knapsack(const std::vector<std::int64_t>& weights, const std::vector<double>& values, std::int64_t limit) {
  if (weights.empty() || weights.size() > BinaryProblem::MAX_SIZE)
    throw std::invalid_argument("weights must hold between 1 and " + std::to_string(BinaryProblem::MAX_SIZE) +
                                " parcels");
  if (values.size() != weights.size()) throw std::invalid_argument("values must hold one value per weight");
  for (const std::int64_t weight : weights) {
    if (weight < 0 || weight > MAX_PARCEL_WEIGHT)
      throw std::invalid_argument("weights must each be between 0 and " + std::to_string(MAX_PARCEL_WEIGHT));
  }
  double total = 0.0;
  for (const double value : values) {
    if (!std::isfinite(value) || value < 0.0)
      throw std::invalid_argument("values must each be finite and not negative");
    total += value;
  }
  if (!std::isfinite(total)) throw std::invalid_argument("values must have a finite sum");
  if (limit < 0) throw std::invalid_argument("limit must not be negative");
}

}  // namespace detail

BinaryProblem knapsack_problem(std::vector<std::int64_t> weights, std::vector<double> values, std::int64_t limit,
                               Overweight rule, std::optional<double> penalty) {
  detail::check_knapsack(weights, values, limit);
  if (penalty) {
    if (rule != Overweight::PenaltyPerUnit)
      throw std::invalid_argument("penalty is only used with Overweight::PenaltyPerUnit");
    if (!std::isfinite(*penalty) || *penalty <= 0.0)
      throw std::invalid_argument("penalty must be finite and above 0");
  }
  const double per_unit = penalty ? *penalty : default_penalty(values);
  const std::size_t parcels = weights.size();

  return BinaryProblem("knapsack", parcels,
                       [weights = std::move(weights), values = std::move(values), limit, rule,
                        per_unit](const BinaryProblem::Choices& x) {
                         std::int64_t weight = 0;
                         double value = 0.0;
                         for (std::size_t i = 0; i < x.size(); ++i) {
                           if (!x[i]) continue;
                           weight += weights[i];
                           value += values[i];
                         }
                         if (weight <= limit) return 0.0 - value;  // not -value: an empty van costs 0, not -0
                         if (rule == Overweight::Worthless) return OVERWEIGHT_COST;
                         return per_unit * static_cast<double>(weight - limit) - value;
                       });
}

}  // namespace ethorithm
