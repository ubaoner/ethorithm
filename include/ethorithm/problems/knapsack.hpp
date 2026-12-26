#ifndef ETHORITHM_PROBLEMS_KNAPSACK_HPP
#define ETHORITHM_PROBLEMS_KNAPSACK_HPP

#include <cstdint>
#include <optional>
#include <vector>

#include "ethorithm/problems/binary_problem.hpp"

namespace ethorithm {

// Heaviest parcel knapsack_problem accepts. It keeps every sum of weights exact.
constexpr std::int64_t MAX_PARCEL_WEIGHT = 1'000'000'000;

// What a load over the limit costs. A load exactly at the limit is not over it.
enum class Overweight {
  Worthless,       // every load over the limit costs 1; an empty van costs 0
  PenaltyPerUnit,  // penalty * (weight - limit) - value
};

// "Pack the van" (0/1 knapsack): choice i puts parcel i in the van. A load within the limit costs minus its value,
// so the cheapest one is the most valuable. Weights are whole numbers; for fractions, use a smaller unit.
//
// Under Worthless, all overweight loads look alike: with a tight limit most loads are overweight and the search has
// little to learn from. PenaltyPerUnit helps there, because a load that is closer to fitting costs less. With it,
// best() can be overweight until a better legal load is found.
//
// penalty: only with PenaltyPerUnit; finite and above 0. Left out, it is twice the largest value (1 if all values
// are 0), which keeps every overweight load worse than the best legal one. A penalty at or below the largest value
// may let an overweight load win. With a value above half the largest double, twice that value is infinity, and so is
// the cost of every overweight load under the default penalty.
//
// Throws std::invalid_argument, starting with the field's name, for: no parcels or more than
// BinaryProblem::MAX_SIZE; not one value per weight; a weight outside 0..MAX_PARCEL_WEIGHT; a value that is negative
// or not finite; values whose sum is not finite; a negative limit; a penalty that is not allowed.
BinaryProblem knapsack_problem(std::vector<std::int64_t> weights, std::vector<double> values, std::int64_t limit,
                               Overweight rule = Overweight::Worthless, std::optional<double> penalty = std::nullopt);

}  // namespace ethorithm

#endif  // ETHORITHM_PROBLEMS_KNAPSACK_HPP
