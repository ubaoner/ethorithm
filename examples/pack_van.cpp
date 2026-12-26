// Pack the van: choose the parcels worth the most that fit, then check the load against the exact solver.
#include <ethorithm/ethorithm.hpp>

#include <cstdint>
#include <iostream>
#include <vector>

int main() {
  const std::vector<std::int64_t> weights = {12, 7, 11, 8, 9, 6, 14, 3, 10, 5, 13, 4};  // kg
  const std::vector<double> values = {24, 13, 23, 15, 16, 11, 28, 5, 19, 9, 27, 7};
  ethorithm::GaBinary ga;
  const auto params = ethorithm::Params().set("mutation_rate", 1.0 / 12);    // about 1 / number of parcels
  ga.initialize(ethorithm::knapsack_problem(weights, values, 50), params, 1);  // the van carries 50 kg
  for (int generation = 0; generation < 200; ++generation) ga.step();
  const auto best = ethorithm::exact::solve_knapsack(weights, values, 50);
  std::cout << "value: " << -ga.best().fitness << "  proven best: " << best.value << "\n";
  return -ga.best().fitness == 102 && best.value == 102 ? 0 : 1;
}
