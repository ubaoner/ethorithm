// Teaches: run ants on a tour, then check their answer against the proven optimum.
#include <ethorithm/ethorithm.hpp>
#include <iostream>

int main() {
  const auto map = ethorithm::tsp::random(30, 7);  // 30 stops, seed 7
  ethorithm::Aco ants;
  ants.initialize(map, {}, 42);
  for (int round = 0; round < 100; ++round) ants.step();

  ethorithm::exact::BranchAndBound solver(map, ethorithm::heuristics::nearest_neighbour(map));
  while (!solver.done()) solver.run(2000);
  std::cout << "ants: " << ants.best().fitness << "  proven optimum: " << solver.best_length() << "\n";

  const double gap = ants.best().fitness - solver.best_length();
  return gap >= -1e-9 && gap <= 0.05 * solver.best_length() ? 0 : 1;
}
