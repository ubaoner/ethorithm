// Teaches: minimise your own function with a particle swarm, inside a box you choose.
#include <ethorithm/ethorithm.hpp>
#include <iostream>
#include <vector>

int main() {
  // The lowest point of this bowl is 0, at (3, -1).
  const ethorithm::ContinuousProblem bowl(
      "bowl", {-10.0, -10.0}, {10.0, 10.0}, [](const std::vector<double>& x) {
        return (x[0] - 3.0) * (x[0] - 3.0) + (x[1] + 1.0) * (x[1] + 1.0);
      });

  ethorithm::Pso swarm;
  swarm.initialize(bowl, {}, 1);  // default parameters, seed 1
  for (int i = 0; i < 100; ++i) swarm.step();

  const ethorithm::Solution best = swarm.best();
  std::cout << "best point: (" << best.position[0] << ", " << best.position[1]
            << ")  value: " << best.fitness << "\n";
  return best.fitness < 1e-3 ? 0 : 1;
}
