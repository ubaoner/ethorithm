#include <iostream>
#include <stdexcept>

#include <ethorithm/ethorithm.hpp>

// Invalid parameters must surface as a catchable exception under WebAssembly, and the v0.4.0 tour
// baselines and exact solver must run there.
int main() {
  const auto tour = ethorithm::tsp::random(20, 3);
  ethorithm::heuristics::MultiStart ms(tour, 1);
  ms.run(8);
  ethorithm::exact::BranchAndBound bnb(tour, ms.best_tour());
  bnb.run(100000);
  if (!bnb.done() || bnb.best_length() > ms.best_length()) {
    std::cout << "branch-and-bound did not finish\n";
    return 1;
  }
  std::cout << "proven 20-stop tour: " << bnb.best_length() << "\n";
  auto pso = ethorithm::make_continuous("pso");
  try {
    pso->initialize(ethorithm::benchmarks::sphere(), ethorithm::Params().set("bogus", 1), 1);
  } catch (const std::invalid_argument& e) {
    std::cout << "caught invalid_argument: " << e.what() << "\n";
    return 0;
  }
  std::cout << "no exception thrown\n";
  return 1;
}
