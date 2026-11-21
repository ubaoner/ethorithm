#include <iostream>
#include <stdexcept>

#include <ethorithm/ethorithm.hpp>

// Invalid parameters must surface as a catchable exception under WebAssembly.
int main() {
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
