#include <iostream>
#include <string_view>

#include <ethorithm/ethorithm.hpp>
#include <ethorithm/version.hpp>

namespace {
class PhasePrinter : public ethorithm::Observer {
 public:
  void on_phase(std::string_view phase, const ethorithm::OptimizerBase&) override {
    ++phase_count_;
    if (phase_count_ <= 3) std::cout << "phase: " << phase << "\n";
  }

 private:
  int phase_count_ = 0;
};
}  // namespace

int main() {
  auto pso = ethorithm::make_continuous("pso");
  PhasePrinter printer;
  pso->set_observer(&printer);
  pso->initialize(ethorithm::benchmarks::sphere(), ethorithm::Params{}, 42);
  for (int i = 0; i < 50; ++i) pso->step();
  const double fitness = pso->best().fitness;
  std::cout << "ethorithm best fitness after 50 steps: " << fitness << "\n";
  if (fitness >= 1e-3) return 1;

  // v0.4.0: tour baselines and the exact branch-and-bound on a small tour.
  const auto tour = ethorithm::tsp::circle(10);
  ethorithm::heuristics::MultiStart ms(tour, 1);
  ms.run(4);
  ethorithm::exact::BranchAndBound bnb(tour, ms.best_tour());
  bnb.run(1000);
  std::cout << "tour proven: " << bnb.done() << ", length " << bnb.best_length() << "\n";
  return bnb.done() ? 0 : 1;
}
