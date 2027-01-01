#include <cstddef>
#include <cstdint>
#include <iostream>
#include <sstream>
#include <string_view>
#include <vector>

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
  if (!bnb.done()) return 1;

  // v0.5.0: MAX-MIN ants on the same tour, and a map in the TSPLIB format.
  ethorithm::Mmas ants;
  ants.initialize(tour, {}, 1);
  for (int round = 0; round < 10; ++round) ants.step();
  std::cout << "mmas: " << ants.best().fitness << "\n";
  if (ants.best().fitness < bnb.best_length() - 1e-9 || ants.best().fitness > 1.1 * bnb.best_length()) return 1;
  std::istringstream file(
      "TYPE: TSP\nDIMENSION: 4\nEDGE_WEIGHT_TYPE: EUC_2D\nNODE_COORD_SECTION\n1 0 0\n2 3 0\n3 3 4\n4 0 4\nEOF\n");
  const auto map = ethorithm::tsplib::read(file);
  std::cout << "tsplib: " << map.size() << " stops, length " << map.tour_length({0, 1, 2, 3}) << "\n";
  if (map.tour_length({0, 1, 2, 3}) != 14.0) return 1;

  // v0.6.0: the genetic algorithm and the bee colony improve on their first random points.
  for (const char* id : {"ga", "abc"}) {
    auto optimizer = ethorithm::make_continuous(id);
    optimizer->initialize(ethorithm::benchmarks::sphere(), {}, 1);
    const double start = optimizer->best().fitness;
    for (int i = 0; i < 20; ++i) optimizer->step();
    std::cout << id << ": " << start << " -> " << optimizer->best().fitness << "\n";
    if (!(optimizer->best().fitness < start)) return 1;
  }

  // v0.9.0: a genetic algorithm for yes/no problems packs the best load of a van, and the exact solver proves it.
  const std::vector<std::int64_t> weights = {12, 7, 11, 8, 9, 6, 14, 3, 10, 5, 13, 4};
  const std::vector<double> values = {24, 13, 23, 15, 16, 11, 28, 5, 19, 9, 27, 7};
  auto packer = ethorithm::make_binary("ga_binary");
  packer->initialize(ethorithm::knapsack_problem(weights, values, 50), {}, 1);
  for (int i = 0; i < 100; ++i) packer->step();
  const auto load = ethorithm::exact::solve_knapsack(weights, values, 50);
  std::cout << "van: " << -packer->best().fitness << ", proven best " << load.value << "\n";
  if (packer->best().fitness != -102.0 || load.value != 102.0 || !load.proven) return 1;

  // v0.10.0: the trips of three homes to two stations. The middle one is 5 km from both.
  const auto trips = ethorithm::placement_trips({{0, 0}, {3, 4}, {6, 8}}, {0, 0, 6, 8});
  std::cout << "trips: average " << trips.average << " km, longest " << trips.longest << " km\n";
  if (trips.nearest != std::vector<std::size_t>{0, 0, 1} || trips.longest != 5.0) return 1;
  if (trips.average < 1.666 || trips.average > 1.667) return 1;

  // Signal search: the same made-up terrain on every platform, and a swarm that finds the phone on it.
  const auto terrain = ethorithm::make_terrain(1);
  const double height = terrain.heights_m[64 * 129 + 64];
  ethorithm::Pso swarm;
  swarm.initialize(ethorithm::signal_search_problem(terrain, 3.1, 2.7), {}, 1);
  for (int i = 0; i < 100; ++i) swarm.step();
  const auto sweep = ethorithm::heuristics::lane_sweep(ethorithm::signal_search_problem(terrain, 3.1, 2.7), 10, 10);
  std::cout << "terrain: " << height << " m, swarm " << swarm.best().fitness << " dB, sweep "
            << sweep.best_values.back() << " dB\n";
  if (height != 133.59702833524491 || swarm.best().fitness > 28.0 || sweep.points.size() != 100) return 1;
  return 0;
}
