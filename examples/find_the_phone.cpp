// Find a phone in the mountains by its signal: a particle swarm follows what it measures, and a lane by lane sweep,
// which does not, shows how many measurements that saves.
#include <ethorithm/ethorithm.hpp>

#include <cmath>
#include <iostream>

int main() {
  static constexpr double PHONE_X = 3.1, PHONE_Y = 2.7;  // km
  static constexpr double CLOSE_ENOUGH = 25.0;          // m
  const auto metres_away = [](double x, double y) { return 1000 * std::hypot(x - PHONE_X, y - PHONE_Y); };

  const auto terrain = ethorithm::make_terrain(1);  // 4 x 4 km with 3 ridges
  const auto problem = ethorithm::signal_search_problem(terrain, PHONE_X, PHONE_Y);

  ethorithm::Pso swarm;
  swarm.initialize(problem, {}, 1);
  const auto swarm_away = [&] { return metres_away(swarm.best().position[0], swarm.best().position[1]); };
  std::size_t swarm_needs = 0;  // measurements until its best place is close enough
  for (int step = 0; step < 100; ++step) {
    swarm.step();
    if (swarm_needs == 0 && swarm_away() <= CLOSE_ENOUGH) swarm_needs = swarm.evaluations();
  }
  std::cout << "swarm: " << swarm_away() << " m from the phone after " << swarm.evaluations() << " measurements\n";
  if (swarm_away() > CLOSE_ENOUGH) {
    std::cout << "That is too far away.\n";
    return 1;
  }

  // 114 lanes with 114 points each are 35 m apart, so that no place is further than 25 m from one of them.
  const auto sweep = ethorithm::heuristics::lane_sweep(problem, 114, 114);
  std::size_t sweep_needs = 0;
  for (std::size_t i = 0; i < sweep.points.size() && sweep_needs == 0; ++i) {
    const auto& best = sweep.points[sweep.best_index[i]];
    if (metres_away(best.x, best.y) <= CLOSE_ENOUGH) sweep_needs = i + 1;
  }
  std::cout << "measurements to get within " << CLOSE_ENOUGH << " m: swarm " << swarm_needs << ", lane sweep "
            << sweep_needs << "\n";
  return sweep_needs > 0 ? 0 : 1;
}
