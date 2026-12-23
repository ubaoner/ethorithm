// Teaches: plan a round trip that follows streets, and get the street path of every leg.
#include <ethorithm/ethorithm.hpp>
#include <cmath>
#include <iostream>
#include <vector>

int main() {
  // A 3x3 grid of junctions, 100 m apart. Node 0 is one corner, node 8 the opposite one.
  std::vector<ethorithm::Point2> nodes;
  std::vector<ethorithm::RoadEdge> streets;
  for (std::size_t i = 0; i < 9; ++i) {
    nodes.push_back({100.0 * static_cast<double>(i % 3), 100.0 * static_cast<double>(i / 3)});
    if (i % 3 < 2) streets.push_back({i, i + 1, 100.0});  // to the next column
    if (i < 6) streets.push_back({i, i + 3, 100.0});      // to the next row
  }
  const ethorithm::RoadNetwork net(nodes, streets);
  const std::vector<std::size_t> stops = {0, 2, 8, 6};  // the four corners
  const auto problem = net.tour_problem("corners", stops);

  ethorithm::Aco ants;
  ants.initialize(problem, {}, 1);
  for (int round = 0; round < 30; ++round) ants.step();

  // The best tour lists positions in `stops`; route() takes the same positions.
  const std::vector<double> tour = ants.best().position;
  for (std::size_t i = 0; i < tour.size(); ++i) {
    const auto from = static_cast<std::size_t>(tour[i]);
    const auto to = static_cast<std::size_t>(tour[(i + 1) % tour.size()]);
    std::cout << "stop " << stops[from] << " to " << stops[to] << ", via nodes:";
    for (std::size_t node : net.route(from, to)) std::cout << ' ' << node;
    std::cout << "\n";
  }
  std::cout << "length: " << ants.best().fitness << " m\n";
  return std::abs(ants.best().fitness - 800.0) < 1e-9 ? 0 : 1;
}
