// Place three playgrounds: a bee colony looks for the places that make the average walk from a home shortest, and
// k-means gives a simple rule to compare with.
#include <ethorithm/ethorithm.hpp>

#include <iostream>

int main() {
  const auto homes = ethorithm::make_town(300, 5, 4.0, 1);  // 300 homes in 5 clusters, 4 x 4 km
  ethorithm::Abc hive;
  hive.initialize(ethorithm::placement_problem(homes, 3), {}, 1);
  const auto start = hive.population();  // keep the snapshot: channel() points into it
  const auto& sources = start.channel("food_fitness")->data;
  double average = 0.0;
  for (const double km : sources) average += km / static_cast<double>(sources.size());
  for (int step = 0; step < 150; ++step) hive.step();

  const auto layout = ethorithm::heuristics::kmeans_placement(homes, 3, 1);
  const double rule = ethorithm::placement_trips(homes, layout).average;
  const double found = hive.best().fitness;
  std::cout << "average walk: hive " << 1000 * found << " m, k-means " << 1000 * rule << " m\n";
  std::cout << (found < rule ? "The hive's is shorter.\n" : found > rule ? "The k-means one is shorter.\n"
                                                                         : "They are equally long.\n");
  return found < average ? 0 : 1;  // the hive must have improved on its random start
}
