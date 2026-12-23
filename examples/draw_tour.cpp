// Teaches: compare a greedy tour, the ants' tour and the proven optimum, drawn as an SVG.
#include <ethorithm/ethorithm.hpp>
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

namespace {

constexpr int PANEL = 320;    // three panels make the 960 px width
constexpr int HEIGHT = 390;
constexpr double SCALE = 28;  // px per map unit: the 10 x 10 map is 280 px square
constexpr int LEFT = 20;      // map offset inside its panel
constexpr int TOP = 44;

void text(std::ostream& svg, int x, int y, int size, const std::string& words) {
  svg << "<text x=\"" << x << "\" y=\"" << y << "\" font-size=\"" << size << "\">" << words
      << "</text>\n";
}

void panel(std::ostream& svg, int index, const std::string& title, const ethorithm::GraphProblem& map,
           const ethorithm::Tour& tour, double optimum) {
  const int x0 = index * PANEL;
  const int centre = x0 + PANEL / 2;
  const auto px = [&](std::size_t i) { return x0 + LEFT + SCALE * map.points()[i].x; };
  const auto py = [&](std::size_t i) { return TOP + SCALE * map.points()[i].y; };

  text(svg, centre, 28, 18, title);
  svg << "<polygon fill=\"none\" stroke=\"#0969da\" stroke-width=\"2\" points=\"";
  for (std::size_t i : tour) svg << px(i) << ',' << py(i) << ' ';
  svg << "\"/>\n";
  for (std::size_t i = 0; i < map.size(); ++i) {
    svg << "<circle cx=\"" << px(i) << "\" cy=\"" << py(i) << "\" r=\"4\"/>\n";
  }

  const double length = map.tour_length(tour);
  // Clamped so that rounding noise never prints as "-0.0%".
  const double above = std::max(0.0, 100.0 * (length / optimum - 1.0));
  std::ostringstream length_words, gap_words;
  length_words << std::fixed << std::setprecision(2) << "length " << length;
  gap_words << std::fixed << std::setprecision(1) << above << "% above optimum";
  text(svg, centre, TOP + 312, 16, length_words.str());
  text(svg, centre, TOP + 334, 16, gap_words.str());
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: example_draw_tour <output.svg>\n";
    return 2;
  }
  const auto map = ethorithm::tsp::random(30, 7);  // the same map as solve_tour
  const auto greedy = ethorithm::heuristics::nearest_neighbour(map);

  ethorithm::Aco ants;
  ants.initialize(map, {}, 42);
  for (int round = 0; round < 100; ++round) ants.step();
  const auto ant_best = ants.best().position;
  const ethorithm::Tour ant_tour(ant_best.begin(), ant_best.end());

  ethorithm::exact::BranchAndBound solver(map, greedy);
  while (!solver.done()) solver.run(2000);
  const double optimum = solver.best_length();

  std::ostringstream svg;
  svg << std::fixed << std::setprecision(1);
  svg << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" << 3 * PANEL << "\" height=\"" << HEIGHT
      << "\" viewBox=\"0 0 " << 3 * PANEL << ' ' << HEIGHT << "\">\n"
      << "<rect width=\"100%\" height=\"100%\" fill=\"#ffffff\"/>\n"
      << "<g fill=\"#1f2328\" font-family=\"sans-serif\" text-anchor=\"middle\">\n";
  panel(svg, 0, "Nearest neighbour", map, greedy, optimum);
  panel(svg, 1, "Ants, 100 rounds", map, ant_tour, optimum);
  panel(svg, 2, "Proven optimum", map, solver.best_tour(), optimum);
  svg << "</g>\n</svg>\n";

  // Binary, so line endings are the same on every platform.
  std::ofstream out(argv[1], std::ios::binary);
  out << svg.str();
  out.close();
  if (!out) {
    std::cerr << "could not write " << argv[1] << "\n";
    return 1;
  }
}
