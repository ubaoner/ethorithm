// How good are the tours, and how long do they take? Prints a Markdown table; docs/benchmarks.md explains it.
//
//   tour_quality                                    random maps, about a minute
//   tour_quality --tsplib <file> --optimum <length> one TSPLIB map with a published best length
//
// Everything runs on one thread, one method after the other, so no method slows another down.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <ethorithm/ethorithm.hpp>

namespace {

using Clock = std::chrono::steady_clock;

constexpr std::size_t ROUNDS = 200;
constexpr ethorithm::Seed SEED = 42;         // for every run of every method
constexpr ethorithm::Seed MAPS_PER_SIZE = 5;  // tsp::random(n, 1) to tsp::random(n, 5)
constexpr std::size_t RESTARTS = 200;        // of MultiStart, for the reference only
constexpr double PROOF_SECONDS = 2.0;        // of branch-and-bound per map, for the reference only

struct Method {
  const char* label;
  const char* id;  // nullptr: the nearest-neighbour tour from stop 0
  bool polish;
};

constexpr Method METHODS[] = {
    {"nearest neighbour", nullptr, false}, {"`aco`", "aco", false},   {"`aco` + polish", "aco", true},
    {"`mmas`", "mmas", false},             {"`mmas` + polish", "mmas", true},
};
constexpr std::size_t METHOD_COUNT = sizeof(METHODS) / sizeof(METHODS[0]);

struct Result {
  ethorithm::Tour tour;
  double length = 0.0;
  double milliseconds = 0.0;
};

double seconds_since(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

// The time covers everything a caller waits for: setting up as well as the rounds.
Result run(const Method& method, const ethorithm::GraphProblem& map) {
  Result result;
  const auto start = Clock::now();
  if (method.id == nullptr) {
    result.tour = ethorithm::heuristics::nearest_neighbour(map);
  } else {
    ethorithm::Params params;
    if (method.polish) params.set("local_search", 1).set("neighbour_count", 10);
    const auto ants = ethorithm::make_graph(method.id);
    ants->initialize(map, params, SEED);
    for (std::size_t round = 0; round < ROUNDS; ++round) ants->step();
    for (const double stop : ants->best().position) result.tour.push_back(static_cast<std::size_t>(stop));
  }
  result.milliseconds = 1000.0 * seconds_since(start);
  result.length = map.tour_length(result.tour);
  return result;
}

std::vector<Result> run_all(const ethorithm::GraphProblem& map) {
  std::vector<Result> results;
  for (const Method& method : METHODS) results.push_back(run(method, map));
  return results;
}

// A processor needs a moment to reach full speed. Without this the first method timed would pay for it.
void warm_up() { run_all(ethorithm::tsp::random(20, 1)); }

struct Reference {
  double length;
  bool proven;  // branch-and-bound finished, so no tour is shorter
};

// The shortest tour anything finds: the methods themselves, MultiStart, then branch-and-bound from the best of them.
Reference find_reference(const ethorithm::GraphProblem& map, const std::vector<Result>& results) {
  ethorithm::heuristics::MultiStart restarts(map, SEED);
  restarts.run(RESTARTS);
  ethorithm::Tour best = restarts.best_tour();
  double length = map.tour_length(best);
  for (const Result& result : results) {
    if (result.length < length) {
      best = result.tour;
      length = result.length;
    }
  }
  ethorithm::exact::BranchAndBound search(map, best);
  const auto start = Clock::now();
  while (!search.done() && seconds_since(start) < PROOF_SECONDS) search.run(10);
  return {std::min(length, map.tour_length(search.best_tour())), search.done()};
}

// Sums over the maps of one size.
struct Totals {
  double gap[METHOD_COUNT] = {};
  double milliseconds[METHOD_COUNT] = {};

  void add(const std::vector<Result>& results, double reference) {
    for (std::size_t m = 0; m < METHOD_COUNT; ++m) {
      gap[m] += 100.0 * (results[m].length / reference - 1.0);
      milliseconds[m] += results[m].milliseconds;
    }
  }
};

void print_head() {
  std::printf("| Stops | Method | Mean gap | Gap is above | Mean time |\n");
  std::printf("|------:|--------|---------:|--------------|----------:|\n");
}

void print_rows(std::size_t stops, const Totals& totals, std::size_t maps, const std::string& above) {
  const double count = static_cast<double>(maps);
  for (std::size_t m = 0; m < METHOD_COUNT; ++m) {
    const double ms = totals.milliseconds[m] / count;
    // "+ 0.0" turns a rounding error just below zero into a plain 0.00.
    const double gap = std::round(totals.gap[m] / count * 100.0) / 100.0 + 0.0;
    std::printf("| %zu | %s | %.2f%% | %s | %.*f ms |\n", stops, METHODS[m].label, gap, above.c_str(),
                ms < 1.0 ? 3 : 0, ms);
  }
  std::fflush(stdout);
}

int random_maps() {
  warm_up();
  const auto start = Clock::now();
  std::printf("%d random maps per size, %zu rounds, seed %d, one thread.\n\n", static_cast<int>(MAPS_PER_SIZE), ROUNDS,
              static_cast<int>(SEED));
  print_head();
  std::size_t maps = 0;
  std::size_t proven = 0;
  for (const std::size_t stops : {20, 50, 100, 150}) {
    Totals totals;
    std::size_t proven_here = 0;
    for (ethorithm::Seed s = 1; s <= MAPS_PER_SIZE; ++s) {
      const auto map = ethorithm::tsp::random(stops, s);
      const std::vector<Result> results = run_all(map);
      const Reference reference = find_reference(map, results);
      totals.add(results, reference.length);
      proven_here += reference.proven ? 1 : 0;
    }
    const std::string above = proven_here == MAPS_PER_SIZE
                                  ? "optimum"
                                  : "best known (" + std::to_string(proven_here) + " of " +
                                        std::to_string(MAPS_PER_SIZE) + " proven)";
    print_rows(stops, totals, MAPS_PER_SIZE, above);
    maps += MAPS_PER_SIZE;
    proven += proven_here;
  }
  std::printf("\nReferences proven optimal: %zu of %zu. Whole run: %.0f s.\n", proven, maps, seconds_since(start));
  return 0;
}

int tsplib_map(const std::string& path, double optimum) {
  const auto map = ethorithm::tsplib::load(path);
  if (!map.is_symmetric()) {
    throw std::invalid_argument(path + ": the costs depend on the direction, and this benchmark needs symmetric ones");
  }
  warm_up();
  const std::vector<Result> results = run_all(map);
  for (const Result& result : results) {
    if (result.length < optimum * (1.0 - 1e-9)) {
      std::fprintf(stderr, "tour_quality: --optimum is wrong: a tour of length %.10g was found\n", result.length);
      return 1;
    }
  }
  std::printf("One TSPLIB map, %zu rounds, seed %d, one thread. Reference: the optimum given by --optimum, %.10g.\n\n",
              ROUNDS, static_cast<int>(SEED), optimum);
  Totals totals;
  totals.add(results, optimum);
  print_head();
  print_rows(map.size(), totals, 1, "given optimum");
  return 0;
}

// A finite number above 0, and nothing after it.
bool parse_length(const std::string& text, double& value) {
  std::istringstream in(text);
  in.imbue(std::locale::classic());
  return (in >> value) && in.peek() == std::istringstream::traits_type::eof() && std::isfinite(value) && value > 0.0;
}

int usage() {
  std::fprintf(stderr, "usage: tour_quality [--tsplib <file> --optimum <length>]\n");
  return 2;
}

}  // namespace

int main(int argc, char** argv) {
  std::string path;
  double optimum = 0.0;
  for (int i = 1; i < argc; i += 2) {
    const std::string option = argv[i];
    if (i + 1 == argc) return usage();
    const std::string value = argv[i + 1];
    if (option == "--tsplib" && path.empty() && !value.empty()) {
      path = value;
    } else if (option != "--optimum" || optimum > 0.0 || !parse_length(value, optimum)) {
      return usage();
    }
  }
  if (path.empty() != (optimum == 0.0)) return usage();
  try {
    return path.empty() ? random_maps() : tsplib_map(path, optimum);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "tour_quality: %s\n", e.what());
    return 1;
  }
}
