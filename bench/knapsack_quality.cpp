// How often does ga_binary pack the best load of a van? Prints a Markdown table; docs/benchmarks.md explains it.
//
//   knapsack_quality    random vans, a few seconds
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#include <ethorithm/ethorithm.hpp>

namespace {

using Clock = std::chrono::steady_clock;

constexpr std::size_t GENERATIONS = 200;
constexpr ethorithm::Seed VANS = 5;   // per size, from Rng(1) to Rng(5)
constexpr ethorithm::Seed SEEDS = 20;  // runs per van, limit and rule: 1 to 20

struct Van {
  std::vector<std::int64_t> weights;
  std::vector<double> values;
  std::int64_t total = 0;  // weight of all parcels
};

Van random_van(std::size_t parcels, ethorithm::Seed seed) {
  ethorithm::Rng rng(seed);
  Van van;
  for (std::size_t i = 0; i < parcels; ++i) {
    van.weights.push_back(1 + static_cast<std::int64_t>(rng.uniform_index(30)));
    van.values.push_back(1.0 + static_cast<double>(rng.uniform_index(50)));
    van.total += van.weights.back();
  }
  return van;
}

// Sums over the runs of one row.
struct Totals {
  std::size_t runs = 0;
  std::size_t legal = 0;               // runs whose best load fits
  std::vector<std::size_t> first_best;  // of each run that reached the proven best: the generation it first did
};

void run(const Van& van, std::int64_t limit, ethorithm::Overweight rule, double best_value, ethorithm::Seed seed,
         Totals& totals) {
  ethorithm::Params params;
  params.set("mutation_rate", 1.0 / static_cast<double>(van.weights.size()));
  ethorithm::GaBinary ga;
  ga.initialize(ethorithm::knapsack_problem(van.weights, van.values, limit, rule), params, seed);
  // Under the default penalty and under `worthless`, only a legal load can cost as little as this.
  const double target = 0.0 - best_value;
  bool reached = false;
  for (std::size_t generation = 0; generation <= GENERATIONS; ++generation) {
    if (generation > 0) ga.step();
    if (!reached && ga.best().fitness <= target) {
      reached = true;
      totals.first_best.push_back(generation);
    }
  }
  const std::vector<double> picks = ga.best().position;
  std::int64_t weight = 0;
  for (std::size_t i = 0; i < picks.size(); ++i) {
    if (picks[i] == 1.0) weight += van.weights[i];
  }
  ++totals.runs;
  if (weight <= limit) ++totals.legal;
}

// The middle generation, or the average of the two middle ones; "-" if no run reached the best.
std::string median(std::vector<std::size_t> generations) {
  if (generations.empty()) return "-";
  std::sort(generations.begin(), generations.end());
  const std::size_t middle = generations.size() / 2;
  if (generations.size() % 2 == 1) return std::to_string(generations[middle]);
  const std::size_t sum = generations[middle - 1] + generations[middle];
  return std::to_string(sum / 2) + (sum % 2 == 1 ? ".5" : "");
}

void print_row(std::size_t parcels, int percent, const char* rule, const Totals& totals) {
  std::printf("| %zu | %d%% | %s | %zu | %zu | %s |\n", parcels, percent, rule, totals.first_best.size(), totals.legal,
              median(totals.first_best).c_str());
  std::fflush(stdout);
}

void benchmark() {
  const auto start = Clock::now();
  std::printf("%d vans per size, seeds 1 to %d, %zu generations: %d runs per row.\n\n", static_cast<int>(VANS),
              static_cast<int>(SEEDS), GENERATIONS, static_cast<int>(VANS * SEEDS));
  std::printf("| Parcels | Limit | Rule | Reached the best | Found a legal load | Median generation |\n");
  std::printf("|---:|---:|---|---:|---:|---:|\n");
  for (const std::size_t parcels : {20, 50}) {
    for (const int percent : {50, 5}) {
      for (const auto rule : {ethorithm::Overweight::Worthless, ethorithm::Overweight::PenaltyPerUnit}) {
        Totals totals;
        for (ethorithm::Seed s = 1; s <= VANS; ++s) {
          const Van van = random_van(parcels, s);
          const std::int64_t limit = van.total * percent / 100;  // rounded down
          const double best = ethorithm::exact::solve_knapsack(van.weights, van.values, limit).value;
          for (ethorithm::Seed seed = 1; seed <= SEEDS; ++seed) run(van, limit, rule, best, seed, totals);
        }
        print_row(parcels, percent, rule == ethorithm::Overweight::Worthless ? "worthless" : "penalty", totals);
      }
    }
  }
  std::printf("\nWhole run: %.1f s.\n", std::chrono::duration<double>(Clock::now() - start).count());
}

}  // namespace

int main() {
  try {
    benchmark();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "knapsack_quality: %s\n", e.what());
    return 1;
  }
  return 0;
}
