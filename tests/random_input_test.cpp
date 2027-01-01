// Random input from fixed seeds, good and bad. Every run must either throw a clear error or give a finite result that
// is inside the bounds, or a tour.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ethorithm/algorithms/ga_binary.hpp"
#include "ethorithm/bounds/held_karp_bound.hpp"
#include "ethorithm/exact/branch_and_bound.hpp"
#include "ethorithm/exact/knapsack_exact.hpp"
#include "ethorithm/exact/tsp_exact.hpp"
#include "ethorithm/heuristics/placement_heuristics.hpp"
#include "ethorithm/heuristics/search_heuristics.hpp"
#include "ethorithm/heuristics/tsp_heuristics.hpp"
#include "ethorithm/problems/knapsack.hpp"
#include "ethorithm/problems/placement.hpp"
#include "ethorithm/problems/road_network.hpp"
#include "ethorithm/problems/signal_search.hpp"
#include "ethorithm/problems/tsp.hpp"
#include "ethorithm/registry.hpp"

using namespace ethorithm;

namespace {

constexpr double INF = std::numeric_limits<double>::infinity();
constexpr double NOT_A_NUMBER = std::numeric_limits<double>::quiet_NaN();
constexpr double LARGEST = std::numeric_limits<double>::max();

struct Interrupted : std::runtime_error {
  Interrupted() : std::runtime_error("interrupted") {}
};

bool chance(Rng& rng, double p) { return rng.uniform() < p; }

template <class T>
T pick(Rng& rng, const std::vector<T>& from) {
  return from[rng.uniform_index(from.size())];
}

double odd_number(Rng& rng) {
  return pick<double>(rng, {0.0, -0.0, 1.0, -1.0, 0.5, 5e-324, -5e-324, 1e-300, 1e-16, 1e13, -1e13, 4294967296.0, 1e19,
                            1e300, -1e300, LARGEST, -LARGEST, INF, -INF, NOT_A_NUMBER});
}

// Most parameters inside their ranges, often at the ends; now and then one that is not. Large counts are rare, to keep
// the runs short.
Params random_params(Rng& rng, const ParamSchema& schema) {
  Params params;
  for (const ParamSpec& spec : schema) {
    const double dice = rng.uniform();
    if (dice < 0.4) continue;
    double value = rng.uniform(spec.min, spec.max);
    if (spec.type == ParamType::Integer) {
      value = std::floor(spec.min + (std::min(spec.max, spec.min + 30.0) - spec.min) * rng.uniform());
    }
    if (dice > 0.985) value = odd_number(rng);
    else if (dice > 0.98) value = spec.max + 1.0;
    else if (dice > 0.85 && (spec.type == ParamType::Real || spec.max <= 1000.0)) value = spec.max;
    else if (dice > 0.7) value = spec.min;
    params.set(spec.name, value);
  }
  if (chance(rng, 0.01)) params.set("no_such_parameter", 1.0);
  return params;
}

// Sometimes throws, at the start of a phase or after an iteration. Reads everything an observer may read.
class Meddler : public Observer {
 public:
  Meddler(Seed seed, double p) : rng_(seed), p_(p) {}
  void on_phase(std::string_view, const OptimizerBase& optimizer) override { meddle(optimizer); }
  void on_iteration_end(const OptimizerBase& optimizer) override { meddle(optimizer); }

 private:
  void meddle(const OptimizerBase& optimizer) {
    if (chance(rng_, 0.1)) {
      optimizer.population();
      optimizer.best();
    }
    if (chance(rng_, p_)) throw Interrupted();
  }
  Rng rng_;
  double p_;
};

// What an objective or score does with a number from 0 to 1 that depends on the point only.
class Mood {
 public:
  explicit Mood(Rng& rng) : kind_(rng.uniform_index(8)), rng_(rng.next_u64()) {}

  double of(double share) const {
    switch (kind_) {
      case 0: return share < 0.5 ? NOT_A_NUMBER : share;
      case 1: return NOT_A_NUMBER;
      case 2: return INF;
      case 3: return share < 0.3 ? -INF : share;
      case 4: return share < 0.5 ? LARGEST : -LARGEST;
      case 5: return 0.0;
      default: return std::sin(20.0 * share) + share;
    }
  }
  // For calls made by an optimizer: now and then one throws.
  double call(double share) {
    if (calm) return of(share);
    if (kind_ == 7 && chance(rng_, 0.02)) throw Interrupted();
    return of(share);
  }

  bool calm = false;

 private:
  std::size_t kind_;
  Rng rng_;
};

struct Tally {
  int accepted = 0;
  int refused = 0;
  // Otherwise the test would check little.
  void expect_both() const {
    EXPECT_GT(accepted, refused);
    EXPECT_GT(refused, 0);
  }
};

// False if the optimizer refused. Then it must have said why. Refused parameters leave the run before as it was;
// anything refused later leaves the optimizer not initialized.
template <class Problem>
bool start(Optimizer<Problem>& optimizer, const Problem& problem, const Params& params, Seed seed, Tally& tally) {
  bool good_params = true;
  try {
    resolve(optimizer.schema(), params);
  } catch (const std::invalid_argument&) {
    good_params = false;
  }
  const bool initialized_before = optimizer.initialized();
  const std::size_t iteration_before = optimizer.iteration();
  try {
    optimizer.initialize(problem, params, seed);
    ++tally.accepted;
    EXPECT_TRUE(good_params && optimizer.initialized());
    EXPECT_EQ(optimizer.iteration(), 0u);
    return true;
  } catch (const std::invalid_argument& e) {
    ++tally.refused;
    EXPECT_GT(std::string(e.what()).size(), 10u);
  } catch (const Interrupted&) {
    EXPECT_TRUE(good_params);
  }
  EXPECT_EQ(optimizer.initialized(), !good_params && initialized_before);
  EXPECT_EQ(optimizer.iteration(), good_params ? 0u : iteration_before);
  if (!optimizer.initialized()) {
    EXPECT_THROW(optimizer.step(), std::logic_error);
  }
  return false;
}

// Runs some iterations and calls check() after each, also after one that was interrupted.
template <class Check>
void run(OptimizerBase& optimizer, Rng& rng, const Check& check) {
  Meddler meddler(rng.next_u64(), chance(rng, 0.3) ? 0.05 : 0.0);
  optimizer.set_observer(&meddler);
  double best = INF;
  const std::size_t steps = rng.uniform_index(12);
  for (std::size_t k = 0; k <= steps; ++k) {
    if (chance(rng, 0.2)) optimizer.set_explain(!optimizer.explain());
    if (k > 0) {
      const std::size_t before = optimizer.iteration();
      try {
        optimizer.step();
        EXPECT_EQ(optimizer.iteration(), before + 1);
      } catch (const Interrupted&) {
      }
    }
    const Population population = optimizer.population();
    const Solution solution = optimizer.best();
    ASSERT_FALSE(std::isnan(solution.fitness));
    ASSERT_LE(solution.fitness, best) << "the best result got worse";
    best = solution.fitness;
    ASSERT_EQ(population.positions.size(), population.size() * population.dimensions);
    ASSERT_EQ(population.roles.size(), population.size());
    for (const auto role : population.roles) ASSERT_LT(role, population.role_names.size());
    for (const Channel& channel : population.channels) {
      const std::size_t rows = channel.scope == ChannelScope::Agent ? population.size() : 1;
      ASSERT_EQ(channel.data.size(), rows * channel.stride) << channel.name;
    }
    check(population, solution);
    if (::testing::Test::HasFatalFailure()) break;
  }
  optimizer.set_observer(nullptr);
}

// ---- Continuous problems ----

std::pair<std::vector<double>, std::vector<double>> random_bounds(Rng& rng) {
  const std::size_t dims = 1 + rng.uniform_index(4);
  std::vector<double> lower(dims);
  std::vector<double> upper(dims);
  for (std::size_t d = 0; d < dims; ++d) {
    const double scale = pick<double>(rng, {1.0, 1.0, 100.0, 1e-300, 1e-10, 1e150, 1e300, 8.9e307});
    lower[d] = scale * rng.uniform(-1.0, 1.0);
    upper[d] = scale;
    if (chance(rng, 0.1)) lower[d] = -scale;
    if (chance(rng, 0.05)) upper[d] = std::nextafter(lower[d], INF);  // the narrowest box there is
    if (chance(rng, 0.01)) lower[d] = odd_number(rng);
    if (chance(rng, 0.01)) upper[d] = odd_number(rng);
    if (chance(rng, 0.01)) std::swap(lower[d], upper[d]);
  }
  if (chance(rng, 0.01)) upper.pop_back();
  return {lower, upper};
}

void continuous_runs(const std::string& id, Seed seed) {
  Rng rng(seed);
  Tally tally;
  const auto optimizer = make_continuous(id);  // one for all, so that every run starts on another one's remains
  for (int round = 0; round < 400; ++round) {
    SCOPED_TRACE(id + ", round " + std::to_string(round));
    const auto bounds = random_bounds(rng);
    const std::vector<double>& lower = bounds.first;
    const std::vector<double>& upper = bounds.second;
    const auto mood = std::make_shared<Mood>(rng);
    bool outside = false;
    const auto objective = [&outside, mood, lower, upper](const std::vector<double>& x) {
      double share = 0.0;
      for (std::size_t d = 0; d < x.size(); ++d) {
        if (!(x[d] >= lower[d] && x[d] <= upper[d])) outside = true;  // also for NaN
        share += (x[d] - lower[d]) / (upper[d] - lower[d]) / static_cast<double>(x.size());
      }
      return mood->call(share);
    };
    std::unique_ptr<ContinuousProblem> problem;
    try {
      problem = std::make_unique<ContinuousProblem>("random", lower, upper, objective);
    } catch (const std::invalid_argument&) {
      ++tally.refused;
      continue;
    }
    if (start(*optimizer, *problem, random_params(rng, optimizer->schema()), rng.next_u64(), tally)) {
      const auto inside = [&](const std::vector<double>& x) {
        for (std::size_t i = 0; i < x.size(); ++i) {
          const std::size_t d = i % lower.size();
          if (!(x[i] >= lower[d] && x[i] <= upper[d])) return false;
        }
        return true;
      };
      run(*optimizer, rng, [&](const Population& population, const Solution& best) {
        ASSERT_TRUE(inside(population.positions));
        ASSERT_EQ(best.position.size(), lower.size());
        ASSERT_TRUE(inside(best.position));
        if (best.fitness < INF) {
          mood->calm = true;
          ASSERT_EQ(problem->evaluate(best.position), best.fitness);
          mood->calm = false;
        }
      });
    }
    ASSERT_FALSE(outside) << "the objective was asked about a point outside the bounds";
    if (::testing::Test::HasFatalFailure()) return;
  }
  tally.expect_both();
}

// ---- Tours ----

// Maps of every kind: real distances, one-way streets, stops in one place, legs priced to be avoided, legs for free.
GraphProblem random_map(Rng& rng, std::size_t largest) {
  const std::size_t n = chance(rng, 0.03) ? rng.uniform_index(3) : 3 + rng.uniform_index(largest - 2);
  std::vector<Point2> points(n);
  for (Point2& p : points) {
    p = {rng.uniform(0.0, 10.0), rng.uniform(0.0, 10.0)};
    if (chance(rng, 0.1)) p = points[0];
    if (chance(rng, 0.002)) p.x = odd_number(rng);
  }
  const std::size_t kind = rng.uniform_index(5);
  if (kind == 0) return GraphProblem::from_points("random", points);
  const double unit = pick<double>(rng, {1.0, 1.0, 1e-300, 1e150, 1e299});
  const double price = pick<double>(rng, {0.0, 1e6, 1e13, 1e54, 1e300, 1e308, LARGEST});
  std::vector<double> cost(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      if (i == j) continue;
      if (kind != 1 && j < i) {  // not for one-way streets
        cost[i * n + j] = cost[j * n + i];
        continue;
      }
      cost[i * n + j] = unit * std::hypot(points[i].x - points[j].x, points[i].y - points[j].y);
      if (!std::isfinite(cost[i * n + j])) cost[i * n + j] = 1.0;
      if (kind == 2 && chance(rng, 0.3)) cost[i * n + j] = price;
      if (kind == 3) cost[i * n + j] = price;
    }
  }
  if (n > 0 && chance(rng, 0.02)) cost[rng.uniform_index(cost.size())] = odd_number(rng);
  if (chance(rng, 0.01)) cost.push_back(1.0);
  return GraphProblem("random", points, cost);
}

template <class Number>
bool is_tour(const std::vector<Number>& tour, std::size_t n) {
  std::vector<Number> sorted = tour;
  std::sort(sorted.begin(), sorted.end());
  for (std::size_t i = 0; i < sorted.size(); ++i) {
    if (sorted[i] != static_cast<Number>(i)) return false;
  }
  return sorted.size() == n;
}

void graph_runs(const std::string& id, Seed seed) {
  Rng rng(seed);
  Tally tally;
  const auto optimizer = make_graph(id);
  for (int round = 0; round < 300; ++round) {
    SCOPED_TRACE(id + ", round " + std::to_string(round));
    std::unique_ptr<GraphProblem> problem;
    try {
      problem = std::make_unique<GraphProblem>(random_map(rng, 12));
    } catch (const std::invalid_argument&) {
      ++tally.refused;
      continue;
    }
    const std::size_t n = problem->size();
    if (!start(*optimizer, *problem, random_params(rng, optimizer->schema()), rng.next_u64(), tally)) continue;
    run(*optimizer, rng, [&](const Population& population, const Solution& best) {
      for (double x : population.positions) ASSERT_TRUE(std::isfinite(x));
      for (const Channel& channel : population.channels) {
        // Some limits and deposits can overflow along with the lengths, but nothing may be NaN.
        for (double x : channel.data) ASSERT_FALSE(std::isnan(x)) << channel.name;
      }
      if (best.fitness < INF || !best.position.empty()) {
        ASSERT_TRUE(is_tour(best.position, n));
        ASSERT_EQ(problem->tour_length(Tour(best.position.begin(), best.position.end())), best.fitness);
      }
      if (optimizer->iteration() == 0) return;
      const Channel* tours = population.channel("tour");
      ASSERT_NE(tours, nullptr);
      for (std::size_t a = 0; a < population.size(); ++a) {
        const auto row = tours->data.begin() + static_cast<std::ptrdiff_t>(a * n);
        ASSERT_TRUE(is_tour(std::vector<double>(row, row + static_cast<std::ptrdiff_t>(n)), n));
      }
    });
    if (::testing::Test::HasFatalFailure()) return;
  }
  tally.expect_both();
}

double shortest_by_trying_all(const GraphProblem& problem) {
  Tour tour(problem.size());
  std::iota(tour.begin(), tour.end(), std::size_t{0});
  double shortest = INF;
  do {
    shortest = std::min(shortest, problem.tour_length(tour));
  } while (std::next_permutation(tour.begin() + 1, tour.end()));
  return shortest;
}

}  // namespace

TEST(RandomInput, Pso) { continuous_runs("pso", 1); }
TEST(RandomInput, Ga) { continuous_runs("ga", 2); }
TEST(RandomInput, Abc) { continuous_runs("abc", 3); }
TEST(RandomInput, Aco) { graph_runs("aco", 4); }
TEST(RandomInput, Mmas) { graph_runs("mmas", 5); }
TEST(RandomInput, NearestUntangle) { graph_runs("nearest_untangle", 6); }

TEST(RandomInput, GaBinary) {
  Rng rng(7);
  Tally tally;
  GaBinary optimizer;
  for (int round = 0; round < 400; ++round) {
    SCOPED_TRACE(round);
    const std::size_t size = chance(rng, 0.03) ? pick<std::size_t>(rng, {0, BinaryProblem::MAX_SIZE + 1, SIZE_MAX})
                                               : 1 + rng.uniform_index(40);
    const auto mood = std::make_shared<Mood>(rng);
    const auto score = [mood](const BinaryProblem::Choices& choices) {
      return mood->call(std::accumulate(choices.begin(), choices.end(), 0.0) / static_cast<double>(choices.size()));
    };
    std::unique_ptr<BinaryProblem> problem;
    try {
      problem = std::make_unique<BinaryProblem>("random", size, score);
    } catch (const std::invalid_argument&) {
      ++tally.refused;
      continue;
    }
    if (!start<BinaryProblem>(optimizer, *problem, random_params(rng, optimizer.schema()), rng.next_u64(), tally))
      continue;
    const auto check = [&](const Population& population, const Solution& best) {
      for (const double x : population.positions) ASSERT_TRUE(x == 0.0 || x == 1.0);
      for (const double f : population.fitness) ASSERT_FALSE(std::isnan(f));
      ASSERT_EQ(best.position.size(), size);
      if (best.fitness == INF) return;
      mood->calm = true;
      ASSERT_EQ(problem->evaluate(BinaryProblem::Choices(best.position.begin(), best.position.end())), best.fitness);
      mood->calm = false;
    };
    run(optimizer, rng, check);

    // Parents and children chosen by hand, rows and cuts sometimes outside.
    const std::size_t agents = optimizer.population().size();
    std::vector<std::size_t> picks(rng.uniform_index(5));
    for (std::size_t& row : picks) row = chance(rng, 0.03) ? SIZE_MAX : rng.uniform_index(agents + (round % 20 == 0));
    std::vector<HandMadeChild> children(rng.uniform_index(3));
    for (HandMadeChild& child : children)
      child = {rng.uniform_index(agents), rng.uniform_index(agents), rng.uniform_index(size + (round % 20 == 0))};
    const std::size_t before = optimizer.iteration();
    try {
      optimizer.breed_from(picks, chance(rng, 0.5), children);
      EXPECT_EQ(optimizer.iteration(), before + 1);
    } catch (const std::invalid_argument&) {
      EXPECT_EQ(optimizer.iteration(), before);
    } catch (const Interrupted&) {
      EXPECT_EQ(optimizer.iteration(), before);
    }
    check(optimizer.population(), optimizer.best());
    if (HasFatalFailure()) return;
  }
  tally.expect_both();
}

// On small maps, against all tours there are.
TEST(RandomInput, ExactSolversAndBounds) {
  Rng rng(8);
  Tally tally;
  for (int round = 0; round < 1500; ++round) {
    SCOPED_TRACE(round);
    std::unique_ptr<GraphProblem> problem;
    try {
      problem = std::make_unique<GraphProblem>(random_map(rng, 7));
    } catch (const std::invalid_argument&) {
      ++tally.refused;
      continue;
    }
    const std::size_t n = problem->size();
    const double shortest = shortest_by_trying_all(*problem);
    const double at_most = shortest * (1.0 + 1e-8);
    try {
      const exact::ExactTour tour = exact::solve_tsp(*problem);
      ASSERT_TRUE(is_tour(tour.tour, n));
      ASSERT_LE(tour.length, at_most);
      ASSERT_GE(tour.length, shortest * (1.0 - 1e-8));
    } catch (const std::invalid_argument&) {
      ASSERT_EQ(shortest, INF);
    }
    try {
      const double upper = chance(rng, 0.3) ? odd_number(rng) : INF;
      const bounds::HeldKarpBound bound = bounds::held_karp_bound(*problem, rng.uniform_index(300), upper);
      ASSERT_FALSE(std::isnan(bound.lower_bound));
      ASSERT_LE(bound.lower_bound, at_most);
    } catch (const std::invalid_argument&) {
      ++tally.refused;
    }
    const bool bad_tour = chance(rng, 0.02);
    try {
      Tour first(n);
      std::iota(first.begin(), first.end(), std::size_t{0});
      if (bad_tour) first[0] = pick<std::size_t>(rng, {1, n, SIZE_MAX});
      exact::BranchAndBound solver(*problem, first);
      solver.run(20'000);
      ASSERT_TRUE(is_tour(solver.best_tour(), n));
      ASSERT_EQ(problem->tour_length(solver.best_tour()), solver.best_length());
      ASSERT_LE(solver.lower_bound(), at_most);
      ASSERT_TRUE(solver.done());
      ASSERT_LE(solver.best_length(), at_most);
      ++tally.accepted;
    } catch (const std::invalid_argument&) {
      ASSERT_TRUE(shortest > 1e300 || bad_tour || !problem->is_symmetric());
      ++tally.refused;
    }
  }
  tally.expect_both();
}

TEST(RandomInput, TourHeuristics) {
  Rng rng(9);
  Tally tally;
  for (int round = 0; round < 600; ++round) {
    SCOPED_TRACE(round);
    try {
      const GraphProblem problem = random_map(rng, 20);
      const std::size_t n = problem.size();
      Tour tour = heuristics::nearest_neighbour(problem, rng.uniform_index(n));
      ASSERT_TRUE(is_tour(tour, n));
      for (std::size_t i = n - 1; i > 0; --i) std::swap(tour[i], tour[rng.uniform_index(i + 1)]);
      if (chance(rng, 0.03)) tour[0] = pick<std::size_t>(rng, {tour[1], n, SIZE_MAX});
      const std::size_t way = rng.uniform_index(4);
      if (way == 0) heuristics::two_opt(problem, tour);
      if (way == 1) heuristics::or_opt(problem, tour);
      if (way == 2) heuristics::local_search(problem, tour);
      if (way == 3) {
        const std::size_t k = pick<std::size_t>(rng, {0, 1, 2, 10, SIZE_MAX});
        heuristics::local_search(problem, heuristics::NeighbourLists(problem, k), tour);
      }
      ASSERT_TRUE(is_tour(tour, n));
      heuristics::MultiStart search(problem, rng.next_u64());
      search.run(3);
      ASSERT_TRUE(is_tour(search.best_tour(), n));
      ASSERT_EQ(problem.tour_length(search.best_tour()), search.best_length());
      ++tally.accepted;
    } catch (const std::invalid_argument&) {
      ++tally.refused;
    }
  }
  tally.expect_both();
}

TEST(RandomInput, MadeUpMaps) {
  Rng rng(10);
  Tally tally;
  const auto count = [&] {
    return chance(rng, 0.1) ? pick<std::size_t>(rng, {0, 1, 2, SIZE_MAX, SIZE_MAX / 2 + 1, std::size_t{1} << 31})
                            : 2 + rng.uniform_index(20);
  };
  const auto size = [&] { return chance(rng, 0.2) ? odd_number(rng) : rng.uniform(0.001, 100.0); };
  for (int round = 0; round < 1000; ++round) {
    SCOPED_TRACE(round);
    try {
      const std::size_t way = rng.uniform_index(3);
      const GraphProblem problem = way == 0   ? tsp::random(count(), rng.next_u64(), size(), size())
                                   : way == 1 ? tsp::circle(count(), size())
                                              : tsp::grid(count(), count(), size());
      ASSERT_GE(problem.size(), 3u);
      for (const double c : problem.costs()) ASSERT_TRUE(std::isfinite(c) && c >= 0.0);
      ++tally.accepted;
    } catch (const std::invalid_argument&) {
      ++tally.refused;
    }
  }
  tally.expect_both();
}

TEST(RandomInput, StreetNetworks) {
  Rng rng(11);
  Tally tally;
  for (int round = 0; round < 1000; ++round) {
    SCOPED_TRACE(round);
    const std::size_t n = chance(rng, 0.02) ? 0 : 1 + rng.uniform_index(12);
    std::vector<Point2> nodes(n);
    for (Point2& p : nodes) p = {rng.uniform(), rng.uniform()};
    std::vector<RoadEdge> edges(n * 3);
    for (RoadEdge& e : edges) {
      e = {rng.uniform_index(n), rng.uniform_index(n), chance(rng, 0.1) ? 0.0 : rng.uniform()};
      if (chance(rng, 0.002)) e.a = pick<std::size_t>(rng, {n, SIZE_MAX});
      if (chance(rng, 0.005)) e.length = odd_number(rng);
    }
    std::vector<std::size_t> stops(n);
    std::iota(stops.begin(), stops.end(), std::size_t{0});
    if (n > 0 && chance(rng, 0.1)) stops[0] = pick<std::size_t>(rng, {n - 1, n, SIZE_MAX});
    try {
      const RoadNetwork network(nodes, edges);
      const GraphProblem problem = network.tour_problem("random", stops);
      StopTable table(network, stops);
      table.ensure(stops);
      ASSERT_EQ(table.subproblem("random", stops).costs(), problem.costs());
      for (std::size_t a = 0; a < n; ++a) {
        for (std::size_t b = 0; b < n; ++b) {
          const auto way = network.route(a, b);
          ASSERT_EQ(way.front(), stops[a]);
          ASSERT_EQ(way.back(), stops[b]);
        }
      }
      ++tally.accepted;
    } catch (const std::invalid_argument&) {
      ++tally.refused;
    }
  }
  tally.expect_both();
}

TEST(RandomInput, Vans) {
  Rng rng(12);
  Tally tally;
  for (int round = 0; round < 1000; ++round) {
    SCOPED_TRACE(round);
    const std::size_t n = chance(rng, 0.03) ? 0 : 1 + rng.uniform_index(10);
    std::vector<std::int64_t> weights(n);
    std::vector<double> values(n);
    for (std::size_t i = 0; i < n; ++i) {
      weights[i] = static_cast<std::int64_t>(rng.uniform_index(50));
      if (chance(rng, 0.02)) weights[i] = pick<std::int64_t>(rng, {INT64_MIN, -1, MAX_PARCEL_WEIGHT, INT64_MAX});
      values[i] = chance(rng, 0.02) ? odd_number(rng) : rng.uniform(0.0, 10.0);
    }
    const std::int64_t limit = chance(rng, 0.1) ? pick<std::int64_t>(rng, {INT64_MIN, -1, 0, INT64_MAX})
                                                : static_cast<std::int64_t>(rng.uniform_index(200));
    try {
      const exact::ExactLoad best = exact::solve_knapsack(weights, values, limit);
      ASSERT_TRUE(std::isfinite(best.value));
      ASSERT_LE(best.weight, limit);
      const bool penalty = chance(rng, 0.5);
      const BinaryProblem van = knapsack_problem(
          weights, values, limit, penalty ? Overweight::PenaltyPerUnit : Overweight::Worthless,
          penalty && chance(rng, 0.5) ? std::optional<double>(odd_number(rng)) : std::nullopt);
      BinaryProblem::Choices choices(n);
      for (auto& c : choices) c = chance(rng, 0.5);
      ASSERT_FALSE(std::isnan(van.evaluate(choices)));
      ASSERT_NEAR(van.evaluate(best.picks), -best.value, 1e-9 * (1.0 + best.value));
      ++tally.accepted;
    } catch (const std::invalid_argument&) {
      ++tally.refused;
    }
  }
  tally.expect_both();
}

TEST(RandomInput, Towns) {
  Rng rng(13);
  Tally tally;
  for (int round = 0; round < 500; ++round) {
    SCOPED_TRACE(round);
    try {
      const std::size_t homes_wanted = chance(rng, 0.05) ? pick<std::size_t>(rng, {0, MAX_HOMES + 1, SIZE_MAX})
                                                         : 1 + rng.uniform_index(40);
      std::vector<Point2> homes = make_town(homes_wanted, 1 + rng.uniform_index(3),
                                            chance(rng, 0.1) ? odd_number(rng) : rng.uniform(0.001, 50.0),
                                            rng.next_u64());
      ASSERT_EQ(homes.size(), homes_wanted);
      if (chance(rng, 0.05)) homes[0].x = odd_number(rng);
      const std::size_t stations = chance(rng, 0.05) ? pick<std::size_t>(rng, {0, MAX_STATIONS + 1, SIZE_MAX})
                                                     : 1 + rng.uniform_index(4);
      const ContinuousProblem problem = placement_problem(homes, stations);
      std::vector<double> layout = heuristics::kmeans_placement(homes, stations, rng.next_u64(), rng.uniform_index(5));
      ASSERT_EQ(layout.size(), 2 * stations);
      if (chance(rng, 0.05)) layout[0] = odd_number(rng);
      const PlacementTrips trips = placement_trips(homes, layout);
      ASSERT_TRUE(std::isfinite(trips.average));
      ASSERT_LE(trips.average, trips.longest * (1.0 + 1e-12));
      ASSERT_EQ(problem.evaluate(layout), trips.average);
      ++tally.accepted;
    } catch (const std::invalid_argument&) {
      ++tally.refused;
    }
  }
  tally.expect_both();
}

TEST(RandomInput, Terrains) {
  Rng rng(14);
  Tally tally;
  for (int round = 0; round < 1000; ++round) {
    SCOPED_TRACE(round);
    try {
      const double size = chance(rng, 0.05) ? odd_number(rng) : pick<double>(rng, {0.1, 0.7, 4.0, 33.3, 1e6});
      const std::size_t ridges = chance(rng, 0.02) ? pick<std::size_t>(rng, {13, SIZE_MAX}) : rng.uniform_index(13);
      const std::size_t cells = chance(rng, 0.03) ? pick<std::size_t>(rng, {0, 1, 15, 513, SIZE_MAX})
                                                  : 16 + rng.uniform_index(20);
      Terrain terrain = make_terrain(rng.next_u64(), size, ridges, cells);
      ASSERT_EQ(terrain.heights_m.size(), (cells + 1) * (cells + 1));
      for (const double h : terrain.heights_m) ASSERT_TRUE(h >= 0.0 && h <= 480.0);
      // Heights nobody would make up, and damage.
      if (chance(rng, 0.3)) {
        for (double& h : terrain.heights_m) h = rng.uniform(-MAX_TERRAIN_HEIGHT, MAX_TERRAIN_HEIGHT);
      }
      if (chance(rng, 0.05)) terrain.heights_m[rng.uniform_index(terrain.heights_m.size())] = odd_number(rng);
      if (chance(rng, 0.02)) terrain.heights_m.pop_back();
      if (chance(rng, 0.02)) terrain.cells = pick<std::size_t>(rng, {0, cells + 1, SIZE_MAX});
      if (chance(rng, 0.02)) terrain.size_km = odd_number(rng);
      const auto place = [&] {
        if (chance(rng, 0.02)) return odd_number(rng);
        return chance(rng, 0.2) ? pick<double>(rng, {0.0, size}) : rng.uniform(0.0, size);
      };
      const double px = place(), py = place(), x = place(), y = place();
      const double loss = signal_loss_db(terrain, px, py, x, y);
      ASSERT_TRUE(loss >= 0.0 && loss <= 20.0 * std::log10(1.5e9) + MAX_OBSTRUCTION_DB);
      ASSERT_EQ(signal_loss_db(terrain, x, y, px, py), loss);
      ASSERT_TRUE(std::isfinite(terrain_height(terrain, x, y)));
      const std::size_t n = chance(rng, 0.03) ? pick<std::size_t>(rng, {0, 1, MAX_SIGNAL_FIELD + 1, SIZE_MAX})
                                              : 2 + rng.uniform_index(9);
      const std::vector<double> field = signal_field(terrain, px, py, n);
      ASSERT_EQ(field.size(), n * n);
      for (const double value : field) ASSERT_TRUE(std::isfinite(value) && value >= 0.0);
      const ContinuousProblem problem = signal_search_problem(terrain, px, py);
      ASSERT_EQ(problem.evaluate({x, y}), loss);
      ASSERT_EQ(problem.evaluate({px, py}), 0.0);
      for (const char* id : {"pso", "ga", "abc"}) {  // none asks about a place outside the map, which would throw
        const auto optimizer = make_continuous(id);
        optimizer->initialize(problem, {}, rng.next_u64());
        for (int step = 0; step < 3; ++step) optimizer->step();
        ASSERT_TRUE(std::isfinite(optimizer->best().fitness));
      }
      ++tally.accepted;
    } catch (const std::invalid_argument&) {
      ++tally.refused;
    }
  }
  tally.expect_both();
}

TEST(RandomInput, SimpleSearches) {
  Rng rng(15);
  Tally tally;
  for (int round = 0; round < 2000; ++round) {
    SCOPED_TRACE(round);
    const auto bounds = random_bounds(rng);
    const auto mood = std::make_shared<Mood>(rng);
    const auto count = [&] {
      return chance(rng, 0.03) ? pick<std::size_t>(rng, {0, heuristics::MAX_MEASUREMENTS + 1, SIZE_MAX})
                               : 1 + rng.uniform_index(12);
    };
    const std::vector<double>& lower = bounds.first;
    const std::vector<double>& upper = bounds.second;
    bool outside = false;
    try {
      // Most boxes get exactly two dimensions.
      std::vector<double> low = lower, high = upper;
      if (chance(rng, 0.9)) {
        low.resize(2, 0.0);
        high.resize(2, 1.0);
      }
      const ContinuousProblem problem("random", low, high, [&, low, high](const std::vector<double>& x) {
        for (std::size_t d = 0; d < x.size(); ++d) {
          if (!(x[d] >= low[d] && x[d] <= high[d])) outside = true;  // also for NaN
        }
        return mood->call((x[0] - low[0]) / (high[0] - low[0]));
      });
      const std::size_t lanes = count(), per_lane = count();
      const bool sweep = chance(rng, 0.5);
      const heuristics::SearchTrace trace = sweep ? heuristics::lane_sweep(problem, lanes, per_lane)
                                                  : heuristics::random_search(problem, lanes, rng.next_u64());
      const std::size_t n = sweep ? lanes * per_lane : lanes;
      ASSERT_EQ(problem.dimensions(), 2u);
      ASSERT_TRUE(trace.points.size() == n && trace.values.size() == n);
      ASSERT_TRUE(trace.best_values.size() == n && trace.best_index.size() == n);
      double best = INF;
      for (std::size_t i = 0; i < n; ++i) {
        if (trace.values[i] < best) best = trace.values[i];
        ASSERT_EQ(trace.best_values[i], best);
        ASSERT_LE(trace.best_index[i], i);
        if (best < INF) {
          ASSERT_EQ(trace.values[trace.best_index[i]], best);
        }
      }
      ++tally.accepted;
    } catch (const std::invalid_argument&) {
      ++tally.refused;
    } catch (const Interrupted&) {
    }
    ASSERT_FALSE(outside) << "the problem was asked about a point outside the bounds";
  }
  tally.expect_both();
}
