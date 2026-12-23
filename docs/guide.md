# Guide

The [README](../README.md) shows what the library is for and how to install it. This guide covers the details. The [examples](../examples/) are complete programs you can build and run.

- [Watch the phases](#watch-the-phases)
- [Snapshots](#snapshots)
- [Explain recording](#explain-recording)
- [Road networks](#road-networks)
- [Stop pools](#stop-pools)
- [TSPLIB maps](#tsplib-maps)
- [Exact solver](#exact-solver)
- [Baselines, bounds and exact solvers](#baselines-bounds-and-exact-solvers)
- [WebAssembly](#webassembly)

## Watch the phases

```cpp
#include <iostream>
#include <string_view>
#include <ethorithm/ethorithm.hpp>

class PhasePrinter : public ethorithm::Observer {
 public:
  void on_phase(std::string_view phase, const ethorithm::OptimizerBase&) override {
    std::cout << "phase: " << phase << "\n";
  }
};

int main() {
  auto pso = ethorithm::make_continuous("pso");
  PhasePrinter printer;
  pso->set_observer(&printer);
  pso->initialize(ethorithm::benchmarks::sphere(), ethorithm::Params{}, 42);
  for (int i = 0; i < 50; ++i) pso->step();
  std::cout << "best fitness: " << pso->best().fitness << "\n";
}
```

Invalid parameters throw `std::invalid_argument` naming the offending field; calling `step()` before `initialize()` throws `std::logic_error`.

## Snapshots

`population()` returns a snapshot by value. Keep it in a local before calling `channel()`, because the returned pointer refers into that snapshot:

```cpp
auto pop = optimizer->population();
const ethorithm::Channel* velocity = pop.channel("velocity");
```

`mmas` also publishes its trail limits, whether explain recording is on or not: the global channel `trail_limits` holds two numbers, the lowest and the highest pheromone a leg can have. An observer sees the previous round's limits until the `clamp` phase has run.

## Explain recording

Explain recording is opt-in and off by default. With `set_explain(true)` (before or after `initialize`), `population()` adds `explain_*` channels showing the numbers behind the most recent step. It never changes the random sequence or the results, and uses no memory while off. `nearest_untangle` has no explain channels. `ga` and `abc` need no recording: `population()` always carries the channels listed for them here.

| Algorithm | Channel | Scope / stride | Meaning |
|-----------|---------|----------------|---------|
| `pso` | `explain_momentum` | agent / dimensions | `inertia * v_prev` |
| `pso` | `explain_cognitive` | agent / dimensions | `c1 * r1 * (pbest - x)` |
| `pso` | `explain_social` | agent / dimensions | `c2 * r2 * (gbest - x)` |
| `pso` | `explain_clamped` | agent / dimensions | 1.0 if that velocity component hit the speed limit, else 0.0 |
| `aco` | `explain_choices` | agent / (n-1)*n | Decision k of an ant: probability of each city (0 for visited cities) |
| `aco` | `explain_deposit` | agent / 1 | Pheromone amount the ant deposits |
| `aco` | `explain_raw_tours` | agent / n | The ant's own walk, which `explain_choices` describes; differs from `tour` when `local_search` rewrites it |
| `mmas` | `explain_choices` | agent / (n-1)*n | As for `aco` |
| `mmas` | `explain_deposit` | agent / 1 | Pheromone amount the ant deposits: 0 for all but the round's best ant, and for that one too when the best tour so far deposits |
| `mmas` | `explain_raw_tours` | agent / n | As for `aco` |
| `mmas` | `explain_deposit_source` | global / 1 | Which tour deposits: 0 the round's best, 1 the best so far |
| `ga` | `chromosome` | agent / bits | All bits of the agent, dimension after dimension, most significant bit first; bits = dimensions * `bits_per_dimension` |
| `ga` | `parents` | agent / 2 | Rows of both parents in the population before the step; an elite points to itself |
| `ga` | `crossover_point` | agent / 1 | Index of the first bit from the second parent; 0 means a copy of the first |
| `ga` | `mutated_bits` | agent / bits | 1.0 if mutation flipped that bit, else 0.0 |
| `abc` | `source_index` | agent / 1 | The food source the bee last worked on |
| `abc` | `food_positions` | global / F * dimensions | The points of the F = `food_sources` sources, source after source |
| `abc` | `food_fitness` | global / F | Objective value of each source, lower is better; not the weight onlookers choose by |
| `abc` | `trials` | global / F | Failed moves of each source since it last improved or was abandoned |

```cpp
ethorithm::Pso pso;
pso.set_explain(true);
pso.initialize(ethorithm::benchmarks::sphere(), {}, 1);
pso.step();
const auto pop = pso.population();  // keep the snapshot: channel() points into it
const auto* social = pop.channel("explain_social");
```

Once explain is on and the optimizer is initialized, all its `explain_*` channels exist. These are zero-filled until the next step, also when you switch explain on in the middle of a run.

To draw where the children of `ga` come from, keep the snapshot from before the step, because `parents` refers to its rows. Or read `population()` in an observer when `evaluate` starts: until `replacement` has run, `chromosome`, positions, fitness and roles are still the old population's, while the other three channels already describe the children. The new roles appear only after `replacement`. Use them to find the elites: an agent that points to itself need not be one, because a child can have the same parent twice, and that parent can be its own row. Before the first step, every agent points to itself.

In `abc`, the agents are the bees and the food sources are in the global channels. Rows 0 to F-1 are the employed bees, each on its own source, and rows F to 2F-1 the onlookers. A bee's position is the point it last tried, which its source took over only if it was better. The channels are up to date at the start of every phase. When a source has been abandoned, the bee in its row has the role `scout` until the next step's `employed` phase has run, and stands on the source's new, random point.

`explain_choices` is by far the largest channel: ants * (n-1) * n doubles of 8 bytes. With 20 ants and 1,000 stops that is 20 * 999 * 1,000 * 8 bytes, about 160 MB, and every `population()` snapshot copies it.

## Road networks

`RoadNetwork` turns a street graph into a tour problem. Costs are shortest-path distances (Dijkstra), so an ACO tour follows real streets rather than straight lines.

```cpp
std::vector<ethorithm::Point2> nodes = {{0, 0}, {100, 0}, {100, 80}, {0, 80}};
std::vector<ethorithm::RoadEdge> edges = {{0, 1, 100}, {1, 2, 80}, {2, 3, 100}, {3, 0, 80}};
ethorithm::RoadNetwork net(nodes, edges);
ethorithm::GraphProblem problem = net.tour_problem("walk", {0, 1, 2});  // stops are node indices
std::vector<std::size_t> path = net.route(0, 1);  // node path between stops 0 and 1
```

`tour_problem` throws `std::invalid_argument` for fewer than 3 stops, duplicate or out-of-range stops, or an unreachable pair (the message names the stop). `route` takes positions in the stops vector of the last `tour_problem` call and throws `std::logic_error` before one.

## Stop pools

`StopTable` holds walking distances among a fixed pool of stops on a `RoadNetwork` and slices any selection into a tour problem, so a visitor can change the selection without recomputing shortest paths. Rows are computed on demand (one Dijkstra per pool stop); each pair's street route is kept once as compact node ids.

```cpp
ethorithm::StopTable table(net, pool_nodes);  // road node per pool position
table.ensure({0, 4, 9, 12});                   // compute what the first selection needs
table.ensure_some(8);                          // compute up to 8 more pool stops, e.g. while idle
ethorithm::GraphProblem p = table.subproblem("walk", {0, 4, 9, 12});  // costs equal tour_problem's
std::vector<std::size_t> path = table.route(4, 9);  // node path between pool stops 4 and 9
```

`RoadNetwork::edge_index(a, b)` names the street edge between two neighbouring nodes (`RoadNetwork::npos` otherwise).

## TSPLIB maps

[TSPLIB](https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/) is a well-known collection of tour problems with published best lengths, and its file format is widely used. `tsplib::load` reads a map from a file, `tsplib::read` from any `std::istream`:

```cpp
ethorithm::GraphProblem problem = ethorithm::tsplib::load("berlin52.tsp");  // unpack the .gz first
```

| Field | Supported |
|-------|-----------|
| `TYPE` | `TSP`, `ATSP` (costs that depend on the direction) |
| `EDGE_WEIGHT_TYPE` | `EUC_2D`, `CEIL_2D`, `ATT`, `GEO`, `EXPLICIT` |
| `EDGE_WEIGHT_FORMAT`, for `EXPLICIT` | `FULL_MATRIX`, `UPPER_ROW`, `LOWER_ROW`, `UPPER_DIAG_ROW`, `LOWER_DIAG_ROW` |

Distances are rounded the way the format prescribes, so tour lengths compare directly with the published ones. A map has 3 to `tsplib::MAX_STOPS` (5000) stops; the cost matrix takes n * n doubles, 200 MB at the limit. An `EXPLICIT` map takes its points from `DISPLAY_DATA_SECTION`; without any coordinates, its stops stand on a circle, for drawing only.

Damaged files throw `std::invalid_argument` naming the field and line. So does anything the reader does not support, including sections that would change the answer, such as `FIXED_EDGES_SECTION`. Other unknown `KEY: value` lines are ignored.

The library does not ship TSPLIB files. With `burma14`, `ulysses16`, `att48`, `eil51` and `berlin52` unpacked in a folder, this test proves their published optimal lengths again:

```bash
ETHORITHM_TSPLIB_DIR=/path/to/folder ./build/tests/ethorithm_tests --gtest_filter=Tsplib.KnownOptima
```

## Exact solver

For small problems you can compute the true optimal tour with Held-Karp dynamic programming and compare an optimizer against it. It supports 3 to `exact::MAX_EXACT_STOPS` (18) stops and throws `std::invalid_argument` outside that range.

```cpp
#include <ethorithm/ethorithm.hpp>

auto problem = ethorithm::tsp::random(12, 1);
ethorithm::exact::ExactTour best = ethorithm::exact::solve_tsp(problem);  // tour starts at node 0
ethorithm::exact::ExactCost cost = ethorithm::exact::estimate(12);       // textbook bound: n^2 * 2^n steps
```

Costs are read as `cost(i, j)`, so asymmetric problems work. Memory grows as n * 2^n, which is why the limit is 18 (the real table is (n-1) * 2^(n-1), about 2.2M entries or 20 MB at n = 18; roughly 0.1 s natively). `estimate` returns the textbook upper bound, not the exact allocation.

## Baselines, bounds and exact solvers

For symmetric tour problems (`GraphProblem::is_symmetric()`), the library has the classic reference points to compare a swarm against:

```cpp
#include <ethorithm/ethorithm.hpp>
namespace eh = ethorithm::heuristics;

ethorithm::Tour t = eh::nearest_neighbour(problem, 0);  // greedy tour
eh::local_search(problem, t);                           // 2-opt + Or-opt until neither improves
eh::NeighbourLists near(problem, 10);                   // each stop's 10 nearest; build once, reuse
eh::local_search(problem, near, t);                     // the same moves, tried only between near stops: faster
eh::MultiStart best(problem, 1);
best.run(64);                                            // "best known": NN, randomised-NN and random restarts
auto bound = ethorithm::bounds::held_karp_bound(problem, 1000, best.best_length());  // no tour is shorter
ethorithm::exact::BranchAndBound bnb(problem, best.best_tour());
while (!bnb.done()) bnb.run(2000);                       // incremental; the caller sets the time budget
// bnb.best_tour() is proven optimal once done(); bnb.lower_bound() never falls while it runs
```

`aco` and `mmas` can polish every ant's tour in the same way before it deposits: set `local_search` to 1. That tries every move, which takes most of the time on large problems. Set `neighbour_count` as well (0 to 50, default 0) to try only moves that join a stop to one of that many nearest stops; 10 is a good start when the stops are spread evenly, where the tours are usually about as short as the full search's. 0 keeps the full search, a count above n-1 is capped, and the parameter has no effect while `local_search` is 0.

Take care when stops lie in groups at or near one place, such as several stops at one address. If a group has more than `neighbour_count` stops, their lists hold only each other, and hardly any move between groups is tried. The result can then be no better than without the polish, or even worse. The count must be larger than the largest group, and well above it to reach more than one other group: about twice the largest group is a reasonable start. The setting stops at 50, so larger groups need 0. If you do not know the groups, use 0 as well. The same care applies to the `k` of `NeighbourLists`, which only stops at n-1.

Held-Karp dynamic programming (`exact::solve_tsp`) stays capped at 18 stops. Branch-and-bound has no size cap but its running time depends on the instance: random 60-stop problems are usually proven in well under a second, while larger ones may stay unproven. To time ten 60-stop problems on your machine, use a Release build:

```bash
ETHORITHM_PERF_TESTS=1 ./build/tests/ethorithm_tests --gtest_filter=BranchAndBound.ProofRateAt60
```

## WebAssembly

To compile the library to WebAssembly, install Emscripten 3.1.74:

```bash
git clone https://github.com/emscripten-core/emsdk.git ~/emsdk
(cd ~/emsdk && ./emsdk install 3.1.74 && ./emsdk activate 3.1.74)
```

Then source it in the build shell only, and build:

```bash
source ~/emsdk/emsdk_env.sh
emcmake cmake -S . -B build-wasm -DCMAKE_BUILD_TYPE=Release -DETHORITHM_BUILD_TESTS=OFF && cmake --build build-wasm
```

When built with Emscripten, the `ethorithm::ethorithm` target adds `-fexceptions` to its compile and link options, so consumers that link the target get catchable `std::invalid_argument` errors automatically (Emscripten otherwise aborts on throw). If you compile against the headers without the target, pass `-fexceptions` yourself.
