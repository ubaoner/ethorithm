# Ethorithm

Ethorithm is a standalone C++17 library of bio-inspired optimization algorithms. It depends only on the C++ standard library and exposes the `ethorithm::ethorithm` CMake target. Algorithms are stepped one iteration at a time, can report their internal phases to an observer, and are fully deterministic for a given seed.

## Requirements

Required:

- GCC >= 13 or Clang >= 17
- CMake >= 3.21
- Ninja
- git
- Internet access on the first configure (GoogleTest is fetched for the tests)

```bash
sudo apt update && sudo apt install -y build-essential cmake ninja-build git
```

Optional:

- Clang (build with `-DCMAKE_CXX_COMPILER=clang++`):

  ```bash
  sudo apt install -y clang lld
  ```

- Emscripten 3.1.74, for the WebAssembly compile check:

  ```bash
  git clone https://github.com/emscripten-core/emsdk.git ~/emsdk && cd ~/emsdk && ./emsdk install 3.1.74 && ./emsdk activate 3.1.74
  ```

  Then source it in the build shell only, and build:

  ```bash
  source ~/emsdk/emsdk_env.sh
  emcmake cmake -S . -B build-wasm -DETHORITHM_BUILD_TESTS=OFF && cmake --build build-wasm
  ```

## Algorithms

| Id | Algorithm | Family | Problem kind |
|----|-----------|--------|--------------|
| `pso` | Particle Swarm Optimization | Swarm | Continuous |
| `aco` | Ant Colony Optimization | Ants | Graph (TSP) |
| `nearest_untangle` | Nearest Neighbour + Local Search | Heuristic | Graph (TSP) |

ACO's `local_search` parameter (0 or 1, default 0) polishes each ant's tour with 2-opt + Or-opt before it deposits ("ants + 2-opt polish"). `nearest_untangle` is the classic baseline as a steppable optimizer: the nearest-neighbour tour, then one improving local-search move per iteration (`moves_per_iteration`) until none is left.

Genetic Algorithm and Artificial Bee Colony are planned for a later release.

## Usage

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

## Explain recording

Explain recording is opt-in and off by default. With `set_explain(true)` (before or after `initialize`), `population()` adds `explain_*` channels showing the numbers behind the most recent step. It never changes the random sequence or the results, and uses no memory while off.

| Algorithm | Channel | Scope / stride | Meaning |
|-----------|---------|----------------|---------|
| `pso` | `explain_momentum` | agent / dimensions | `inertia * v_prev` |
| `pso` | `explain_cognitive` | agent / dimensions | `c1 * r1 * (pbest - x)` |
| `pso` | `explain_social` | agent / dimensions | `c2 * r2 * (gbest - x)` |
| `pso` | `explain_clamped` | agent / dimensions | 1.0 if that velocity component hit the speed limit, else 0.0 |
| `aco` | `explain_choices` | agent / (n-1)*n | Decision k of an ant: probability of each city (0 for visited cities) |
| `aco` | `explain_deposit` | agent / 1 | Pheromone amount the ant deposits |
| `aco` | `explain_raw_tours` | agent / n | The ant's own walk, which `explain_choices` describes; differs from `tour` when `local_search` rewrites it |

```cpp
ethorithm::Pso pso;
pso.set_explain(true);
pso.initialize(ethorithm::benchmarks::sphere(), {}, 1);
pso.step();
const auto* social = pso.population().channel("explain_social");
```

All explain channels exist and are zero-filled before the first step.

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

## Exact solver

For small problems you can compute the true optimal tour with Held-Karp dynamic programming and compare an optimizer against it. It supports 3 to `exact::MAX_EXACT_STOPS` (18) stops and throws `std::invalid_argument` outside that range.

```cpp
#include <ethorithm/ethorithm.hpp>

auto problem = ethorithm::tsp::random(12, 1);
ethorithm::exact::ExactTour best = ethorithm::exact::solve_tsp(problem);  // tour starts at node 0
ethorithm::exact::ExactCost cost = ethorithm::exact::estimate(12);       // textbook bound: n^2 * 2^n steps
```

Costs are read as `cost(i, j)`, so asymmetric problems work. Memory grows as n * 2^n, which is why the limit is 18 (the real table is (n-1) * 2^(n-1), about 2.2M entries or 20 MB at n = 18; roughly 0.1 s natively). `estimate` returns the textbook upper bound, not the exact allocation.

## Stop pools

`StopTable` holds walking distances among a fixed pool of stops on a `RoadNetwork` and slices any selection into a tour problem, so a visitor can change the selection without recomputing shortest paths. Rows are computed on demand (one Dijkstra per pool stop); each pair's street route is kept once as compact node ids.

```cpp
ethorithm::StopTable table(net, pool_nodes);  // road node per pool position
table.ensure({0, 4, 9, 12});                   // compute what the first selection needs
table.ensure_some(8);                          // fill the rest of the pool in the background
ethorithm::GraphProblem p = table.subproblem("walk", {0, 4, 9, 12});  // costs equal tour_problem's
std::vector<std::size_t> path = table.route(4, 9);  // node path between pool stops 4 and 9
```

`RoadNetwork::edge_index(a, b)` names the street edge between two neighbouring nodes (`RoadNetwork::npos` otherwise).

## Baselines, bounds and exact solvers

For symmetric tour problems (`GraphProblem::is_symmetric()`), the library has the classic reference points to compare a swarm against:

```cpp
#include <ethorithm/ethorithm.hpp>
namespace eh = ethorithm::heuristics;

ethorithm::Tour t = eh::nearest_neighbour(problem, 0);  // greedy tour
eh::local_search(problem, t);                           // 2-opt + Or-opt until neither improves
eh::MultiStart best(problem, 1);
best.run(64);                                            // "best known": NN, randomised-NN and random restarts
auto bound = ethorithm::bounds::held_karp_bound(problem, 1000, best.best_length());  // no tour is shorter
ethorithm::exact::BranchAndBound bnb(problem, best.best_tour());
while (!bnb.done()) bnb.run(2000);                       // incremental; the caller sets the time budget
// bnb.best_tour() is proven optimal once done(); bnb.lower_bound() rises while it runs
```

Held-Karp dynamic programming (`exact::solve_tsp`) stays capped at 18 stops. Branch-and-bound has no size cap but its running time depends on the instance: random 60-stop problems are usually proven in well under a second, while some 150-stop ones are not proven within minutes.

## Build and test

```bash
cmake -S . -B build -G Ninja
cmake --build build
ctest --test-dir build --output-on-failure
```

## Using Ethorithm in your project

With `find_package` (after installing):

```bash
cmake -S . -B build -G Ninja -DETHORITHM_BUILD_TESTS=OFF -DCMAKE_INSTALL_PREFIX="$HOME/.local"
cmake --build build && cmake --install build
```

```cmake
find_package(ethorithm 0.4 REQUIRED)
target_link_libraries(my_app PRIVATE ethorithm::ethorithm)
```

Configure your project with `-DCMAKE_PREFIX_PATH="$HOME/.local"` (or whichever prefix you installed to). The library is static by default and built position-independent, so it can be linked into shared libraries; pass `-DBUILD_SHARED_LIBS=ON` for a shared build.

With `FetchContent`:

```cmake
include(FetchContent)
FetchContent_Declare(ethorithm
  GIT_REPOSITORY https://github.com/fadi-labib/ethorithm.git
  GIT_TAG v0.4.0)
FetchContent_MakeAvailable(ethorithm)
target_link_libraries(my_app PRIVATE ethorithm::ethorithm)
```

Tests are off by default when Ethorithm is consumed as a subproject.

WebAssembly: when built with Emscripten, the `ethorithm::ethorithm` target adds `-fexceptions` to its compile and link options, so consumers that link the target get catchable `std::invalid_argument` errors automatically (Emscripten otherwise aborts on throw). If you compile against the headers without the target, pass `-fexceptions` yourself.

Note: `population()` returns a snapshot by value. Keep it in a local before calling `channel()`, because the returned pointer refers into that snapshot:

```cpp
auto pop = optimizer->population();
const ethorithm::Channel* velocity = pop.channel("velocity");
```

## License

MIT, copyright Fadi Labib. See [LICENSE](LICENSE).
