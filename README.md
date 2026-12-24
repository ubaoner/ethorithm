# Ethorithm

A C++17 library of nature-inspired optimisation you can look inside: step through each algorithm, see the numbers behind the swarm's and the ants' choices, and check tours against a proven optimum.

![Three round trips through the same 30 stops. Nearest neighbour: length 56.27, 25.7% above the optimum. Ants after 100 rounds: length 45.06, 0.7% above. Proven optimum: length 44.75.](docs/assets/tour-comparison.svg)

This program finds the ants' tour and the proven optimum shown above:

```cpp
#include <ethorithm/ethorithm.hpp>
#include <iostream>

int main() {
  const auto map = ethorithm::tsp::random(30, 7);  // 30 stops, seed 7
  ethorithm::Aco ants;
  ants.initialize(map, {}, 42);
  for (int round = 0; round < 100; ++round) ants.step();

  ethorithm::exact::BranchAndBound solver(map, ethorithm::heuristics::nearest_neighbour(map));
  while (!solver.done()) solver.run(2000);
  std::cout << "ants: " << ants.best().fitness << "  proven optimum: " << solver.best_length() << "\n";
}
```

It prints:

```text
ants: 45.0631  proven optimum: 44.7519
```

## Why this library

- **Step through it, phase by phase.** `step()` runs one iteration. An `Observer` is called at the start of each phase inside it, and can read the current state.
- **See why.** With `set_explain(true)`, the particle swarm and the ants record the numbers behind their last step, such as the probability of every stop an ant could have chosen.
- **Know how good it is.** For tour problems, lower bounds show how far a tour can be from the optimum at most. Exact solvers find the proven optimum of small and mid-sized problems: Held-Karp stops at 18 stops, and branch-and-bound may not finish on larger ones.

It has no dependencies beyond the C++ standard library, and it builds to WebAssembly. Runs are deterministic: the same seed and build give the same result.

## What it is not

It is not the fastest solver. For the fastest solver on large tours, use a dedicated one such as LKH or Concorde.

## Algorithms

| Id | Algorithm | Family | Problem kind |
|----|-----------|--------|--------------|
| `pso` | Particle Swarm Optimization | Swarm | Continuous |
| `aco` | Ant Colony Optimization | Ants | Graph (TSP) |
| `nearest_untangle` | Nearest Neighbour + Local Search | Heuristic | Graph (TSP) |
| `mmas` | MAX-MIN Ant System | Ants | Graph (TSP) |
| `ga` | Genetic Algorithm | Evolutionary | Continuous |
| `abc` | Artificial Bee Colony | Swarm | Continuous |

ACO's `local_search` parameter (0 or 1, default 0) polishes each ant's tour with 2-opt + Or-opt before it deposits ("ants + 2-opt polish"). On larger maps with evenly spread stops, add `neighbour_count` (such as 10; default 0) to polish faster by only joining stops to their nearest ones. If many stops lie close together in groups, keep 0 or [choose the count with care](docs/guide.md#baselines-bounds-and-exact-solvers). `mmas` has the same two parameters. `nearest_untangle` is the classic baseline as a steppable optimizer: the nearest-neighbour tour, then up to `moves_per_iteration` improving moves per iteration (default 1) until none is left. The polish and `nearest_untangle` need symmetric costs.

## How good are the tours?

How much longer the tours are than the best known ones, as the mean over five random maps per size. The ants ran 200 rounds; "+ polish" is `local_search` 1 with `neighbour_count` 10:

| Stops | Nearest neighbour | `aco` | `aco` + polish | `mmas` | `mmas` + polish | References proven |
|------:|------:|------:|------:|------:|------:|:-----:|
| 20 | 16.95% | 0.26% | 0.00% | 0.14% | 0.00% | 5 of 5 |
| 50 | 28.82% | 3.13% | 0.00% | 1.34% | 0.00% | 5 of 5 |
| 100 | 27.16% | 5.74% | 0.00% | 1.54% | 0.00% | 3 of 5 |
| 150 | 26.47% | 10.01% | 0.01% | 3.24% | 0.00% | 1 of 5 |

Where a reference is not proven, a shorter tour may exist. The rounds are equal but the time is not: polishing takes longer. [docs/benchmarks.md](docs/benchmarks.md) has the times, the method and the command to run it yourself.

## Install

With `FetchContent`:

```cmake
include(FetchContent)
FetchContent_Declare(ethorithm
  GIT_REPOSITORY https://github.com/ubaoner/ethorithm.git
  GIT_TAG v0.8.0)
FetchContent_MakeAvailable(ethorithm)
target_link_libraries(my_app PRIVATE ethorithm::ethorithm)
```

Tests and examples are off by default when Ethorithm is consumed as a subproject. The benchmark is always off unless you set `ETHORITHM_BUILD_BENCH`.

With `find_package`, install the library first. [Build and test](#build-and-test) lists the tools it takes:

```bash
git clone https://github.com/ubaoner/ethorithm.git
cd ethorithm
cmake -S . -B build-install -G Ninja -DCMAKE_BUILD_TYPE=Release -DETHORITHM_BUILD_TESTS=OFF -DETHORITHM_BUILD_EXAMPLES=OFF -DCMAKE_INSTALL_PREFIX="$HOME/.local"
cmake --build build-install && cmake --install build-install
```

```cmake
find_package(ethorithm 0.8 REQUIRED)
target_link_libraries(my_app PRIVATE ethorithm::ethorithm)
```

Configure your project with `-DCMAKE_PREFIX_PATH="$HOME/.local"` (or whichever prefix you installed to). The library is static by default and built position-independent, so it can be linked into shared libraries; pass `-DBUILD_SHARED_LIBS=ON` for a shared build on Linux and macOS.

## Use it from Python

The Python package needs Python 3.10 or newer, and brings NumPy along.

<!-- PUBLISH: replace the next sentence and the commands with `pip install ethorithm` once it is on PyPI. -->
There is no release on PyPI yet. Install it from a copy of the repository, with a C++17 compiler (GCC 13 or Clang 17, or newer):

```bash
git clone https://github.com/ubaoner/ethorithm.git
python3 -m venv venv
source venv/bin/activate
pip install ./ethorithm/python
```

Debian and Ubuntu need `sudo apt install python3-venv` first. On Windows, the third line is `venv\Scripts\activate`.

```python
import ethorithm

problem = ethorithm.random_tour(30, seed=7)  # 30 stops
ants = ethorithm.make("aco")
ants.initialize(problem, seed=42)
ants.step(100)

exact = ethorithm.solve_exact(problem)
print(f"ants: {ants.best_fitness:.2f}  optimum: {exact.length:.2f}  proven: {exact.proven}")
```

It prints:

```text
ants: 45.06  optimum: 44.75  proven: True
```

[python/README.md](python/README.md) shows how to use your own map or function, and how to read every agent's state as NumPy arrays.

## Build and test

You need GCC >= 13 or Clang >= 17, CMake >= 3.21 and git. The commands here use Ninja. The first configure needs internet access, because the tests fetch GoogleTest.

```bash
sudo apt update && sudo apt install -y build-essential cmake ninja-build git
```

```bash
git clone https://github.com/ubaoner/ethorithm.git
cd ethorithm
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
./build/examples/example_solve_tour
```

To build with Clang, install it and add `-DCMAKE_CXX_COMPILER=clang++` to the first `cmake` command:

```bash
sudo apt install -y clang lld
```

## More

- [examples/](examples/): small programs to copy from: [a tour](examples/solve_tour.cpp), [your own function](examples/custom_function.cpp), [a street network](examples/street_network.cpp) and [the picture above](examples/draw_tour.cpp).
- [python/README.md](python/README.md): the Python package.
- [docs/guide.md](docs/guide.md): observers, explain recording, road networks, exact solvers, bounds and WebAssembly.
- [docs/benchmarks.md](docs/benchmarks.md): tour quality and time, and how to measure them.
- [CONTRIBUTING.md](CONTRIBUTING.md): how to contribute.

## License

MIT, copyright Fadi Labib. See [LICENSE](LICENSE). The two Berlin test fixtures derive from OpenStreetMap data under the ODbL; see [tests/data/README.md](tests/data/README.md). The compiled Python package contains pybind11, under its [BSD licence](python/LICENSE-pybind11.txt).
