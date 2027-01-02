# Ethorithm

Nature-inspired optimisation you can look inside: step through a particle swarm, an ant colony or a genetic algorithm, read every agent's state as NumPy arrays, and check tours against a proven optimum.

This is the Python package of the C++ library [Ethorithm](https://github.com/ubaoner/ethorithm). It needs Python 3.10 or newer, and NumPy.

## Install

<!-- PUBLISH: once the package is on PyPI, this becomes `pip install ethorithm`, "will have" becomes "has",
BEFORE the version tag: PyPI shows this file as it is in the uploaded package. -->
There is no release on PyPI yet. Install it from GitHub:

```bash
pip install "git+https://github.com/ubaoner/ethorithm.git@v0.10.0#subdirectory=python"
```

`pip` compiles the package, so it needs `git` and a C++17 compiler (GCC 13 or Clang 17, or newer).

The first release on PyPI will have ready-made wheels for the standard Python 3.10 to 3.15 on:

- Linux, x86-64, with glibc 2.28 or newer (such as Debian 10, Ubuntu 20.04 or RHEL 8, and later)
- macOS 11 or newer, on Apple silicon
- Windows, 64-bit x86

There will be none for Alpine Linux (musl), 32-bit systems, PyPy or free-threaded Python. There, `pip` compiles the source package, which needs a C++17 compiler (GCC 13 or Clang 17, or newer) and which nobody has tested.

## Plan a round trip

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

`best_position` is the tour, as stop indices. For your own map, use `GraphProblem(points)` with an array of shape `(n, 2)`. Add `costs`, of shape `(n, n)`, if the way from `i` to `j` is not a straight line. `load_tsplib(path)` reads a TSPLIB file.

`solve_exact` needs symmetric costs. Its result has the fields `tour`, `length` and `proven`. It stops after about `max_seconds` (default 10) and then returns the best tour it has, with `proven` False. The limit also ends the first node of the search, by far the slowest. It does not cut short the work on the starting tour or a later node, so a map with thousands of stops can take somewhat longer than the limit.

## Minimise your own function

```python
import ethorithm

def bowl(x):  # lowest at (3, -1)
    return (x[0] - 3) ** 2 + (x[1] + 1) ** 2

problem = ethorithm.ContinuousProblem([-10, -10], [10, 10], bowl)
swarm = ethorithm.make("pso")
swarm.initialize(problem, seed=1, population_size=20)
swarm.step(100)
print(swarm.best_position.round(3))
```

It prints:

```text
[ 3. -1.]
```

An exception in your function stops the call and reaches you unchanged. NaN counts as the worst value.

## Pick a subset

Some problems are a row of yes/no choices. `knapsack_problem` is "pack the van": choice `i` puts parcel `i` in, and the van carries only so much. `solve_knapsack` finds the best load, for up to 64 parcels:

```python
import ethorithm

weights = [12, 7, 11, 8, 9, 6, 14, 3, 10, 5, 13, 4]  # kg
values = [24, 13, 23, 15, 16, 11, 28, 5, 19, 9, 27, 7]
ga = ethorithm.make("ga_binary")
problem = ethorithm.knapsack_problem(weights, values, 50)  # the van carries 50 kg
ga.initialize(problem, seed=1, mutation_rate=1 / 12)  # about 1 / number of parcels
ga.step(200)

exact = ethorithm.solve_knapsack(weights, values, 50)
print(f"value: {-ga.best_fitness:.0f}  best possible: {exact.value:.0f}  proven: {exact.proven}")
```

It prints:

```text
value: 102  best possible: 102  proven: True
```

Another van or seed can end below the best load, and `solve_knapsack` tells you. By default every load over the limit counts as worthless, which leaves the search little to learn from when the limit is tight; pass `overweight="penalty"` there. `best_position` can then be overweight until a better load that fits is found.

For your own score, use `BinaryProblem(n, score)`. The score gets a float64 array of `n` zeros and ones, and lower is better. This one asks for the cheapest 3 of 8 offers:

```python
import ethorithm
import numpy as np

prices = np.array([7, 3, 9, 4, 8, 2, 6, 5])

def score(x):
    return x @ prices + 100 * abs(x.sum() - 3)

ga = ethorithm.make("ga_binary")
ga.initialize(ethorithm.BinaryProblem(8, score), seed=1)
ga.step(50)
print(f"score {ga.best_fitness:.0f}, offers {np.flatnonzero(ga.best_position)}")
```

It prints:

```text
score 9, offers [1 3 5]
```

The [guide](https://github.com/ubaoner/ethorithm/blob/main/docs/guide.md#yesno-problems) says more about both.

### Choose the parents yourself

`breed_from(picks)` breeds the next generation of `ga_binary` from the individuals you pick, in place of `step()`. `child_of(parent_a, parent_b, cut)` shows a single child first, and changes nothing:

```python
import ethorithm

ga = ethorithm.make("ga_binary")
ga.initialize(ethorithm.knapsack_problem([12, 7, 11, 8, 9, 6], [24, 13, 23, 15, 16, 11], 30), seed=1)
print(ga.child_of(5, 12, 3))  # choices 0 to 2 from row 5, the rest from row 12

ga.breed_from([5, 12, 4], keep_picks=True, children=[(5, 12, 3)])
print(ga.population()["roles"][:5])
```

It prints:

```text
[1. 0. 1. 1. 0. 1.]
['elite' 'elite' 'elite' 'offspring' 'offspring']
```

The picks are rows of `population()`. With `keep_picks`, they go into the new generation first, unchanged. Then come the `children` you made by hand, and in all other places children of two different picks, cut at a random point and mutated. `crossover_rate`, `tournament_size` and `elitism` do not apply. If the call raises, the run is as it was before.

## Place stations

Where should three playgrounds go so that the average trip from a home is shortest? `placement_problem` is that question, for `abc`, `pso` or `ga`. `make_town` makes up the homes, and `kmeans_placement` gives a simple rule to compare with:

```python
import ethorithm

homes = ethorithm.make_town(300, clusters=5, size=4.0, seed=1)  # 300 homes in 4 x 4 km
hive = ethorithm.make("abc")
hive.initialize(ethorithm.placement_problem(homes, 3), seed=1)
hive.step(150)

rule = ethorithm.placement_trips(homes, ethorithm.kmeans_placement(homes, 3, seed=1))
print(f"hive: {1000 * hive.best_fitness:.0f} m  k-means: {1000 * rule.average:.0f} m")
```

It prints:

```text
hive: 388 m  k-means: 393 m
```

`homes` is an array of shape `(n, 2)` in kilometres, and trips are straight lines. `best_position` is the layout of the stations: `x0, y0, x1, y1, ...`. `placement_trips(homes, layout)` has the fields `nearest` and `km`, one number per home, `average` and `longest`. Neither layout is proven to be the best. The [guide](https://github.com/ubaoner/ethorithm/blob/main/docs/guide.md#place-stations) says more.

## Search for a transmitter

Somewhere in the mountains a phone sends a signal. `signal_search_problem` asks where it is strongest, for `pso`, `ga` or `abc`. `make_terrain` makes up the mountains, and `lane_sweep` is a simple search to compare with, here with about as many measurements:

```python
import math
import ethorithm

phone = (3.1, 2.7)  # km
terrain = ethorithm.make_terrain(seed=1)  # 4 x 4 km with 3 ridges
problem = ethorithm.signal_search_problem(terrain, *phone)
swarm = ethorithm.make("pso")
swarm.initialize(problem, seed=1)
swarm.step(100)  # 30 particles: 3030 measurements

sweep = ethorithm.lane_sweep(problem, lanes=55, per_lane=55)  # 3025 measurements
nearest = sweep.points[sweep.best_index[-1]]
print(f"swarm: {1000 * math.dist(swarm.best_position, phone):.0f} m from the phone")
print(f"sweep: {1000 * math.dist(nearest, phone):.0f} m from the phone")
```

It prints:

```text
swarm: 1 m from the phone
sweep: 29 m from the phone
```

The signal loss, in dB, grows with the distance and with the ground that stands between the two places. It is a simplified model, not one for planning radio links. `signal_field(terrain, *phone, n)` gives it as an `(n, n)` array, to draw beside `terrain.heights_m`; both have the row first, `[y, x]`. `random_search(problem, count, seed)` is another simple search. Both searches work on any `ContinuousProblem` with 2 dimensions, and return a `SearchTrace` with the arrays `points`, `values`, `best_values` and `best_index`. The [guide](https://github.com/ubaoner/ethorithm/blob/main/docs/guide.md#search-for-a-transmitter) says more.

## Algorithms

`algorithms()` lists them, and `make(id).schema()` lists the parameters of one, with range and default.

| Id | Algorithm | Problem |
|----|-----------|---------|
| `pso` | Particle Swarm Optimization | `ContinuousProblem` |
| `ga` | Genetic Algorithm | `ContinuousProblem` |
| `abc` | Artificial Bee Colony | `ContinuousProblem` |
| `ga_binary` | Genetic Algorithm (yes/no) | `BinaryProblem` |
| `aco` | Ant Colony Optimization | `GraphProblem` |
| `mmas` | MAX-MIN Ant System | `GraphProblem` |
| `nearest_untangle` | Nearest Neighbour + Local Search | `GraphProblem` |

Integer parameters also accept whole floats such as `3.0`; `3.5` is a `ValueError`.

## Look inside

`population()` returns a dict of copies:

| Key | Content |
|-----|---------|
| `positions` | `(agents, dims)`; for graph problems the point where each agent starts its tour |
| `fitness` | `(agents,)`; lower is better |
| `roles` | `(agents,)`; the name of each agent's role, such as `"elite"` |
| `role_names` | every role the algorithm has |
| `channels` | more arrays by name, depending on the algorithm |

A channel with data for each agent has shape `(agents, k)`, also when `k` is 1. The edge channel `pheromone` of the ants has shape `(n, n)`: `[i, j]` is the trail on the leg from stop `i` to stop `j`. `food_positions` of the bees has shape `(sources, dims)`. Any other channel shared by all agents has shape `(k,)`. All channels hold floats, so use `tour.astype(int)` to index with a tour.

`set_explain(True)` adds the numbers behind the last step, such as the probability of every stop an ant could have chosen. The [guide](https://github.com/ubaoner/ethorithm/blob/main/docs/guide.md#explain-recording) describes these channels.

## Good to know

- The same seed gives the same result on the same build.
- Wrong arguments raise `ValueError` or `TypeError`. Calling `step`, or reading the population or the best result, before `initialize` raises `RuntimeError`.
- Stepping a graph, van, placement or signal search problem, `solve_exact`, `solve_knapsack`, `kmeans_placement`, `signal_field`, and `lane_sweep` and `random_search` on a placement or signal search problem let other Python threads run. Stepping or searching with your own Python function or score does not. An optimizer takes one call at a time; a second one raises `RuntimeError`.
- A daemon thread that is busy in the library normally neither delays nor disturbs the end of the program. In rare cases, such as a finalizer that runs at that moment in Python before 3.14, it can still crash. To be safe, stop your threads and join them first.
- Ctrl-C stops a long `step(n)`, `solve_exact`, `kmeans_placement`, `lane_sweep` and `random_search`. The run of a graph, van, placement or signal search problem can go on afterwards as if nothing had happened; with your own function or score, an iteration may be left unfinished, as after an exception in it.

## License

MIT, copyright Fadi Labib. The compiled module contains [pybind11](https://github.com/pybind/pybind11), which has a BSD licence; the package brings both texts.
