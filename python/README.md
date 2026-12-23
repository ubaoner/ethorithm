# Ethorithm

Nature-inspired optimisation you can look inside: step through a particle swarm, an ant colony or a genetic algorithm, read every agent's state as NumPy arrays, and check tours against a proven optimum.

This is the Python package of the C++ library [Ethorithm](https://github.com/ubaoner/ethorithm). It needs Python 3.10 or newer, and NumPy.

## Install

<!-- PUBLISH: replace the next sentence and the commands with `pip install ethorithm`, BEFORE the version tag: PyPI
shows this file as it is in the uploaded package. -->
There is no release on PyPI yet. Install it from a copy of the repository, with a C++17 compiler (GCC 13 or Clang 17, or newer):

```bash
git clone https://github.com/ubaoner/ethorithm.git
python3 -m venv venv
source venv/bin/activate
pip install ./ethorithm/python
```

Debian and Ubuntu need `sudo apt install python3-venv` first. On Windows, the third line is `venv\Scripts\activate`.

<!-- PUBLISH: "will have" becomes "has". -->
The first release will have ready-made wheels for the standard Python 3.10 to 3.15 on:

- Linux, x86-64, with glibc 2.28 or newer (such as Debian 10, Ubuntu 20.04 or RHEL 8, and later)
- macOS 11 or newer, on Apple silicon
- Windows, 64-bit x86

There are none for Alpine Linux (musl), 32-bit systems, PyPy or free-threaded Python. There, `pip` compiles the source package, which nobody has tested.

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

`solve_exact` needs symmetric costs. Its result has the fields `tour`, `length` and `proven`. It stops after about `max_seconds` (default 10) and then returns the best tour it has, with `proven` False. On maps with a thousand stops or more, it can take longer than that.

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

## Algorithms

`algorithms()` lists them, and `make(id).schema()` lists the parameters of one, with range and default.

| Id | Algorithm | Problem |
|----|-----------|---------|
| `pso` | Particle Swarm Optimization | `ContinuousProblem` |
| `ga` | Genetic Algorithm | `ContinuousProblem` |
| `abc` | Artificial Bee Colony | `ContinuousProblem` |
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
- Stepping a graph problem and `solve_exact` let other Python threads run. An optimizer takes one call at a time; a second one raises `RuntimeError`.
- A daemon thread that is busy in the library normally neither delays nor disturbs the end of the program. In rare cases, such as a finalizer that runs at that moment in Python before 3.14, it can still crash. To be safe, stop your threads and join them first.
- Ctrl-C stops a long `step(n)` and `solve_exact`. A graph problem's run can go on afterwards as if nothing had happened; in a continuous one, an iteration may be left unfinished, as after an exception in your function.

## License

MIT, copyright Fadi Labib. The compiled module contains [pybind11](https://github.com/pybind/pybind11), which has a BSD licence; the package brings both texts.
