# Guide

The [README](../README.md) shows what the library is for and how to install it. This guide covers the details. The [examples](../examples/) are complete programs you can build and run.

- [Watch the phases](#watch-the-phases)
- [Snapshots](#snapshots)
- [Explain recording](#explain-recording)
- [Yes/no problems](#yesno-problems)
- [Place stations](#place-stations)
- [Search for a transmitter](#search-for-a-transmitter)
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

## Which algorithm, which settings

- **Tours:** switch on the polish. `local_search` 1 with a short neighbour list, such as `neighbour_count` 10, is what makes `aco` and `mmas` good on larger maps; [the benchmark](benchmarks.md) shows how much. Without it, prefer `mmas`. If many stops lie close together in groups, [choose the count with care](#baselines-bounds-and-exact-solvers).
- **Units:** `aco` and `mmas` give the same tours whether a map is in kilometres or in metres, up to rounding. For `aco` that holds for the default `initial_pheromone`, 0, which means automatic: `ant_count` / length of a nearest-neighbour tour. A value from 0.001 to 10 sets a fixed start.
- **Placing stations:** use `abc`. `pso` often finds the same layout, but its bad runs are very bad.
- **Functions of real numbers:** start with `abc`. In curved valleys, such as `rosenbrock`, try `pso`. `ga` is worth showing rather than choosing here: it makes good pictures of evolution, but `abc` or `pso` usually match or beat it.
- **`pso` on landscapes with many dips:** try `cognitive` 2 and `max_velocity_fraction` 0.5. The swarm then settles later. In curved valleys these settings hurt.

## Snapshots

`population()` returns a snapshot by value. Keep it in a local before calling `channel()`, because the returned pointer refers into that snapshot:

```cpp
auto pop = optimizer->population();
const ethorithm::Channel* velocity = pop.channel("velocity");
```

`mmas` also publishes its trail limits, whether explain recording is on or not: the global channel `trail_limits` holds two numbers, the lowest and the highest pheromone a leg can have. An observer sees the previous round's limits until the `clamp` phase has run.

## Explain recording

Explain recording is opt-in and off by default. With `set_explain(true)` (before or after `initialize`), `population()` adds `explain_*` channels showing the numbers behind the most recent step. It never changes the random sequence or the results, and uses no memory while off. `nearest_untangle` has no explain channels. `ga`, `ga_binary` and `abc` need no recording: `population()` always carries the channels listed for them here.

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
| `ga` | `chromosome` | agent / bits | All bits of the agent, dimension after dimension, most significant bit first; bits = dimensions * `bits_per_dimension`. They are a [Gray code](#the-bits-of-ga) unless `gray_code` is 0 |
| `ga` | `parents` | agent / 2 | Rows of both parents in the population before the step; an elite points to itself |
| `ga` | `crossover_point` | agent / 1 | Index of the first bit from the second parent; 0 means a copy of the first |
| `ga` | `mutated_bits` | agent / bits | 1.0 if mutation flipped that bit, else 0.0 |
| `ga_binary` | `chromosome` | agent / n | One bit for each of the n choices; the same numbers as the agent's position |
| `ga_binary` | `parents` | agent / 2 | As for `ga` |
| `ga_binary` | `crossover_point` | agent / 1 | As for `ga` |
| `ga_binary` | `mutated_bits` | agent / n | As for `ga` |
| `abc` | `source_index` | agent / 1 | The food source the bee last worked on |
| `abc` | `food_positions` | global / F * dimensions | The points of the F = `food_sources` sources, source after source |
| `abc` | `food_fitness` | global / F | Objective value of each source, lower is better; not the weight onlookers choose by |
| `abc` | `trials` | global / F | Failed moves of each source since it last improved or was abandoned |
| `abc` | `onlooker_shares` | global / F | Each source's share of the lottery by which onlookers choose; adds up to 1 |
| `abc` | `move_from` | agent / dimensions | The source's point just before the bee's move |
| `abc` | `move_from_fitness` | agent / 1 | Its objective value then |
| `abc` | `move_partner` | agent / 1 | The other source used; -1 if none |
| `abc` | `move_partner_position` | agent / dimensions | That source's point then; without a partner, the same as `move_from` |
| `abc` | `move_dimension` | agent / 1 | The dimension drawn to be changed; -1 if none |
| `abc` | `move_kept` | agent / 1 | 1.0 if the source moved to the point tried, else 0.0 |
| `abc` | `move_trials` | agent / 1 | The source's failed moves right after the move |

```cpp
ethorithm::Pso pso;
pso.set_explain(true);
pso.initialize(ethorithm::benchmarks::sphere(), {}, 1);
pso.step();
const auto pop = pso.population();  // keep the snapshot: channel() points into it
const auto* social = pop.channel("explain_social");
```

Once explain is on and the optimizer is initialized, all its `explain_*` channels exist. These are zero-filled until the next step, also when you switch explain on in the middle of a run.

To draw where the children of `ga` or `ga_binary` come from, keep the snapshot from before the step, because `parents` refers to its rows. Or read `population()` in an observer when `evaluate` starts: until `replacement` has run, `chromosome`, positions, fitness and roles are still the old population's, while the other three channels already describe the children. The new roles appear only after `replacement`. Use them to find the elites: an agent that points to itself need not be one, because a child can have the same parent twice, and that parent can be its own row. Before the first step, every agent points to itself.

`explain_choices` is by far the largest channel: ants * (n-1) * n doubles of 8 bytes. With 20 ants and 1,000 stops that is 20 * 999 * 1,000 * 8 bytes, about 160 MB, and every `population()` snapshot copies it. A recording of more than 1,000,000,000 numbers is refused.

### The bits of `ga`

`ga` turns every coordinate into `bits_per_dimension` bits, which stand for a whole number on a grid over the bounds. By default they are a Gray code, in which neighbouring numbers always differ in one bit, so the bits in `chromosome` are not the number written in binary. To read them, go from the first, most significant bit to the last: each bit says whether the binary digit differs from the one before it. So 0110 in Gray code is 0100 in binary, which is 4, and 1000 is 1111, the largest number. In C++, `Ga::decode` does this; its last argument says whether the bits are a Gray code. The agents' positions are already decoded.

With `gray_code` 0 the bits are the plain binary number. That is easier to read, but neighbours can differ in many bits, such as 0111 and 1000. If the best place is just past such a step, the whole population can get stuck on the wrong side of it, and more steps do not help.

The default `mutation_rate`, -1, means automatic: 3 / number of bits of an individual, so three flips per child on average. A value from 0 to 1 sets a fixed chance.

### The bees of `abc`

In `abc`, the agents are the bees and the food sources are in the global channels. Rows 0 to F-1 are the employed bees, each on its own source, and rows F to 2F-1 the onlookers. A bee's position is the point it last tried, which its source took over only if it was better. The channels are up to date at the start of every phase. When a source has been abandoned, the bee in its row has the role `scout` until the next step's `employed` phase has run, and stands on the source's new, random point.

`onlooker_shares` is the chance of each source to be chosen by an onlooker. It is set after the employed bees have moved, so an observer sees it when `onlooker` starts, and it stays as it is until that phase starts again. What the onlookers find therefore does not show in it. Before the first `onlooker` phase it is all zeros. If the weights add up to 0 or to infinity, all sources have the same share.

The `move_*` channels record each bee's last move. Use them rather than two snapshots of the sources: bees move one after another, so when two onlookers choose the same source, the second starts where the first left it. The point tried is the bee's position, its value the bee's fitness, and the source is `source_index`. A bee's row changes only when the bee moves: read the employed bees' moves when `onlooker` starts, and the onlookers' when `scout` starts. A scout's row is overwritten once more when it lands: `move_from` is the abandoned point, partner and dimension are -1, kept is 1 and trials 0. A move that would leave the bounds is clamped to them, so a bee whose source lies on a bound can end where it started. Before the first step, `move_from` is the bee's own point, partner and dimension are -1, kept and trials 0.

## Yes/no problems

A `BinaryProblem` is a number of yes/no choices and a score to minimise. `ga_binary` (`GaBinary`, or `make_binary("ga_binary")`) searches it with one gene per choice. The score gets one entry per choice, 1 for yes and 0 for no. This one asks for exactly 3 of 8 offers, as cheap as possible; each offer too many or too few costs 100:

```cpp
#include <ethorithm/ethorithm.hpp>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

int main() {
  const std::vector<double> prices = {7, 3, 9, 4, 8, 2, 6, 5};
  const ethorithm::BinaryProblem offers("offers", prices.size(), [&](const std::vector<std::uint8_t>& x) {
    double total = 0.0;
    int count = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
      if (x[i]) {
        total += prices[i];
        ++count;
      }
    }
    return total + 100.0 * std::abs(count - 3);
  });
  ethorithm::GaBinary ga;
  ga.initialize(offers, {}, 1);
  for (int generation = 0; generation < 50; ++generation) ga.step();

  std::cout << "score " << ga.best().fitness << ", offers";
  for (std::size_t i = 0; i < prices.size(); ++i) {
    if (ga.best().position[i] == 1.0) std::cout << " " << i;
  }
  std::cout << "\n";
}
```

It prints:

```text
score 9, offers 1 3 5
```

In Python, the score gets a float64 array of 0.0 and 1.0:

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

Lower is better, so to maximise something, return its negative. A NaN score counts as infinity. A problem has 1 to `BinaryProblem::MAX_SIZE` (10,000) choices.

`ga_binary` has the parameters of `ga` without `bits_per_dimension`. Its `mutation_rate` is the chance that each choice of a child flips. The default, -1, means automatic: 1 / number of choices, so one flip per child on average. A value from 0 to 1 sets a fixed chance, and 0 turns mutation off. No fixed number suits every size: 0.05 flips one of 20 choices, but ten of 200, and then good answers are destroyed as fast as they are found.

### Choose the parents yourself

`breed_from(picks)` breeds the next generation of `ga_binary` from individuals you pick, in place of `step()`. `child_of(parent_a, parent_b, cut)` shows a single child first, and changes nothing:

```cpp
#include <ethorithm/ethorithm.hpp>
#include <iostream>

int main() {
  ethorithm::GaBinary ga;
  ga.initialize(ethorithm::knapsack_problem({12, 7, 11, 8, 9, 6}, {24, 13, 23, 15, 16, 11}, 30), {}, 1);

  std::cout << "child:";
  for (int choice : ga.child_of(5, 12, 3)) std::cout << " " << choice;  // 0 to 2 from row 5, the rest from row 12
  std::cout << "\n";

  ga.breed_from({5, 12, 4}, true, {{5, 12, 3}});  // keep the three picks, and add that child
  const auto next = ga.population();
  std::cout << "first five:";
  for (std::size_t i = 0; i < 5; ++i) std::cout << " " << next.role_names[next.roles[i]];
  std::cout << "\n";
}
```

It prints:

```text
child: 1 0 1 1 0 1
first five: elite elite elite offspring offspring
```

The picks are rows of `population()`, at least two different ones. The new generation holds, in this order:

1. With `keep_picks`, the picks, unchanged. They have the role `elite`, and `parents` names the row each came from, twice.
2. The children you made by hand, each a `HandMadeChild` of two rows and a cut. They do not mutate, and any individual can be a parent.
3. In all other places, children of two different picks drawn at random. They are always cut, at a random point, and then mutate at `mutation_rate`.

The cut means what the channel `crossover_point` shows: the first choice taken from the second parent. All choices before it come from the first parent, and 0 copies the first parent. `crossover_rate`, `tournament_size` and `elitism` do not apply here. Phases, channels, `best()` and `iteration()` go on as in a step, and `step()` continues from the new population.

Bad arguments throw `std::invalid_argument`: fewer than two different picks, a row or cut out of range, kept picks that leave no place for a child, or more children than places. If the call throws, also when the score does, the run is as it was before. The one exception is an observer that throws in `on_iteration_end`: by then the new generation is complete, and it stays.

In Python, both are methods of the optimizer: `ga.breed_from([5, 12, 4], keep_picks=True, children=[(5, 12, 3)])` and `ga.child_of(5, 12, 3)`.

### Pack the van

`knapsack_problem(weights, values, limit)` is the 0/1 knapsack problem: choice i puts parcel i in the van. A load within the limit, also one exactly at it, costs minus its value. The last argument sets what a heavier load costs:

| Rule | Cost of a load over the limit |
|------|-------------------------------|
| `Overweight::Worthless` (default; `"worthless"` in Python) | 1, however heavy; an empty van costs 0 |
| `Overweight::PenaltyPerUnit` (`"penalty"`) | `penalty` * (weight - limit) - value |

Under `worthless`, all overweight loads look alike. With a tight limit, most loads are overweight and the search has little to learn from. Use the penalty rule there: a load that is closer to fitting costs less. From [the benchmark](benchmarks.md#yesno-problems), with 200 generations, default parameters and the limit at 5% of the total weight, out of 100 runs each:

| Parcels | Rule | Reached the best | Found a legal load |
|---:|---|---:|---:|
| 20 | worthless | 23 | 28 |
| 20 | penalty | 100 | 100 |
| 50 | worthless | 0 | 0 |
| 50 | penalty | 60 | 100 |

With the penalty rule, `best()` can be overweight until a better legal load is found, so check its weight.

Left out, `penalty` is twice the largest value (1 if all values are 0). That keeps every overweight load worse than the best legal one: unloading at most one parcel for each unit over the limit makes a load legal, and no parcel is worth more than the largest value. A penalty at or below the largest value may let an overweight load win.

Weights and the limit are whole numbers, so that sums are exact and a load at the limit is never a rounding question. For fractions, use a smaller unit, such as grams instead of kilograms. There are 1 to 10,000 parcels, each weighing 0 to `MAX_PARCEL_WEIGHT` (1,000,000,000). Values are finite and not negative, with a finite sum. The limit is not negative. A penalty is finite, above 0, and only allowed with the penalty rule. Anything else throws `std::invalid_argument`.

`exact::solve_knapsack(weights, values, limit)` finds the most valuable load within the limit by dynamic programming over weight. It takes at most `exact::MAX_EXACT_ITEMS` (64) parcels, and the smaller of the limit and the total weight must be at most `exact::MAX_EXACT_LIMIT` (500,000). Beyond that it throws; it never approximates, so `proven` is true in every result.

## Place stations

Where should a town put its fire stations, shops or playgrounds, so that the average trip from a home to the nearest one is shortest? `placement_problem(homes, stations)` is that question as a `ContinuousProblem`, for the optimizers that search for numbers: `abc`, `pso` and `ga`. A layout of the stations is the list `x0, y0, x1, y1, ...`, in kilometres, and its value is the average trip. Trips are straight lines.

`placement_trips(homes, layout)` tells what a layout means for every home:

```cpp
#include <ethorithm/ethorithm.hpp>
#include <iostream>
#include <vector>

int main() {
  const std::vector<ethorithm::Point2> homes = {{0, 0}, {3, 4}, {6, 8}};
  const ethorithm::PlacementTrips trips = ethorithm::placement_trips(homes, {0, 0, 6, 8});  // two stations
  for (std::size_t i = 0; i < homes.size(); ++i) {
    std::cout << "home " << i << ": station " << trips.nearest[i] << ", " << trips.km[i] << " km\n";
  }
  std::cout << "average " << trips.average << " km, longest " << trips.longest << " km\n";
}
```

It prints:

```text
home 0: station 0, 0 km
home 1: station 0, 5 km
home 2: station 1, 0 km
average 1.66667 km, longest 5 km
```

A home as far from one station as from another counts for the one with the lower number. `average` is the problem's value of the same layout, to the last bit.

To try it out, `make_town(homes, clusters, size, seed)` makes up a town of `size` by `size` kilometres, with the homes in clusters of uneven size. Homes stand on whole metres, so `size` is at least 0.001. The same seed gives the same town on every platform. `heuristics::kmeans_placement(homes, stations, seed)` gives a simple rule to compare with: a station at the centre of each group of homes that k-means finds, the best of 10 starts. A fourth argument sets another number of starts, up to `heuristics::MAX_KMEANS_STARTS` (10,000).

```cpp
#include <ethorithm/ethorithm.hpp>
#include <cmath>
#include <iostream>

int main() {
  const auto homes = ethorithm::make_town(300, 5, 4.0, 1);  // 300 homes in 5 clusters, 4 x 4 km
  ethorithm::Abc hive;
  hive.initialize(ethorithm::placement_problem(homes, 3), {}, 1);
  for (int step = 0; step < 150; ++step) hive.step();

  const auto rule = ethorithm::heuristics::kmeans_placement(homes, 3, 1);
  std::cout << "hive: " << std::round(1000 * hive.best().fitness) << " m\n";
  std::cout << "k-means: " << std::round(1000 * ethorithm::placement_trips(homes, rule).average) << " m\n";
}
```

It prints:

```text
hive: 388 m
k-means: 393 m
```

k-means minimises the squares of the distances, not the distances, so its layout is a good one that need not be the best. Neither result is proven to be the best: the library has no exact solver for this problem.

In Python, the functions have the same names: `ethorithm.placement_problem(homes, 3)`, with `homes` as an array of shape `(n, 2)`, and `placement_trips`, `make_town` and `kmeans_placement`. The [Python README](../python/README.md#place-stations) has an example.

The search stays in the box around all homes, because no place outside it is better. If all homes agree in one direction, such as on one straight street, the box gets half a kilometre either way. There are 1 to `MAX_HOMES` (100,000) homes with coordinates up to `MAX_HOME_COORDINATE` (1,000,000 km) either way, and 1 to `MAX_STATIONS` (100) stations, also in a layout for `placement_trips`, whose coordinates go up to `MAX_STATION_COORDINATE` (2,000,000 km) either way. Anything else throws `std::invalid_argument`.

## Search for a transmitter

Somewhere in the mountains a phone sends a signal, and a receiver can measure it at any place. Where is the phone? `signal_search_problem(terrain, phone_x, phone_y)` is that question as a `ContinuousProblem`, for the optimizers that search for numbers: `pso`, `ga` and `abc`. Its two numbers are a place on the map, `x` and `y` in kilometres, and its value is the signal loss there in dB.

```cpp
#include <ethorithm/ethorithm.hpp>
#include <cmath>
#include <iostream>

int main() {
  const auto terrain = ethorithm::make_terrain(1);  // 4 x 4 km with 3 ridges
  const auto problem = ethorithm::signal_search_problem(terrain, 3.1, 2.7);
  const auto metres_away = [](double x, double y) { return std::round(1000 * std::hypot(x - 3.1, y - 2.7)); };

  ethorithm::Pso swarm;
  swarm.initialize(problem, {}, 1);
  for (int step = 0; step < 100; ++step) swarm.step();
  const auto place = swarm.best().position;
  std::cout << "swarm: " << metres_away(place[0], place[1]) << " m away, " << swarm.evaluations() << " measurements\n";

  const auto sweep = ethorithm::heuristics::lane_sweep(problem, 55, 55);
  const auto best = sweep.points[sweep.best_index.back()];
  std::cout << "sweep: " << metres_away(best.x, best.y) << " m away, " << sweep.points.size() << " measurements\n";
}
```

It prints:

```text
swarm: 1 m away, 3030 measurements
sweep: 29 m away, 3025 measurements
```

### The signal

`signal_loss_db(terrain, phone_x, phone_y, x, y)` is the loss between two places. Lower is better. It is 0 at the phone and up to a metre from it, and never below 0. It is the sum of two parts:

- **Distance:** `20 * log10(d)`, where `d` is the straight distance on the map in metres, at least 1. Ten times as far away costs 20 dB.
- **Obstruction:** a straight line joins the two antennas, each 2 m above its ground (`ANTENNA_HEIGHT_M`). At 64 evenly spaced places between them (`SIGHT_LINE_SAMPLES`), every metre of ground above the line costs 0.02 dB (`OBSTRUCTION_DB_PER_METRE`), up to 40 dB in all (`MAX_OBSTRUCTION_DB`).

Ridges can therefore make a place better than all around it, although the phone is somewhere else. This is a simplified model to search in, not one for planning radio links: it knows no frequency, no reflections and no bending of waves around a ridge. Exchanging the two places gives the same loss.

`signal_field(terrain, phone_x, phone_y, n)` gives the loss on an even grid of `n * n` places over the whole map, edges included, row by row with `y` in the outer loop. `n` is 2 to `MAX_SIGNAL_FIELD` (1024).

### The terrain

`make_terrain(seed, size_km, ridges, cells)` makes up a square landscape: gentle hills up to 30 m high, and on them long ridges of 200 to 450 m. The defaults are 4 km, 3 ridges and 128 cells. With 0 ridges, only the hills are left. Below 4 km, all heights shrink with the size. `cells` only sets how finely the landscape is measured. The same arguments give the same heights on every platform, but the loss, which needs a logarithm, can differ in the last digits.

A `Terrain` is a plain struct, so you can also fill in your own: `size_km`, `cells`, and `(cells + 1) * (cells + 1)` heights in metres, row by row with `y` in the outer loop. `terrain_height(terrain, x, y)` interpolates between the four heights around a place.

`size_km` is 0.1 to 1,000,000, `ridges` at most 12 (`MAX_RIDGES`) and `cells` 16 to 512. Your own heights go up to 100,000 m (`MAX_TERRAIN_HEIGHT`) up or down. The phone and every place asked about must be on the map, because nothing is known about the ground outside. Anything else throws `std::invalid_argument`, also from the problem's `evaluate`; the optimizers stay on the map by themselves.

### Simple searches to compare with

Two searches that do not learn from what they measure work on any `ContinuousProblem` with 2 dimensions:

- `heuristics::lane_sweep(problem, lanes, per_lane)` cuts the box into `lanes * per_lane` equal rectangles and measures the middle of each, lane by lane, back and forth, as a single aircraft searches an area.
- `heuristics::random_search(problem, count, seed)` measures `count` random places.

Both return a `SearchTrace` with one entry per measurement in each list: `points`, `values`, `best_values` (the lowest value so far) and `best_index` (which measurement gave it). A NaN value never becomes the best. Both take at most `heuristics::MAX_MEASUREMENTS` (1,000,000) measurements.

In Python, all of this has the same names directly in `ethorithm`, and `heights_m` and the field are arrays with the row first: `[y, x]`. The [Python README](../python/README.md#search-for-a-transmitter) has an example.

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

The table keeps a reference to the network, which must outlive it. Passing a temporary network does not compile.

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
