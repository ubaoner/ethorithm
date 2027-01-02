# Changelog

## Unreleased

- Fix: `held_karp_bound` and `BranchAndBound` could claim too much on maps with legs priced to be avoided (from about 1e13 on maps of ordinary size), or with a huge `upper_bound`: a bound above the shortest tour, and a tour "proven" to be the shortest that was not. Rounding errors grew with the penalties; now the penalties stay small enough. On such maps the proof also needs far fewer nodes. Results on other maps are unchanged.
- `held_karp_bound` and `BranchAndBound` refuse costs so large that every tour is longer than 1e300. Sums overflowed, and the result was infinite.
- `solve_tsp` refuses costs so large that the length of every tour overflows. It returned a list of stops that was not a tour.
- `MultiStart` has a tour after its first start even when the length of every tour overflows. Its best tour stayed empty.
- `RoadNetwork::shortest_paths` refuses a source or target that is not a node. It read and wrote out of bounds.
- Stepping or initializing an optimizer from its own observer or objective throws `std::logic_error`, and so does `GaBinary::breed_from`. It was forbidden but not checked, and could crash or never end.
- An optimizer that was moved from is not initialized: `step()` throws until it is initialized again. It crashed.
- Sizes that would need far too much memory are refused with `std::invalid_argument` before anything is allocated: more than 20,000 cities or stops (`GraphProblem::MAX_COMPUTED_SIZE`) in `GraphProblem::from_points`, the `tsp` generators, `RoadNetwork::tour_problem` and `StopTable`, more than 1,000,000 dimensions (`benchmarks::MAX_DIMS`) in the benchmark functions, populations of more than 100,000,000 coordinates in `pso`, `ga` and `abc`, or of more than 1,000,000,000 bits in `ga`, and an explain recording of more than 1,000,000,000 numbers in `aco` and `mmas`. A `GraphProblem` with your own cost matrix has no such limit.
- `GraphProblem::from_points` says when points are too far apart for a finite distance. The message was about the cost matrix.
- `pso` refuses bounds so wide (around 1e308) that the pulls on a particle could overflow and cancel out. Its velocity became NaN, and the particle was lost for the rest of the run.
- `Ga::decode` refuses bits other than 0 and 1, `lo` above `hi` and a range that is not finite. It returned a meaningless number.
- `ResolvedParams::integer` refuses a negative or too large value. Converting it was undefined.
- `ContinuousProblem` refuses a `known_minimizer` that is not finite.
- Python: Ctrl-C stops `solve_exact` also during its first node, which can take minutes on maps with thousands of stops.
- Python: `max_seconds` of `solve_exact` also stops the search in the middle of a node, the first one included. It was only checked between nodes, and the search could run far past a short limit on large maps. A run stopped this way returns the best tour found so far, with `proven` False. Building the starting tour before the search is not limited.
- **Breaking:** `StopTable` no longer accepts a temporary `RoadNetwork`: such code does not compile any more. The table keeps a reference to the network, which dangled as soon as the temporary was gone. Keep the network in a variable that lives at least as long as the table.
- `RoadNetwork::tour_problem` refuses more than 1,000,000,000 stops times nodes, before it allocates anything. It keeps that many numbers for `route`.
- `held_karp_bound` and `BranchAndBound` are right about legs above 1e300 as long as some tour avoids them, and never put a tour that costs nothing above 0. If every tour is longer than 1e300, `BranchAndBound::run` may be the one to throw.
- Add `signal_search_problem`, "find the phone": where on a map is the signal of a transmitter strongest? `signal_loss_db` is the loss between two places, from the distance and the ground in between, in a simplified model. `signal_field` gives it on an even grid, to draw the map.
- Add `make_terrain`, a made-up landscape (`Terrain`) with ridges on gentle hills. The same seed gives the same heights on every platform. `terrain_height` gives the height at any place.
- Add `heuristics::lane_sweep` and `heuristics::random_search`, two simple searches to compare an optimizer with, for any `ContinuousProblem` with 2 dimensions. Their result, `SearchTrace`, holds every measurement in order and the best so far after each.
- The Python package has them too, under the same names. Stepping or searching a problem made by `signal_search_problem` calls no Python code, so other threads can run.
- Add the example `examples/find_the_phone.cpp`.
- **Results change:** `abc` gives up a food source after 200 failed moves in a row, not 40: the default of `limit` is now 200. With 40, scouts often threw away sources that were still getting better. Runs with default parameters change as soon as a source fails 40 times in a row. For the old results, set `limit` to 40.
- **Results change:** `ga_binary` chooses its mutation rate by itself: the default of `mutation_rate` is now -1, which means automatic, 1 / number of choices. The old default, 0.05, suited 20 choices and was far too high for 200. Values from 0 to 1 still set a fixed rate, and 0 still turns mutation off. For the old results, set `mutation_rate` to 0.05. `schema()` gives the range as -1 to 1, but numbers between -1 and 0 are refused.
- **Results change:** `ga` does the same with 3 / number of bits, where an individual has dimensions * `bits_per_dimension` bits. The old default, 0.01, was too low for few dimensions. For the old rate, set `mutation_rate` to 0.01.
- **Results change, breaking:** the bits of `ga` are a Gray code, in which neighbouring numbers differ in one bit. In plain binary they can differ in many, such as 0111 and 1000, and a population on the wrong side of such a step could stay beside the minimum for good. The channel `chromosome` holds the Gray code, and the new parameter `gray_code` set to 0 brings plain binary back. For all the old results of `ga`, set `gray_code` to 0 and `mutation_rate` to 0.01.
- **Breaking:** `Ga::decode` needs a fifth argument, `gray_code`: true for the bits of a run with default parameters, false for plain binary numbers, as before. Without it, old code would still compile and read the new bits wrongly.
- **Results change:** `aco` gives the same tours whether a map is in kilometres or in metres. Every trail started at 1, whatever the size of the map, so on maps in metres the first trails of the ants hardly counted, and on enormous ones they never did. The default of `initial_pheromone` is now 0, which means automatic: `ant_count` / length of a nearest-neighbour tour. Evaporation then stops at 1e-12 of that start, not at 1e-12. Values from 0.001 to 10 still set a fixed start and give the same results as before. For the old default results, set `initial_pheromone` to 1.

## 0.10.0

- `abc` always publishes what every bee's last move was, in seven new channels: `move_from`, `move_from_fitness`, `move_partner`, `move_partner_position`, `move_dimension`, `move_kept` and `move_trials`. Two snapshots of the sources cannot show it, because bees move one after another.
- `abc` always publishes `onlooker_shares`, each source's share of the lottery by which the onlookers choose. An observer sees it when `onlooker` starts.
- Add `placement_problem`, "place the stations": where should stations go so that the average straight-line trip from a home to its nearest one is shortest? `placement_trips` gives every home's station and trip, the average and the longest.
- Add `make_town`, a made-up town with homes in clusters of uneven size. The same seed gives the same town on every platform.
- Add `heuristics::kmeans_placement`: stations at the centres of the groups of homes that k-means finds, a simple rule to compare with.
- The Python package has them too: the channels, `placement_problem`, `placement_trips` and its result `PlacementTrips`, `make_town` and `kmeans_placement`. A `ContinuousProblem` made by `placement_problem` calls no Python code, so stepping it lets other threads run.
- Add the example `examples/place_playgrounds.cpp`.
- The results of `abc` are unchanged, and a test now pins them.

## 0.9.0

- Add yes/no problems: `BinaryProblem` is a number of choices and a score to minimise, a new kind beside continuous and graph problems (`ProblemKind::Binary`). `make_binary` makes its optimizers.
- Add the `ga_binary` optimizer (`Family::Evolutionary`): a genetic algorithm with one gene per choice. Its parameters are those of `ga` without `bits_per_dimension`, but `mutation_rate` defaults to 0.05; about 1 / number of choices is a good start. It always publishes the channels `chromosome`, `parents`, `crossover_point` and `mutated_bits`. A NaN score counts as infinity.
- Add `GaBinary::breed_from` and `GaBinary::child_of`, in Python too: choose the parents of the next generation yourself, keep them if you like, and add children made by hand from two parents and a cut (`HandMadeChild`). If the score throws in `breed_from`, the run is as it was before.
- Add `knapsack_problem`, "pack the van" (0/1 knapsack), with whole-number weights and two rules for a load over the limit: worthless, or a penalty per unit. Under the first, a tight limit gives the search little to learn from.
- Add `exact::solve_knapsack`: the best load, for at most 64 parcels, where the smaller of the limit and the total weight is at most 500,000. Beyond that it throws.
- The Python package has them too: `BinaryProblem`, `make("ga_binary")`, `knapsack_problem`, `solve_knapsack` and its result `ExactLoad`.
- Add a benchmark, `bench/knapsack_quality.cpp`, with results in `docs/benchmarks.md`, and the example `examples/pack_van.cpp`.
- `ga` now shares its operators with `ga_binary` through the internal `detail::BitBreeding`. Its results are unchanged, and a test now pins them.
- A `switch` over `ProblemKind` without a `default` may now warn about the new value.

## 0.8.0

- **Breaking:** The built-in optimizers, `Aco`, `Mmas`, `Pso`, `Ga`, `Abc` and `NearestUntangle`, are `final`: a class that derives from one of them no longer compiles. To write your own optimizer, derive from `ContinuousOptimizer` or `GraphOptimizer`.
- **Breaking:** Copying or moving an optimizer through its base class, `Optimizer<Problem>`, no longer compiles, and nor does it through `detail::AntColony`, the base of `aco` and `mmas`. `r = other;` with such a reference copied only the base's part and left the rest of the object stale. Copying and moving `aco`, `mmas`, `pso` and the other concrete classes works as before.
- A test covers the ants on a map with two stops in the same place, where the leg between them costs nothing. No test noticed when the guard for it was removed.
- The tests read damaged TSPLIB files, made from a fixed seed. `ETHORITHM_BUILD_FUZZ` (default off, LLVM Clang only) builds a libFuzzer target for the reader.
- `tools/mutation_check.py` breaks the algorithms one line at a time and checks that the tests notice. A new test covers `pso`'s speed limit, which no test checked after the start.
- `docs/benchmarks.md` shows the run times with the faster ants. The tour lengths are as before.
- `aco` and `mmas` run faster, most of all without `local_search` and with the default `alpha` of 1: how strongly distance attracts the ants is computed once per `initialize`, not again at every step. Results are unchanged, to the last bit.
- `aco` and `mmas` each hold one more n × n table of doubles for this, about 200 MB at the 5,000-stop limit.
- `aco` and `mmas` now derive from `detail::AntColony`, in `ethorithm/detail/ant_colony.hpp`. That header is installed, but the class is internal and not part of the public API.

## 0.7.0

- Add a Python package in `python/`: every algorithm, the exact solver and the TSPLIB reader, with state as NumPy arrays and your own Python functions as objectives. It needs Python 3.10 or newer; [python/README.md](python/README.md) shows how to install it.
- CI builds and tests Python wheels for Linux, macOS and Windows, and the source package.
- `set_explain(true)` that runs out of memory leaves explain recording off, and the run can go on. The flag stayed on without its storage, and the next step wrote out of bounds.

## 0.6.0

- Add the `ga` optimizer (`Family::Evolutionary`): a genetic algorithm for continuous problems, with binary chromosomes, tournament selection, single-point crossover, bit-flip mutation and elitism. The channels `chromosome`, `parents`, `crossover_point` and `mutated_bits` show how each individual came about; they are published with or without explain recording. A NaN objective value counts as infinity.
- Add the `abc` optimizer (`Family::Swarm`): Artificial Bee Colony for continuous problems, with employed bees, onlookers that prefer better food sources, and a scout that replaces a source after more than `limit` failed moves. The channels `source_index`, `food_positions`, `food_fitness` and `trials` show the sources and which one each bee worked on; they are published with or without explain recording. A NaN objective value counts as infinity.
- A `pso` particle whose first objective value is NaN takes its first finite value as its personal best. Its personal best stayed at its starting point forever. Runs without NaN are unchanged.
- `pso` no longer steers towards the origin while it has not found a finite objective value: until then, `best()` is the first particle's starting point, which lies inside the bounds. It was all zeros, even with bounds that exclude 0. Runs with a finite value among the starting points are unchanged.

## 0.5.0

- Add the `mmas` optimizer (`Family::Ants`): MAX-MIN Ant System. One tour lays pheromone per iteration, and every trail stays within limits published in the `trail_limits` channel. Its explain channels are ACO's plus `explain_deposit_source`. It takes the same `local_search` parameter as ACO.
- Add `heuristics::NeighbourLists` and a `heuristics::local_search` overload that uses it: a faster polish that only tries moves joining a stop to one of its nearest. `aco` and `mmas` gain the matching `neighbour_count` parameter; with the default 0, results are unchanged. On maps with groups of stops close together, the count must be well above the size of the largest group.
- Add `tsplib::read` and `tsplib::load`: maps in the TSPLIB format, with its rounded distances, up to `tsplib::MAX_STOPS` (5000) stops.
- `GraphProblem::is_symmetric()` compares the two directions of a leg by relative difference only, as documented. Costs that differ by direction no longer count as symmetric for being tiny (around 1e-10); the full `heuristics::local_search` could run forever on them. Functions that need symmetric costs now throw `std::invalid_argument` there, and `aco` deposits only in the direction each ant walked.
- Add a tour quality benchmark, `bench/tour_quality.cpp`, with results in `docs/benchmarks.md`. `ETHORITHM_BUILD_BENCH` (default off) builds it.
- A test that hangs fails after 120 seconds under CTest.

## 0.4.1

- ACO explain recording gains the `explain_raw_tours` channel: each ant's walk before `local_search` polishes it. `explain_choices` describes this walk; pairing it with `tour` was wrong with `local_search` 1.
- ACO on asymmetric problems deposits pheromone only in the direction each ant walked. Symmetric problems are unchanged.
- The 1-tree behind `exact::BranchAndBound` keeps every forced edge at any cost scale; with costs near 1e12 and above a forced edge could lose to a cheaper one.
- PSO's initial velocities respect `max_velocity_fraction` below 0.1. Runs with 0.1 or more, including the default 0.2, are unchanged.
- `exact::estimate(n)` stays finite for any `n`: it clamps `n` to 1000 instead of 2000.
- `exact::BranchAndBound::lower_bound()` returns 0 before the first `run()`. It returned the starting tour's length, which is not a lower bound.
- `StopTable` keeps at most a quarter of spare room for its routes. Depending on the standard library, it could hold almost twice what the routes need.
- Add buildable examples in `examples/`: solve a tour, optimize your own function, route on a street network and draw the README picture. CTest runs them when tests are on; `ETHORITHM_BUILD_EXAMPLES` turns them off.
- Split the documentation: the README is a short introduction, and the details are in `docs/guide.md`.
- CI also builds and tests on macOS and Windows, and runs the tests under AddressSanitizer and UndefinedBehaviorSanitizer.

## 0.4.0

- Add `StopTable`: walking distances and compact street routes among a fixed pool of stops on a `RoadNetwork`, computed on demand (`ensure`, `ensure_some`) and sliced per selection (`subproblem`, with costs equal to `tour_problem`'s). `RoadNetwork` gains `edge_index`, `edge_count`, `nodes` and `shortest_paths`.
- Add `heuristics::nearest_neighbour`, `two_opt`, `or_opt`, `local_search` and `MultiStart` for symmetric tour problems; `GraphProblem` gains `costs()` and `is_symmetric()`.
- Add `bounds::held_karp_bound`: the Held-Karp 1-tree lower bound with subgradient ascent.
- Add `exact::BranchAndBound`: an incremental branch-and-bound exact solver on 1-tree bounds.
- ACO gains the `local_search` parameter (default 0): 1 polishes each ant's tour with 2-opt + Or-opt before it deposits. With 0, results are unchanged.
- Add the `nearest_untangle` optimizer (`Family::Heuristic`): the nearest-neighbour tour, improved by one local-search move per iteration.
- Existing behaviour and results are unchanged.

## 0.3.0

- Add `ethorithm::exact::solve_tsp`: an exact Held-Karp tour solver for problems of 3 to `MAX_EXACT_STOPS` (18) stops. It returns the optimal closed tour starting at node 0 and its length, reads `cost(i, j)` as given (asymmetric costs work), and throws `std::invalid_argument` outside the supported size. `exact::estimate(n)` gives the textbook upper bound on steps and memory (n^2 * 2^n steps, n * 2^n doubles) for explanations. Existing behaviour is unchanged.
- Add `RoadNetwork`: a street graph (nodes plus weighted edges) whose `tour_problem(name, stops)` builds a `GraphProblem` from Dijkstra shortest-path distances between chosen stops, and `route(a, b)` returns the node path between two stops. Unreachable stops are reported by name. Existing behaviour is unchanged.

## 0.2.0

- Add opt-in explain recording: `OptimizerBase::set_explain(bool)` and `explain()`. With it on, `population()` carries `explain_*` channels (PSO: `explain_momentum`, `explain_cognitive`, `explain_social`, `explain_clamped`; ACO: `explain_choices`, `explain_deposit`). Off by default; results and random sequence are unchanged.

## 0.1.0

- Initial release with PSO and ACO.
