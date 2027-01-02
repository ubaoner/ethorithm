# Benchmarks

How close to the shortest tour do the ants get, and how long do they take? The program [bench/tour_quality.cpp](../bench/tour_quality.cpp) answers both for random maps, and for TSPLIB maps you give it.

## Run it

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DETHORITHM_BUILD_BENCH=ON
cmake --build build
./build/bench/tour_quality
```

The option is off by default. Use a Release build: the times mean nothing without optimisation.

## Results

Measured on 2026-12-24 with version 0.8.0 (see the changelog) on an Intel Core i9-14900K, built with GCC 13.3.0. The gaps of `aco`, with and without polish, were measured again on 2027-01-02, after its trails got a new start. All other gaps came out the same. The times are still those of 2026-12-24: the new start adds one nearest-neighbour tour to each run of `aco`, which takes the time in the first row of each size. Otherwise this is the program's output:

5 random maps per size, 200 rounds, seed 42, one thread.

| Stops | Method | Mean gap | Gap is above | Mean time |
|------:|--------|---------:|--------------|----------:|
| 20 | nearest neighbour | 16.95% | optimum | 0.002 ms |
| 20 | `aco` | 0.16% | optimum | 4 ms |
| 20 | `aco` + polish | 0.00% | optimum | 30 ms |
| 20 | `mmas` | 0.14% | optimum | 3 ms |
| 20 | `mmas` + polish | 0.00% | optimum | 42 ms |
| 50 | nearest neighbour | 28.82% | optimum | 0.007 ms |
| 50 | `aco` | 3.47% | optimum | 25 ms |
| 50 | `aco` + polish | 0.00% | optimum | 189 ms |
| 50 | `mmas` | 1.34% | optimum | 23 ms |
| 50 | `mmas` + polish | 0.00% | optimum | 144 ms |
| 100 | nearest neighbour | 27.16% | best known (3 of 5 proven) | 0.021 ms |
| 100 | `aco` | 6.11% | best known (3 of 5 proven) | 77 ms |
| 100 | `aco` + polish | 0.00% | best known (3 of 5 proven) | 483 ms |
| 100 | `mmas` | 1.54% | best known (3 of 5 proven) | 76 ms |
| 100 | `mmas` + polish | 0.00% | best known (3 of 5 proven) | 380 ms |
| 150 | nearest neighbour | 26.47% | best known (1 of 5 proven) | 0.044 ms |
| 150 | `aco` | 10.01% | best known (1 of 5 proven) | 150 ms |
| 150 | `aco` + polish | 0.08% | best known (1 of 5 proven) | 811 ms |
| 150 | `mmas` | 3.24% | best known (1 of 5 proven) | 149 ms |
| 150 | `mmas` + polish | 0.00% | best known (1 of 5 proven) | 636 ms |

References proven optimal: 14 of 20. Whole run: 31 s.

The times vary from run to run and from machine to machine. The tours are the same on every run of the same build, but a gap above "best known" can still change, because branch-and-bound stops by the clock.

## How to read it

- **Maps:** `tsp::random(n, s)` for s = 1 to 5. Each method runs once on each map, and the table shows the means over the five maps.
- **Not shown:** maps where stops lie in groups. Uniform random maps have few stops close together, so 10 nearest stops are enough there. With larger groups, `neighbour_count` 10 can miss most moves between them; see [the guide](guide.md#baselines-bounds-and-exact-solvers).
- **Methods:** `nearest neighbour` is the greedy tour from stop 0. `aco` and `mmas` use their default parameters. "+ polish" adds `local_search` 1 and `neighbour_count` 10.
- **Equal for all ants:** 200 rounds, 20 ants and seed 42.
- **Not equal:** the time. Polishing costs extra time in every round, so the polished rows had more time than the plain ones. The table does not show what the plain ants would reach in that time.
- **Mean time** is the wall-clock time for setting up and running a method. Methods run one after the other on a single thread. The machine was not idle when these times were taken, and the program was not pinned to a core, so read them as approximate.
- **Gap:** how much longer the tour is than the reference, the shortest tour that anything found: the methods in the table, 200 restarts of `heuristics::MultiStart`, or 2 seconds of `exact::BranchAndBound` started from the best of those. The search for the reference is not part of the times.
- **Gap is above:** `optimum` means that branch-and-bound finished on all five maps, which proves the references. A slower machine may prove fewer. `best known` means that it ran out of time on some of them, so a shorter tour may exist and the true gap may be larger. A method can also set such a reference itself, so 0.00% there does not prove its tours optimal.

In this run, `mmas` came closer than `aco` at every size when neither polished. With polish both reached the reference, or came within about 0.1% of it, so the table gives no reason to prefer one for its tours. At 20 stops `mmas` + polish took longer than `aco` + polish; from 50 stops on it took less time.

## TSPLIB maps

The program also takes a map in the TSPLIB format with its published best length:

```bash
./build/bench/tour_quality --tsplib berlin52.tsp --optimum 7542
```

The length you give is then the reference, and the program does not check that it is optimal. If a method finds a shorter tour, the program prints an error instead of the table. The map needs symmetric costs. This repository contains no TSPLIB files; [the guide](guide.md#tsplib-maps) says where to find them.

## Yes/no problems

How often does `ga_binary` pack the best load of a van? The program [bench/knapsack_quality.cpp](../bench/knapsack_quality.cpp) runs it on random vans and compares each run with `exact::solve_knapsack`. It is built with the same option as above:

```bash
./build/bench/knapsack_quality
```

Measured on 2026-12-26 with version 0.9.0 on the same machine and compiler. This is the program's output:

5 vans per size, seeds 1 to 20, 200 generations: 100 runs per row.

| Parcels | Limit | Rule | Reached the best | Found a legal load | Median generation |
|---:|---:|---|---:|---:|---:|
| 20 | 50% | worthless | 97 | 100 | 33 |
| 20 | 50% | penalty | 97 | 100 | 25 |
| 20 | 5% | worthless | 23 | 28 | 134 |
| 20 | 5% | penalty | 100 | 100 | 16.5 |
| 50 | 50% | worthless | 14 | 100 | 122.5 |
| 50 | 50% | penalty | 14 | 100 | 107 |
| 50 | 5% | worthless | 0 | 0 | - |
| 50 | 5% | penalty | 60 | 100 | 111 |

Whole run: 2.0 s.

The counts are the same on every run of the same build. The run time at the end was not measured on a quiet machine.

- **Vans:** for s = 1 to 5, each parcel weighs 1 to 30 and is worth 1 to 50, drawn from `Rng(s)`.
- **Limit:** that share of the weight of all parcels, rounded down.
- **Rule:** what a load over the limit costs, `worthless` or `penalty` with its default penalty; see [the guide](guide.md#pack-the-van).
- **Parameters:** `mutation_rate` is 1 / number of parcels, so 0.05 for 20 and 0.02 for 50. Since the version after 0.10.0 that is also the default. All others are the defaults.
- **Reached the best:** runs whose best load is worth as much as the proven best.
- **Found a legal load:** runs whose best load at the end fits in the van.
- **Median generation:** of the runs that reached the best, the generation in which they first did. For an even number of runs, it is the average of the two in the middle.

With 50 parcels and half the total weight as the limit, most runs ended below the best load under either rule. With the tight limit, `worthless` mostly failed, and on 50 parcels no run found a load that fits.
