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

Measured on 2026-12-24 with version 0.7.0 plus the faster ants (see the changelog) on an Intel Core i9-14900K, built with GCC 13.3.0. This is the program's output:

5 random maps per size, 200 rounds, seed 42, one thread.

| Stops | Method | Mean gap | Gap is above | Mean time |
|------:|--------|---------:|--------------|----------:|
| 20 | nearest neighbour | 16.95% | optimum | 0.002 ms |
| 20 | `aco` | 0.26% | optimum | 4 ms |
| 20 | `aco` + polish | 0.00% | optimum | 30 ms |
| 20 | `mmas` | 0.14% | optimum | 3 ms |
| 20 | `mmas` + polish | 0.00% | optimum | 42 ms |
| 50 | nearest neighbour | 28.82% | optimum | 0.007 ms |
| 50 | `aco` | 3.13% | optimum | 25 ms |
| 50 | `aco` + polish | 0.00% | optimum | 189 ms |
| 50 | `mmas` | 1.34% | optimum | 23 ms |
| 50 | `mmas` + polish | 0.00% | optimum | 144 ms |
| 100 | nearest neighbour | 27.16% | best known (3 of 5 proven) | 0.021 ms |
| 100 | `aco` | 5.74% | best known (3 of 5 proven) | 77 ms |
| 100 | `aco` + polish | 0.00% | best known (3 of 5 proven) | 483 ms |
| 100 | `mmas` | 1.54% | best known (3 of 5 proven) | 76 ms |
| 100 | `mmas` + polish | 0.00% | best known (3 of 5 proven) | 380 ms |
| 150 | nearest neighbour | 26.47% | best known (1 of 5 proven) | 0.044 ms |
| 150 | `aco` | 10.01% | best known (1 of 5 proven) | 150 ms |
| 150 | `aco` + polish | 0.01% | best known (1 of 5 proven) | 811 ms |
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

In this run, `mmas` came closer than `aco` at every size when neither polished. With polish both reached the reference, or came within about 0.01% of it, so the table gives no reason to prefer one for its tours. At 20 stops `mmas` + polish took longer than `aco` + polish; from 50 stops on it took less time.

## TSPLIB maps

The program also takes a map in the TSPLIB format with its published best length:

```bash
./build/bench/tour_quality --tsplib berlin52.tsp --optimum 7542
```

The length you give is then the reference, and the program does not check that it is optimal. If a method finds a shorter tour, the program prints an error instead of the table. The map needs symmetric costs. This repository contains no TSPLIB files; [the guide](guide.md#tsplib-maps) says where to find them.
