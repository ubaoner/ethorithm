# Contributing

## Build and test

The [README](README.md#build-and-test) lists the tools you need. Run this before every commit; it must report no failed tests:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DETHORITHM_WERROR=ON -DETHORITHM_BUILD_TESTS=ON
cmake --build build
ctest --test-dir build --output-on-failure --no-tests=error
```

Some timing tests are reported as skipped unless you set `ETHORITHM_PERF_TESTS=1`.

### Fuzzing the TSPLIB reader

The tests already feed the reader damaged files from a fixed seed (`tests/tsplib_damage_test.cpp`). To search further with libFuzzer, which needs LLVM Clang (Apple's Clang has no libFuzzer) and runs until you stop it (here for 60 seconds):

```bash
cmake -S . -B build-fuzz -G Ninja -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_TYPE=RelWithDebInfo -DETHORITHM_BUILD_FUZZ=ON -DETHORITHM_BUILD_TESTS=OFF -DETHORITHM_BUILD_EXAMPLES=OFF
cmake --build build-fuzz
mkdir -p build-fuzz/corpus
./build-fuzz/fuzz/tsplib_fuzz -dict=fuzz/tsplib.dict -max_total_time=60 -artifact_prefix=build-fuzz/ build-fuzz/corpus
```

### Do the tests notice broken code?

```bash
python3 tools/mutation_check.py
```

It copies the sources to a temporary folder, breaks one line of an algorithm at a time and runs the C++ tests on each altered copy, in a few minutes. It exits with 1 if the tests miss an alteration: add a test that catches it. When you change one of the lines it alters, update its list; it stops at once if a line is not there exactly once.

### Python package

The tests of the [Python package](python/README.md) run against the installed package, so install it again after every change. From the repository root:

```bash
python3 -m venv build/venv
build/venv/bin/pip install "./python[test]"
build/venv/bin/pytest python/tests
```

## Ground rules

- **Results never drift.** With default parameters, `pso`, `aco`, `nearest_untangle`, `mmas`, `ga`, `abc` and `ga_binary` give byte-identical results from one version to the next with the same compiler and platform, except to fix a bug or to improve a default on purpose. The changelog must name both, and for a new default also how to get the old results back; a test pins the old results with the old values set. `AcoLocalSearch.LocalSearchOffIsBitIdentical`, `AcoLocalSearch.DefaultResultsArePinned`, `Ga.ResultsAreBitIdentical`, `GaBinary.ResultsArePinned`, `GaBinaryBreed.ResultsArePinned`, `Abc.ResultsArePinned` and `Abc.OldDefaultGivesOldResults` must pass unedited on Linux. They only pin `aco`, `ga` and `abc` (both x86-64 Linux only) and `ga_binary`, so if you touch any of the others, compare its results before and after.
- No dependencies beyond the C++17 standard library in `src/` and `include/`.
- All randomness goes through `ethorithm::Rng`.
- Bad input throws `std::invalid_argument` naming the field; use before `initialize()` throws `std::logic_error`.
- Every number in the documentation must come from a command in this repository that a reader can run.

## Add an algorithm

`nearest_untangle` is the shortest one to copy.

1. **Class:** declare it in `include/ethorithm/algorithms/<id>.hpp`, derived from `ContinuousOptimizer`, `GraphOptimizer` or `BinaryOptimizer`, and include that header in `include/ethorithm/ethorithm.hpp`. The built-in optimizers are `final`, so mark yours `final` too.
2. **Own file:** implement it in `src/algorithms/<id>.cpp` and add the file to `CMakeLists.txt`.
3. **Schema:** `schema()` lists every parameter with its type, range, default and a description. Every parameter at its minimum must still run.
4. **Phases:** `phases()` names the phases in execution order. In `do_step`, call `announce("<name>")` with a string literal once per phase, in that order, and keep those calls in the algorithm's own file.
5. **Registry:** add it to `algorithms()` and to `make_continuous`, `make_graph` or `make_binary` in `src/registry.cpp`.
6. **Tests:** the conformance tests in `tests/conformance_test.cpp` pick up every registered algorithm. Update the registry list test in the same file, and add tests for the algorithm's own behaviour. The Python package offers a new algorithm by itself; add it to the list in `test_algorithms_and_schema` in `python/tests/test_ethorithm.py`. A global channel arrives in Python with one dimension; if it is a table, as `pheromone` and `food_positions` are, give it its shape by name in `population()` in `python/src/bindings.cpp`, and describe it in `python/ethorithm/__init__.pyi`.
7. **Docs:** add it to the tables in the README and `python/README.md`, and to the changelog.

## Commits

Use [Conventional Commits](https://www.conventionalcommits.org/) subjects, such as `feat: add the genetic algorithm` or `fix: keep forced edges in the 1-tree`. Keep one change per commit, with its test.
