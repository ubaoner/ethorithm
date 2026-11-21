# Ethorithm Library v0.1.0 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the standalone C++17 `ethorithm` library with its core interfaces, RNG, problems, and the first two algorithms (PSO for continuous problems, ACO for graph problems), installable with CMake and tagged `v0.1.0`.

**Architecture:** A static library `ethorithm::ethorithm` with public headers under `include/ethorithm/`. Algorithms derive from `Optimizer<Problem>`, announce named phases to an optional `Observer`, count objective evaluations, and draw all randomness from a seeded in-house RNG. A registry lets consumers (the future `ethorithm-sim`) list and construct algorithms by id. Nothing in this repo knows about simulation, WebAssembly, ROS or the web.

**Tech Stack:** C++17, CMake ≥ 3.21, GoogleTest 1.15.2 (via `FetchContent`), GitHub Actions (GCC, Clang, Emscripten compile check).

**Spec:** `docs/superpowers/specs/2026-11-21-ethorithm-design.md` (sections "Library (`ethorithm`)", "Settled after builder review", "Quality bar", "Relation to ethobot").

**Scope:** This is plan 1 of 4. Per Fadi (2026-11-21), v0.1.0 ships **PSO and ACO only**; GA (Task 8) and ABC (Task 9) are **deferred** to a follow-up release and must not be implemented in this run. Later plans: (2) `ethorithm-sim` engine (trace, WASM, worker, scenes, controls, timeline); (3) scripts, labels, author mode, video export; (4) site pages, code view, comparison, guided tours, CI/deploy.

## Global Constraints

- C++17 exactly (`CMAKE_CXX_STANDARD 17`, `CMAKE_CXX_EXTENSIONS OFF`). No `std::span`, no concepts.
- Library depends on the C++ standard library only. GoogleTest is a test-only dependency.
- No `std::` random distributions or engines anywhere in library code; all randomness goes through `ethorithm::Rng`.
- No ROS, no Emscripten-specific code, no rendering code in this repo.
- Namespace `ethorithm`; CMake package and target `ethorithm` / `ethorithm::ethorithm`.
- Naming: classes `PascalCase`, functions and variables `snake_case`, members with trailing underscore `member_`, constants `UPPER_SNAKE`.
- Errors: invalid caller input throws `std::invalid_argument` with a message naming the offending field; calling methods in the wrong state throws `std::logic_error`.
- License MIT, copyright "Fadi Labib".
- Commits: conventional commits; author `Fadi Labib <github@fadilabib.com>` (already set in the repo's git config); **no `Co-Authored-By` lines**.
- Phase names in `announce(...)` are `snake_case` and must appear in that algorithm's `phases()` list, in order.

## Review Focus

1. **Bad parameters from a URL or slider** (unknown name, NaN, out of range, non-integer for an integer param): `initialize` throws `std::invalid_argument` naming the parameter; it never runs with garbage. Pinned in Task 3.
2. **Visitor-placed TSP cities: fewer than 3, or two cities on the same spot:** fewer than 3 throws at problem construction; coincident cities give finite tour lengths and no NaN/inf pheromone. Pinned in Tasks 5 and 10.
3. **`step()` before `initialize()`:** throws `std::logic_error`, no crash. Pinned in Task 6.
4. **Re-running with new settings on the same object** (visitor changes a slider and presses run): `initialize` fully resets iteration, evaluations, best and population; same seed on a reused object equals a fresh object. Pinned in Task 6 (base) and Task 11 (every algorithm).
5. **Every parameter at its schema minimum** (population 2, ant count 1, alpha = beta = 0): 10 steps run without crash, hang or NaN. Pinned in Task 11.

---

## File Structure

```
ethorithm/
├── CMakeLists.txt                      # project, library target, tests option, install/export
├── cmake/ethorithmConfig.cmake.in      # find_package support
├── include/ethorithm/
│   ├── version.hpp.in                  # VERSION string from project()
│   ├── rng.hpp                         # Rng (xoshiro256**), Seed
│   ├── params.hpp                      # ParamSpec, ParamSchema, Params, ResolvedParams, resolve()
│   ├── population.hpp                  # Population, Channel, Solution
│   ├── observer.hpp                    # Observer
│   ├── optimizer.hpp                   # OptimizerBase, Optimizer<P>
│   ├── problems/continuous_problem.hpp
│   ├── problems/benchmarks.hpp
│   ├── problems/graph_problem.hpp
│   ├── problems/tsp.hpp
│   ├── algorithms/pso.hpp
│   ├── algorithms/ga.hpp
│   ├── algorithms/abc.hpp
│   ├── algorithms/aco.hpp
│   └── registry.hpp
├── src/                                # one .cpp per header above that has non-inline code
├── tests/
│   ├── CMakeLists.txt
│   ├── *_test.cpp                      # one per component
│   └── install_consumer/               # tiny project using find_package(ethorithm)
├── .github/workflows/ci.yml
├── LICENSE
└── README.md
```

---

### Task 1: Project scaffold, version header, CI

**Files:**
- Create: `CMakeLists.txt`, `include/ethorithm/version.hpp.in`, `tests/CMakeLists.txt`, `tests/version_test.cpp`, `.github/workflows/ci.yml`, `LICENSE`, `README.md`, `.gitignore`

**Interfaces:**
- Produces: target `ethorithm::ethorithm` (static library); header `ethorithm/version.hpp` with `namespace ethorithm { inline constexpr const char * VERSION = "0.1.0"; }`; CMake options `ETHORITHM_BUILD_TESTS` (default `ON` only when `PROJECT_IS_TOP_LEVEL`) and `ETHORITHM_WERROR` (default `OFF`).

- [ ] **Step 1: Write `CMakeLists.txt`** — `project(ethorithm VERSION 0.1.0 LANGUAGES CXX)`, `cmake_minimum_required(VERSION 3.21)`, C++17 no extensions, `-Wall -Wextra -Wpedantic` (plus `-Werror` when `ETHORITHM_WERROR`), `configure_file` for `version.hpp` into the build tree's `include/ethorithm/`, `add_library(ethorithm STATIC ...)` + `add_library(ethorithm::ethorithm ALIAS ethorithm)`, `target_include_directories` with `$<BUILD_INTERFACE:...>`/`$<INSTALL_INTERFACE:include>`. Until Task 2 adds sources, compile a placeholder `src/version.cpp` that includes the header. `add_subdirectory(tests)` when `ETHORITHM_BUILD_TESTS`.
- [ ] **Step 2: Write `tests/CMakeLists.txt`** — `FetchContent_Declare(googletest URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz)`, `FetchContent_MakeAvailable`, one executable `ethorithm_tests` collecting `*_test.cpp`, `gtest_discover_tests`.
- [ ] **Step 3: Write the failing test** `tests/version_test.cpp`:

```cpp
TEST(Version, MatchesProjectVersion) { EXPECT_STREQ(ethorithm::VERSION, "0.1.0"); }
```

- [ ] **Step 4: Run** `cmake -S . -B build -G Ninja && cmake --build build && ctest --test-dir build --output-on-failure` — expect FAIL (header not generated yet) until `version.hpp.in` exists; add it, rerun, expect PASS.
- [ ] **Step 5: Write `.github/workflows/ci.yml`** — on push/PR; matrix `{gcc, clang}` on `ubuntu-24.04`; configure with `-DETHORITHM_WERROR=ON`, build, ctest. (Task 12 adds the install-consumer and Emscripten jobs.)
- [ ] **Step 6: Add `LICENSE`** (MIT, "Copyright (c) 2026 Fadi Labib"), `README.md` (one paragraph: what Ethorithm is; build/test commands), `.gitignore` (`build/`).
- [ ] **Step 7: Commit** `chore: scaffold ethorithm library with CMake, tests and CI`

---

### Task 2: Seeded RNG

**Files:**
- Create: `include/ethorithm/rng.hpp`, `src/rng.cpp`, `tests/rng_test.cpp`

**Interfaces:**
- Produces:
  ```cpp
  using Seed = std::uint64_t;
  class Rng {
  public:
    explicit Rng(Seed seed);
    std::uint64_t next_u64();                       // xoshiro256**
    double uniform();                               // [0, 1)
    double uniform(double lo, double hi);           // [lo, hi)
    std::size_t uniform_index(std::size_t n);       // [0, n), unbiased; n == 0 throws invalid_argument
    double normal(double mean = 0.0, double stddev = 1.0);  // Box–Muller, caches the spare value
  };
  ```

- [ ] **Step 1: Write failing tests** in `tests/rng_test.cpp`. Include a copy of the public-domain reference xoshiro256** and splitmix64 (from https://prng.di.unimi.it/) inside the test file as `reference_next()`.

```cpp
TEST(Rng, MatchesReferenceXoshiro) {      // state seeded by 4 splitmix64 outputs of the seed
  ethorithm::Rng rng(42); ReferenceXoshiro ref(42);
  for (int i = 0; i < 1000; ++i) ASSERT_EQ(rng.next_u64(), ref.next());
}
TEST(Rng, SameSeedSameSequence)       { /* two Rng(7): 100 uniform() equal */ }
TEST(Rng, DifferentSeedsDiffer)       { /* Rng(1) vs Rng(2): first next_u64 differ */ }
TEST(Rng, UniformInRangeAndMean)      { /* 100000 draws in [0,1), mean within 0.5 ± 0.01 */ }
TEST(Rng, UniformIndexCoversRange)    { /* n=7, 70000 draws, each bucket count within 10000 ± 500 */ }
TEST(Rng, UniformIndexZeroThrows)     { EXPECT_THROW(ethorithm::Rng(1).uniform_index(0), std::invalid_argument); }
TEST(Rng, NormalMoments)              { /* 100000 draws: mean 0 ± 0.02, stddev 1 ± 0.02 */ }
```

- [ ] **Step 2: Run** `ctest --test-dir build -R Rng` — expect FAIL (no `Rng`).
- [ ] **Step 3: Implement** in `src/rng.cpp`. `uniform()` = `(next_u64() >> 11) * 0x1.0p-53`. `uniform_index` uses rejection sampling on `next_u64()` to avoid modulo bias.
- [ ] **Step 4: Run** — expect PASS.
- [ ] **Step 5: Commit** `feat: add seeded xoshiro256** RNG`

---

### Task 3: Parameter schema and validation

**Files:**
- Create: `include/ethorithm/params.hpp`, `src/params.cpp`, `tests/params_test.cpp`

**Interfaces:**
- Produces:
  ```cpp
  enum class ParamType { Real, Integer };
  struct ParamSpec {
    std::string name; ParamType type; double min; double max; double default_value;
    std::string description;
  };
  using ParamSchema = std::vector<ParamSpec>;

  class Params {                         // caller-supplied overrides
  public:
    Params & set(std::string name, double value);
    const std::map<std::string, double> & values() const;
  };

  class ResolvedParams {                 // validated, every schema entry present
  public:
    double real(const std::string & name) const;        // unknown name throws invalid_argument
    std::size_t integer(const std::string & name) const;
  };

  ResolvedParams resolve(const ParamSchema & schema, const Params & params);
  void validate_schema(const ParamSchema & schema);     // used by Task 11
  ```

- [ ] **Step 1: Write failing tests:**

```cpp
// schema used in tests: {"n", Integer, 2, 100, 10, "count"}, {"w", Real, 0.0, 1.0, 0.5, "weight"}
TEST(Params, MissingValuesUseDefaults)   { auto r = resolve(s, {}); EXPECT_EQ(r.integer("n"), 10u); EXPECT_DOUBLE_EQ(r.real("w"), 0.5); }
TEST(Params, OverridesApply)             { auto r = resolve(s, Params().set("w", 0.9)); EXPECT_DOUBLE_EQ(r.real("w"), 0.9); }
TEST(Params, BoundsAreInclusive)         { EXPECT_NO_THROW(resolve(s, Params().set("w", 0.0).set("n", 100))); }
TEST(Params, OutOfRangeThrowsNamingParam){ expect_invalid_argument_mentioning(resolve(s, Params().set("w", 1.5)), "w"); }
TEST(Params, UnknownNameThrows)          { expect_invalid_argument_mentioning(resolve(s, Params().set("bogus", 1)), "bogus"); }
TEST(Params, NaNThrows)                  { expect_invalid_argument_mentioning(resolve(s, Params().set("w", std::nan(""))), "w"); }
TEST(Params, NonIntegerForIntegerThrows) { expect_invalid_argument_mentioning(resolve(s, Params().set("n", 3.5)), "n"); }
TEST(Params, ValidateSchemaRejects)      { /* duplicate names; min > max; default outside [min,max];
                                              empty description; Integer with non-integral min/max/default */ }
```

`expect_invalid_argument_mentioning` is a test helper that catches `std::invalid_argument` and checks `what()` contains the name.

- [ ] **Step 2: Run** `ctest --test-dir build -R Params` — expect FAIL.
- [ ] **Step 3: Implement** `resolve` and `validate_schema` in `src/params.cpp`.
- [ ] **Step 4: Run** — expect PASS.
- [ ] **Step 5: Commit** `feat: add parameter schema and validation`

---

### Task 4: Continuous problems and benchmark functions

**Files:**
- Create: `include/ethorithm/problems/continuous_problem.hpp`, `include/ethorithm/problems/benchmarks.hpp`, `src/problems/continuous_problem.cpp`, `src/problems/benchmarks.cpp`, `tests/benchmarks_test.cpp`

**Interfaces:**
- Produces:
  ```cpp
  class ContinuousProblem {
  public:
    using Objective = std::function<double(const std::vector<double> &)>;
    ContinuousProblem(std::string name, std::vector<double> lower, std::vector<double> upper,
                      Objective objective, std::vector<double> known_minimizer = {});
    const std::string & name() const;
    std::size_t dimensions() const;
    const std::vector<double> & lower() const;
    const std::vector<double> & upper() const;
    double evaluate(const std::vector<double> & x) const;   // x.size() != dimensions() throws invalid_argument
    const std::vector<double> & known_minimizer() const;    // empty if unknown
  };
  namespace benchmarks {
    ContinuousProblem sphere(std::size_t dims = 2);
    ContinuousProblem rastrigin(std::size_t dims = 2);
    ContinuousProblem ackley(std::size_t dims = 2);
    ContinuousProblem rosenbrock(std::size_t dims = 2);
    ContinuousProblem himmelblau();                          // 2D only
    ContinuousProblem schwefel(std::size_t dims = 2);
    std::vector<std::string> names();                        // {"sphere","rastrigin","ackley","rosenbrock","himmelblau","schwefel"}
    ContinuousProblem by_name(const std::string & name, std::size_t dims = 2);  // unknown throws; himmelblau with dims != 2 throws
  }
  ```
- Constructor throws `invalid_argument` if: `lower.size() != upper.size()`, dimensions 0, any `lower[i] >= upper[i]`, objective empty, or a non-empty `known_minimizer` has the wrong size.

| Function | Bounds (each dim) | Formula | Minimizer |
|---|---|---|---|
| sphere | [-5.12, 5.12] | Σ xᵢ² | 0 |
| rastrigin | [-5.12, 5.12] | 10n + Σ (xᵢ² − 10 cos 2πxᵢ) | 0 |
| ackley | [-5, 5] (narrowed from the usual ±32.768 so the central hole is visible on terrain; my call) | −20 exp(−0.2 √(Σxᵢ²/n)) − exp(Σ cos(2πxᵢ)/n) + 20 + e | 0 |
| rosenbrock | [-2.048, 2.048] | Σ₁ⁿ⁻¹ 100(xᵢ₊₁ − xᵢ²)² + (1 − xᵢ)² | 1 |
| himmelblau | [-5, 5] | (x² + y − 11)² + (x + y² − 7)² | (3, 2) (one of four) |
| schwefel | [-500, 500] | 418.9829n − Σ xᵢ sin(√\|xᵢ\|) | 420.9687 |

- [ ] **Step 1: Write failing tests:**

```cpp
TEST(Benchmarks, KnownValues) {
  EXPECT_DOUBLE_EQ(benchmarks::sphere().evaluate({1, 2}), 5.0);
  EXPECT_NEAR(benchmarks::rastrigin().evaluate({1, 1}), 2.0, 1e-12);
  EXPECT_DOUBLE_EQ(benchmarks::rosenbrock().evaluate({0, 0}), 1.0);
  EXPECT_DOUBLE_EQ(benchmarks::himmelblau().evaluate({0, 0}), 170.0);
}
TEST(Benchmarks, MinimumIsZeroAtKnownMinimizer) {
  for (auto & n : benchmarks::names()) {
    auto p = benchmarks::by_name(n);
    EXPECT_NEAR(p.evaluate(p.known_minimizer()), 0.0, 1e-3) << n;   // schwefel's constant limits precision
  }
}
TEST(Benchmarks, MinimizerInsideBounds)        { /* every known_minimizer within [lower, upper] */ }
TEST(Benchmarks, HigherDimensions)             { EXPECT_EQ(benchmarks::rastrigin(5).dimensions(), 5u); }
TEST(Benchmarks, HimmelblauRejectsOtherDims)   { EXPECT_THROW(benchmarks::by_name("himmelblau", 3), std::invalid_argument); }
TEST(Benchmarks, UnknownNameThrows)            { EXPECT_THROW(benchmarks::by_name("nope"), std::invalid_argument); }
TEST(ContinuousProblem, ConstructorValidates)  { /* each invalid case from the Interfaces list throws */ }
TEST(ContinuousProblem, WrongSizeInputThrows)  { EXPECT_THROW(benchmarks::sphere().evaluate({1}), std::invalid_argument); }
TEST(ContinuousProblem, CustomFromData)        { /* lambda objective; evaluate returns its value */ }
```

- [ ] **Step 2: Run** `ctest --test-dir build -R "Benchmarks|ContinuousProblem"` — expect FAIL.
- [ ] **Step 3: Implement** both files.
- [ ] **Step 4: Run** — expect PASS.
- [ ] **Step 5: Commit** `feat: add continuous problems and benchmark functions`

---

### Task 5: Graph problems and TSP instances

**Files:**
- Create: `include/ethorithm/problems/graph_problem.hpp`, `include/ethorithm/problems/tsp.hpp`, `src/problems/graph_problem.cpp`, `src/problems/tsp.cpp`, `tests/graph_problem_test.cpp`

**Interfaces:**
- Produces:
  ```cpp
  struct Point2 { double x; double y; };
  using Tour = std::vector<std::size_t>;            // permutation of node indices; closed (returns to start)
  class GraphProblem {
  public:
    GraphProblem(std::string name, std::vector<Point2> points, std::vector<double> cost);  // cost is n*n row-major
    static GraphProblem from_points(std::string name, std::vector<Point2> points);         // Euclidean cost
    const std::string & name() const;
    std::size_t size() const;
    const std::vector<Point2> & points() const;
    double cost(std::size_t from, std::size_t to) const;
    double tour_length(const Tour & tour) const;   // not a permutation of [0,n) throws invalid_argument
  };
  namespace tsp {
    GraphProblem random(std::size_t n, Seed seed, double width = 10.0, double height = 10.0);
    GraphProblem circle(std::size_t n, double radius = 5.0);
    GraphProblem grid(std::size_t rows, std::size_t cols, double spacing = 1.0);
  }
  ```
- Constructor throws `invalid_argument` if `points.size() < 3` (message says a tour needs at least 3 cities), `cost.size() != n*n`, any cost negative or non-finite. Coincident points are allowed (cost 0).

- [ ] **Step 1: Write failing tests:**

```cpp
TEST(GraphProblem, FewerThanThreeCitiesThrows) { EXPECT_THROW(GraphProblem::from_points("x", {{0,0},{1,1}}), std::invalid_argument); }
TEST(GraphProblem, CoincidentCitiesAllowed)    { auto g = GraphProblem::from_points("x", {{0,0},{0,0},{1,0}}); EXPECT_DOUBLE_EQ(g.cost(0,1), 0.0); }
TEST(GraphProblem, TourLengthClosed)           { /* square of side 1, tour {0,1,2,3} → 4.0 */ }
TEST(GraphProblem, TourLengthRejectsNonPermutation) { /* {0,0,1,2}, {0,1,2}, {0,1,2,9} throw */ }
TEST(Tsp, CircleOptimalLength) {
  auto g = tsp::circle(12, 5.0); Tour t(12); std::iota(t.begin(), t.end(), 0);
  EXPECT_NEAR(g.tour_length(t), 2 * 12 * 5.0 * std::sin(M_PI / 12), 1e-9);
}
TEST(Tsp, RandomIsSeededAndInBounds)           { /* same seed → same points; all in [0,width]x[0,height] */ }
TEST(Tsp, GridSize)                            { EXPECT_EQ(tsp::grid(3, 4).size(), 12u); }
```

- [ ] **Step 2: Run** `ctest --test-dir build -R "GraphProblem|Tsp"` — expect FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** — expect PASS.
- [ ] **Step 5: Commit** `feat: add graph problems and TSP instances`

---

### Task 6: Population, Observer and Optimizer base

**Files:**
- Create: `include/ethorithm/population.hpp`, `include/ethorithm/observer.hpp`, `include/ethorithm/optimizer.hpp`, `src/optimizer.cpp`, `tests/optimizer_test.cpp`, `tests/support/random_search.hpp` (test double, not shipped)

**Interfaces:**
- Consumes: `Rng`, `Seed` (Task 2); `ParamSchema`, `Params`, `ResolvedParams`, `resolve` (Task 3); `ContinuousProblem` (Task 4); `GraphProblem` (Task 5).
- Produces:
  ```cpp
  enum class ChannelScope { Agent, Global };
  struct Channel { std::string name; ChannelScope scope; std::size_t stride; std::vector<double> data; };
  // Agent scope: data.size() == population.size() * stride. Global: data.size() == stride.

  struct Population {
    std::size_t dimensions = 0;
    std::vector<double> positions;          // size() * dimensions, row-major
    std::vector<double> fitness;            // one per agent
    std::vector<std::uint8_t> roles;        // one per agent, index into role_names
    std::vector<std::string> role_names;
    std::vector<Channel> channels;
    std::size_t size() const { return fitness.size(); }
    const Channel * channel(const std::string & name) const;   // nullptr if absent
  };

  struct Solution { std::vector<double> position; double fitness; };

  class OptimizerBase;
  class Observer {
  public:
    virtual ~Observer() = default;
    virtual void on_phase(std::string_view phase, const OptimizerBase & optimizer) {}
    virtual void on_iteration_end(const OptimizerBase & optimizer) {}
  };

  class OptimizerBase {
  public:
    virtual ~OptimizerBase() = default;
    virtual std::string_view id() const = 0;                  // "pso"
    virtual std::string_view name() const = 0;                // "Particle Swarm Optimization"
    virtual ParamSchema schema() const = 0;
    virtual std::vector<std::string_view> phases() const = 0; // in execution order
    virtual Population population() const = 0;                // throws logic_error before initialize
    virtual Solution best() const = 0;                        // throws logic_error before initialize
    void step();          // throws logic_error if not initialized; calls do_step(), ++iteration, on_iteration_end
    std::size_t iteration() const;
    std::size_t evaluations() const;
    bool initialized() const;
    void set_observer(Observer * observer);                   // nullptr detaches; not owned
  protected:
    void announce(std::string_view phase);                    // no-op without observer
    void count_evaluations(std::size_t n = 1);
    Rng & rng();
    void begin_initialize(Seed seed);                         // resets iteration, evaluations, rng; marks initialized
    virtual void do_step() = 0;
  };

  template <class Problem>
  class Optimizer : public OptimizerBase {
  public:
    // Resolves params against schema() (throws invalid_argument), copies problem,
    // calls begin_initialize(seed), then do_initialize. Re-callable at any time.
    void initialize(const Problem & problem, const Params & params, Seed seed);
    const Problem & problem() const;                          // throws logic_error before initialize
  protected:
    virtual void do_initialize(const ResolvedParams & params) = 0;
  };

  using ContinuousOptimizer = Optimizer<ContinuousProblem>;
  using GraphOptimizer = Optimizer<GraphProblem>;
  ```
- `tests/support/random_search.hpp`: `RandomSearch : ContinuousOptimizer`, id `"random_search"`, one param `{"samples", Integer, 1, 1000, 10, ...}`, phases `{"sample", "update_best"}`; each step draws `samples` uniform points, counts them, keeps the best. Used only to test the base.

- [ ] **Step 1: Write failing tests** using `RandomSearch` and a `RecordingObserver` (stores phase names and iteration-end count):

```cpp
TEST(Optimizer, StepBeforeInitializeThrows)   { RandomSearch rs; EXPECT_THROW(rs.step(), std::logic_error); }
TEST(Optimizer, BestBeforeInitializeThrows)   { RandomSearch rs; EXPECT_THROW(rs.best(), std::logic_error); }
TEST(Optimizer, CountsIterationsAndEvaluations) {
  RandomSearch rs; rs.initialize(benchmarks::sphere(), Params().set("samples", 5), 1);
  for (int i = 0; i < 3; ++i) rs.step();
  EXPECT_EQ(rs.iteration(), 3u); EXPECT_EQ(rs.evaluations(), 15u);
}
TEST(Optimizer, ObserverSeesPhasesInOrder)    { /* 2 steps → {"sample","update_best","sample","update_best"}, 2 iteration ends */ }
TEST(Optimizer, NoObserverIsFine)             { /* step() without observer works */ }
TEST(Optimizer, InvalidParamsThrowOnInitialize){ EXPECT_THROW(rs.initialize(sphere, Params().set("samples", 0), 1), std::invalid_argument); }
TEST(Optimizer, ReinitializeResetsEverything) {
  // run A: initialize(seed 3), 5 steps, then initialize(seed 9), 4 steps
  // run B: fresh object, initialize(seed 9), 4 steps
  // iteration, evaluations, best().fitness and population().positions equal
}
TEST(Population, ChannelLookup)               { /* channel("x") finds by name; missing → nullptr */ }
```

- [ ] **Step 2: Run** `ctest --test-dir build -R "Optimizer|Population"` — expect FAIL.
- [ ] **Step 3: Implement** `optimizer.hpp` (template parts inline) and `src/optimizer.cpp` (base methods). Explicitly instantiate `Optimizer<ContinuousProblem>` and `Optimizer<GraphProblem>` in `src/optimizer.cpp`.
- [ ] **Step 4: Run** — expect PASS.
- [ ] **Step 5: Commit** `feat: add optimizer base, population and observer`

---

### Task 7: Particle Swarm Optimization

**Files:**
- Create: `include/ethorithm/algorithms/pso.hpp`, `src/algorithms/pso.cpp`, `tests/pso_test.cpp`

**Interfaces:**
- Consumes: `ContinuousOptimizer` (Task 6).
- Produces: `class Pso : public ContinuousOptimizer`, id `"pso"`, name `"Particle Swarm Optimization"`.

| Param | Type | Range | Default |
|---|---|---|---|
| `population_size` | Integer | [2, 1000] | 30 |
| `inertia` | Real | [0, 1.2] | 0.7 |
| `cognitive` | Real | [0, 4] | 1.5 |
| `social` | Real | [0, 4] | 1.5 |
| `max_velocity_fraction` | Real | [0.01, 1] | 0.2 |

- Phases: `velocity_update`, `position_update`, `evaluate`, `update_bests`.
- Max velocity per dimension = `max_velocity_fraction * (upper[d] - lower[d])`. Positions clamped to bounds; when a coordinate is clamped, that velocity component is set to 0.
- Init: uniform positions in bounds, velocities uniform in ±10 % of each dimension's range, evaluate all (N evaluations).
- Population: role `"particle"`; agent channels `velocity` (stride = dims) and `personal_best` (stride = dims).

- [ ] **Step 1: Write failing tests:**

```cpp
TEST(Pso, ConvergesOnSphere) {
  Pso pso; pso.initialize(benchmarks::sphere(), {}, 1);
  for (int i = 0; i < 100; ++i) pso.step();
  EXPECT_LT(pso.best().fitness, 1e-6);
}
TEST(Pso, EvaluationCount)        { /* defaults, 10 steps → 30 * 11 = 330 */ }
TEST(Pso, StaysInBounds)          { /* schwefel, 50 steps, every position within bounds after every step */ }
TEST(Pso, Deterministic)          { /* two objects seed 5, 20 steps: positions identical; seed 6 differs */ }
TEST(Pso, BestNeverWorsens)       { /* best().fitness non-increasing over 50 steps on rastrigin */ }
TEST(Pso, ChannelsPresent)        { /* velocity and personal_best, Agent scope, stride 2, size 60 */ }
```

- [ ] **Step 2: Run** `ctest --test-dir build -R Pso` — expect FAIL.
- [ ] **Step 3: Implement.** Velocity update per dimension: `v = w·v + c1·r1·(pbest − x) + c2·r2·(gbest − x)`, with fresh `r1`, `r2` from `rng().uniform()` per dimension. Call `announce` at the start of each phase.
- [ ] **Step 4: Run** — expect PASS.
- [ ] **Step 5: Commit** `feat: add particle swarm optimization`

---

### Task 8: Genetic Algorithm (binary-encoded) — DEFERRED, skip in this run

**Files:**
- Create: `include/ethorithm/algorithms/ga.hpp`, `src/algorithms/ga.cpp`, `tests/ga_test.cpp`

**Interfaces:**
- Consumes: `ContinuousOptimizer` (Task 6).
- Produces: `class Ga : public ContinuousOptimizer`, id `"ga"`, name `"Genetic Algorithm"`.

**Encoding decision (deviation for review):** the spec says "real-valued on terrain, plus a chromosome panel showing crossover/mutation". On a 2D problem a real-valued chromosome is only 2 genes, which makes the panel meaningless. This plan uses the classic **binary encoding**: each dimension is `bits_per_dimension` bits, decoded linearly into `[lower, upper]`. The GA still runs on the continuous terrain; the panel gets a 32-bit chromosome with visible cut points and bit flips.

| Param | Type | Range | Default |
|---|---|---|---|
| `population_size` | Integer | [2, 1000] | 40 |
| `bits_per_dimension` | Integer | [4, 32] | 16 |
| `crossover_rate` | Real | [0, 1] | 0.9 |
| `mutation_rate` | Real | [0, 1] | 0.01 (per bit) |
| `tournament_size` | Integer | [2, 10] | 3 |
| `elitism` | Integer | [0, 10] | 1 |

- `elitism >= population_size` → `initialize` throws `invalid_argument` naming `elitism`. Tournament samples with replacement, so `tournament_size > population_size` is fine.
- Phases: `selection`, `crossover`, `mutation`, `evaluate`, `replacement`.
- Crossover: single-point, cut point uniform in `[1, total_bits − 1]`; with probability `1 − crossover_rate` the child copies parent 1.
- Replacement: the `elitism` best of the old generation survive unchanged (not re-evaluated); the rest are children.
- Evaluations: N at init, `N − elitism` per step.
- Population: roles `"elite"`, `"offspring"`; agent channels `chromosome` (stride = total bits, values 0/1), `parents` (stride 2, parent indices in the previous generation; elites point to themselves), `crossover_point` (stride 1; 0 when no crossover happened), `mutated_bits` (stride = total bits, 1 where a bit flipped).

- [ ] **Step 1: Write failing tests:**

```cpp
TEST(Ga, DecodeExtremes)          { /* expose `static double decode(bits, lo, hi)`: all zeros → lo, all ones → hi */ }
TEST(Ga, ConvergesOnSphere)       { /* defaults, seed 1, 200 steps → best().fitness < 1e-3 */ }
TEST(Ga, EvaluationCount)         { /* defaults, 10 steps → 40 + 10 * 39 = 430 */ }
TEST(Ga, ElitismKeepsBest)        { /* elitism 1: best().fitness non-increasing over 100 steps on rastrigin */ }
TEST(Ga, ElitismTooLargeThrows)   { /* population_size 4, elitism 4 → invalid_argument mentioning "elitism" */ }
TEST(Ga, ChromosomeChannels)      { /* chromosome stride 32, values in {0,1}; mutated_bits stride 32; parents stride 2 */ }
TEST(Ga, Deterministic)           { /* same seed → identical chromosomes after 20 steps */ }
```

- [ ] **Step 2: Run** `ctest --test-dir build -R Ga` — expect FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** — expect PASS.
- [ ] **Step 5: Commit** `feat: add binary-encoded genetic algorithm`

---

### Task 9: Artificial Bee Colony — DEFERRED, skip in this run

**Files:**
- Create: `include/ethorithm/algorithms/abc.hpp`, `src/algorithms/abc.cpp`, `tests/abc_test.cpp`

**Interfaces:**
- Consumes: `ContinuousOptimizer` (Task 6).
- Produces: `class Abc : public ContinuousOptimizer`, id `"abc"`, name `"Artificial Bee Colony"`.

| Param | Type | Range | Default |
|---|---|---|---|
| `food_sources` | Integer | [2, 500] | 20 |
| `limit` | Integer | [1, 1000] | 40 |

- Phases: `employed`, `onlooker`, `scout`.
- Neighbour search (employed and onlooker): pick one random dimension `j` and a random source `k ≠ i`; `v_j = x_j + φ·(x_j − x_kj)`, `φ ~ U[-1, 1]`; clamp to bounds; greedy replace if better, else `trials[i]++`.
- Onlooker choice: roulette over `fit = 1/(1+f)` if `f ≥ 0`, else `1 + |f|`.
- Scout: at most one per step, the source with the highest `trials` if it exceeds `limit`; replaced by a uniform random position, `trials` reset.
- Evaluations: F at init; per step `2F` plus 1 if a scout fired.
- Population: `2F` agents. Agents `0..F-1` are employed bees at the position they last evaluated; `F..2F-1` are onlookers at the position they last evaluated. An employed bee whose source was abandoned this step has role `"scout"`. Roles `"employed"`, `"onlooker"`, `"scout"`. Agent channel `source_index` (stride 1). Global channels `food_positions` (stride F·dims), `food_fitness` (stride F), `trials` (stride F).

- [ ] **Step 1: Write failing tests:**

```cpp
TEST(Abc, ConvergesOnSphere)      { /* defaults, seed 1, 200 steps → < 1e-6 */ }
TEST(Abc, EvaluationCountNoScouts){ /* limit 1000, 50 steps → 20 + 50 * 40 = 2020 */ }
TEST(Abc, ScoutsAppear)           { /* limit 1, sphere: some step within the first 20 has an agent with role "scout" */ }
TEST(Abc, AtMostOneScoutPerStep)  { /* limit 1, 50 steps: scout-role count per step <= 1 */ }
TEST(Abc, StaysInBounds)          { /* schwefel, 50 steps */ }
TEST(Abc, Deterministic)          { /* same seed → identical food_positions after 20 steps */ }
```

- [ ] **Step 2: Run** `ctest --test-dir build -R Abc` — expect FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** — expect PASS.
- [ ] **Step 5: Commit** `feat: add artificial bee colony`

---

### Task 10: Ant Colony Optimization (Ant System) on TSP

**Files:**
- Create: `include/ethorithm/algorithms/aco.hpp`, `src/algorithms/aco.cpp`, `tests/aco_test.cpp`

**Interfaces:**
- Consumes: `GraphOptimizer`, `Tour`, `GraphProblem` (Tasks 5–6).
- Produces: `class Aco : public GraphOptimizer`, id `"aco"`, name `"Ant Colony Optimization"`.

| Param | Type | Range | Default |
|---|---|---|---|
| `ant_count` | Integer | [1, 500] | 20 |
| `alpha` | Real | [0, 5] | 1.0 |
| `beta` | Real | [0, 10] | 3.0 |
| `evaporation` | Real | [0.01, 1] | 0.5 |
| `deposit` | Real | [0.01, 1000] | 1.0 |
| `initial_pheromone` | Real | [0.001, 10] | 1.0 |

- Phases: `construct_tours`, `evaporate`, `deposit`.
- Each ant starts at a uniformly random city and picks the next unvisited city `j` with probability ∝ `τᵢⱼ^α · ηᵢⱼ^β`, where `η = 1 / max(cost, 1e-9)` so coincident cities stay finite. If every weight is 0 (e.g. α = β = 0 cases that underflow), pick uniformly among unvisited cities.
- Evaporate: `τ ← (1 − evaporation)·τ`, floored at `1e-12` so pheromone never reaches 0. Deposit: each ant adds `deposit / L` to both directions of every edge in its tour (symmetric).
- Evaluations: `ant_count` per step (one tour length each); 0 at init.
- `best()` before the first step returns an empty position and `+inf` fitness.
- Population: one agent per ant; `dimensions = 2`, position = the coordinates of the ant's start city; role `"ant"`; fitness = its tour length (`+inf` before the first step). Agent channel `tour` (stride n, city indices). Global channel `pheromone` (stride n·n).
- `Solution.position` holds the best tour as city indices converted to `double`.

- [ ] **Step 1: Write failing tests:**

```cpp
TEST(Aco, FindsOptimalCircleTour) {
  auto g = tsp::circle(12, 5.0); Aco aco; aco.initialize(g, {}, 1);
  for (int i = 0; i < 50; ++i) aco.step();
  EXPECT_NEAR(aco.best().fitness, 2 * 12 * 5.0 * std::sin(M_PI / 12), 1e-9);
}
TEST(Aco, ToursArePermutations)        { /* random(20, seed 3), 10 steps: each ant's tour channel is a permutation of [0,20) */ }
TEST(Aco, PheromoneSymmetricAndPositive){ /* after 30 steps: τ[i][j] == τ[j][i], all > 0 and finite */ }
TEST(Aco, CoincidentCitiesStayFinite)  { /* points {0,0},{0,0},{1,0},{0,1}: 20 steps, best fitness finite, pheromone finite */ }
TEST(Aco, EvaluationCount)             { /* 10 steps, 20 ants → 200 */ }
TEST(Aco, Deterministic)               { /* same seed → same best tour after 20 steps */ }
```

- [ ] **Step 2: Run** `ctest --test-dir build -R Aco` — expect FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** — expect PASS.
- [ ] **Step 5: Commit** `feat: add ant colony optimization for TSP`

---

### Task 11: Registry and conformance tests for every algorithm

**Files:**
- Create: `include/ethorithm/registry.hpp`, `src/registry.cpp`, `tests/conformance_test.cpp`

**Interfaces:**
- Consumes: `Pso` (Task 7), `Aco` (Task 10), `validate_schema` (Task 3).
- Produces:
  ```cpp
  enum class ProblemKind { Continuous, Graph };
  enum class Family { Evolutionary, Swarm, Ants };
  struct AlgorithmInfo { std::string id; std::string name; Family family; ProblemKind kind; };
  std::vector<AlgorithmInfo> algorithms();       // v0.1.0: pso(Swarm, Continuous), aco(Ants, Graph)
                                                 // GA and ABC are added here when Tasks 8-9 land
  std::unique_ptr<ContinuousOptimizer> make_continuous(std::string_view id);  // unknown or wrong kind throws invalid_argument
  std::unique_ptr<GraphOptimizer> make_graph(std::string_view id);
  ```

- [ ] **Step 1: Write failing conformance tests.** Parameterise over `algorithms()` (gtest `TEST_P`), using `benchmarks::rastrigin()` for continuous and `tsp::random(15, 2)` for graph:

```cpp
TEST_P(Conformance, IdAndNameMatchRegistry)    { /* constructed object's id()/name() equal AlgorithmInfo */ }
TEST_P(Conformance, SchemaIsValid)             { EXPECT_NO_THROW(validate_schema(opt->schema())); }
TEST_P(Conformance, AnnouncesOnlyDeclaredPhasesInOrder) {
  // observer over 3 steps: the sequence equals phases() repeated 3 times
}
TEST_P(Conformance, MinimumParamsRun) {
  // Params with every schema entry at its min (PSO: population 2; ACO: ant_count 1, alpha = beta = 0)
  // 10 steps: no throw; best().fitness finite after step 10; no NaN in population().positions
}
TEST_P(Conformance, ReuseEqualsFresh)          { /* initialize seed 3 + 5 steps, then initialize seed 9 + 4 steps
                                                    == fresh object seed 9 + 4 steps (best, positions, evaluations) */ }
TEST_P(Conformance, PopulationShapesConsistent){ /* positions.size() == size()*dimensions; roles.size() == size();
                                                    every role < role_names.size(); every channel's data size matches its scope */ }
TEST(Registry, UnknownIdThrows)                { EXPECT_THROW(make_continuous("nope"), std::invalid_argument); }
TEST(Registry, WrongKindThrows)                { EXPECT_THROW(make_continuous("aco"), std::invalid_argument); }
```

- [ ] **Step 2: Run** `ctest --test-dir build -R "Conformance|Registry"` — expect FAIL.
- [ ] **Step 3: Implement the registry.** Fix any algorithm that fails a conformance test in its own file.
- [ ] **Step 4: Run the full suite** `ctest --test-dir build --output-on-failure` — expect all PASS.
- [ ] **Step 5: Commit** `feat: add algorithm registry and conformance tests`

---

### Task 12: Packaging, install consumer, Emscripten check, README, tag

**Files:**
- Create: `cmake/ethorithmConfig.cmake.in`, `tests/install_consumer/CMakeLists.txt`, `tests/install_consumer/main.cpp`, `include/ethorithm/ethorithm.hpp` (umbrella header)
- Modify: `CMakeLists.txt` (install/export rules), `.github/workflows/ci.yml`, `README.md`

**Interfaces:**
- Produces: `find_package(ethorithm 0.1 REQUIRED)` → `ethorithm::ethorithm`; `#include <ethorithm/ethorithm.hpp>` pulls in every public header. `FetchContent` consumption works with tests off by default.

- [ ] **Step 1: Add install/export rules**: `install(TARGETS ethorithm EXPORT ethorithmTargets ...)`, install `include/` and the generated `version.hpp`, `install(EXPORT ... NAMESPACE ethorithm::)`, `configure_package_config_file` + `write_basic_package_version_file(COMPATIBILITY SameMinorVersion)`.
- [ ] **Step 2: Write the consumer** `tests/install_consumer/main.cpp`: runs PSO on sphere for 50 steps via `make_continuous("pso")`, returns non-zero if `best().fitness >= 1e-3`.
- [ ] **Step 3: Verify locally:**

```bash
cmake -S . -B build -G Ninja -DCMAKE_INSTALL_PREFIX="$PWD/build/stage"
cmake --build build && cmake --install build
cmake -S tests/install_consumer -B build/consumer -G Ninja -DCMAKE_PREFIX_PATH="$PWD/build/stage"
cmake --build build/consumer && ./build/consumer/consumer
```

Expected: consumer exits 0.
- [ ] **Step 4: Extend CI** with two jobs: `install-consumer` (the commands above) and `emscripten` (`mymindstorm/setup-emsdk@v14` with emsdk `3.1.74`, then `emcmake cmake -S . -B build-wasm -DETHORITHM_BUILD_TESTS=OFF && cmake --build build-wasm`). The Emscripten job only compiles the library; it guarantees a release can't break `ethorithm-sim`.
- [ ] **Step 5: Write `README.md`**: a **Requirements** section first, with copy-paste commands:
  - Required: GCC ≥ 13 or Clang ≥ 17, CMake ≥ 3.21, Ninja, git, internet on first configure (GoogleTest is fetched). Command: `sudo apt update && sudo apt install -y build-essential cmake ninja-build git`
  - Optional: Clang (`sudo apt install -y clang lld`, build with `-DCMAKE_CXX_COMPILER=clang++`); Emscripten 3.1.74 for the WebAssembly compile check (`git clone https://github.com/emscripten-core/emsdk.git ~/emsdk && cd ~/emsdk && ./emsdk install 3.1.74 && ./emsdk activate 3.1.74`, then `source ~/emsdk/emsdk_env.sh` in the build shell only, then `emcmake cmake -S . -B build-wasm -DETHORITHM_BUILD_TESTS=OFF && cmake --build build-wasm`).
  Then: what Ethorithm is, the algorithm table (id, family, problem kind), a 15-line usage example (PSO with an observer printing phases), build/test commands, consuming via `find_package` and via `FetchContent` (`GIT_TAG v0.1.0`), license.
- [ ] **Step 6: Run the full suite and the consumer once more** — expect all PASS.
- [ ] **Step 7: Commit** `chore: add packaging, install consumer and emscripten CI`
- [ ] **Step 8: Tag locally** `git tag -a v0.1.0 -m "ethorithm v0.1.0"`. Do not push: the GitHub repo does not exist yet.
