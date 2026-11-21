# Ethorithm — Design

**Status:** approved 2026-11-21
**Date:** 2026-11-21
**Name:** Ethorithm (ethology + algorithm). Repo `ethorithm`, C++ namespace `ethorithm::`, CMake package `ethorithm`, site `ethorithm.fadilabib.com` (ethorithm.com/.dev/.io appeared unregistered on 2026-11-21).

## Intent

Fadi is deeply interested in bio-inspired algorithms and wants to write them
in C++, publish them as an open-source library, and show them off on
fadilabib.com in an interactive 3D simulator.

A visitor should leave the site having:

1. **Learned how the algorithms work**, not only watched dots move.
2. **Been impressed** by the craft of the demonstration.
3. **Become curious about the code** and gone to read it.

Those three goals, in that order, settle most trade-offs below.

## Goals

- A standalone, ROS-free C++ library of bio-inspired algorithms, MIT licensed,
  with tests.
- A website at a subdomain of fadilabib.com (`ethorithm.fadilabib.com`) that
  runs **that same C++** in the browser through WebAssembly.
- For each algorithm: an explanation page with a live 3D simulation, parameter
  controls, run/pause/step, and a code view that highlights the block of the
  real C++ source for the phase currently executing.
- A comparison view: several algorithms on the same problem, same seed, side
  by side, with a convergence chart.
- Adding a new algorithm costs one C++ file, its parameter schema, phase
  markers, and an explanation page, and **no new frontend code** as long as it
  uses an existing scene type.

## Non-goals

- Competing with pagmo or other general optimization libraries on breadth or
  performance.
- A backend, accounts, saved runs on a server, or anything requiring a
  running server.
- High-dimensional benchmarking suites in v1. Visual problems are 2D
  (rendered as 3D terrain) or graphs.
- ROS integration. ethobot can consume the library later (see Relation to
  ethobot), but that is outside this project.

## Anti-goals (failures even if it technically works)

- The animation is not driven by the real C++, e.g. a JS re-implementation or
  a pre-recorded animation.
- Explanations that stay at the level of the metaphor ("wolves hunt") and never
  show the actual update rules.
- Stuttering or freezing on an ordinary laptop, or the page being unusable on a
  phone.
- An architecture where each new algorithm needs custom frontend work.

## Constraints

- **Hosting:** Vercel, static only. A subdomain of fadilabib.com. Moving to
  another static host is acceptable if Vercel ever can't serve something, but
  nothing in this design requires that.
- **License:** MIT (my call, matching ethobot; Fadi said MIT or Apache-2.0 are
  both acceptable, so switching to Apache-2.0 is a one-file change).
- **Language:** C++17 for the library, so ethobot (ROS 2 Jazzy, C++17) can link
  it unchanged.
- **Browser:** WebGL2, current Chrome, Firefox and Safari, desktop and mobile.

## Approaches considered

| Approach | Trade-off | Decision |
|---|---|---|
| **A. C++ → WebAssembly (Emscripten) in a Web Worker, three.js rendering, static Astro site** | The browser runs the published C++, so the code view is honest. No server cost. Costs an Emscripten build step and clumsier debugging. | **Chosen** by Fadi. |
| B. Native C++ on a server, streaming state over WebSocket | Needs an always-on server Vercel can't host. Compute cost per visitor. Latency makes sliders feel sluggish. | Rejected. |
| C. Re-implement algorithms in TypeScript for the site | Two codebases that drift. Breaks the "this is my real code" claim. | Rejected (violates an anti-goal). |
| D. Game engine (Godot/Unity) web export | Large downloads, poor at text-heavy explanation pages. | Rejected. |

## Design

### Repositories

Two repositories, decided by Fadi: the simulator stays away from the
algorithms.

| Repo | Contents | Depends on |
|---|---|---|
| **`ethorithm`** | The C++ library only: algorithms, problems, RNG, `Observer` hooks, tests, docs, this design doc. MIT, tagged releases. Nothing about simulation, WebAssembly or the web. | Standard library only |
| **`ethorithm-sim`** | `trace` (records snapshots from observer hooks), WASM bindings, worker, 3D simulator, Astro site, code view, CI/deploy to `ethorithm.fadilabib.com`. Has its own short design doc for its internals, linking here. | A **pinned, tagged** `ethorithm` release via CMake `FetchContent` |

```
┌──────────────────── ethorithm (C++) ────────────────────┐
│  algorithms · problems · RNG · Observer hooks · tests    │
│  knows nothing about simulation; ethobot uses it as-is   │
└──────────────────────────────────────────────────────────┘
                     ▲ pinned tag
┌──────────────────── ethorithm-sim ──────────────────────┐
│  trace      Observer that records phase snapshots (C++)  │
│  wasm       Emscripten/embind over ethorithm + trace     │
│  worker     owns the WASM module, runs algorithms        │
│  simulator  scenes, playback, panels, controls (React)   │
│  site       Astro + MDX pages, code view, comparisons    │
└──────────────────────────────────────────────────────────┘
```

**Release flow:** change an algorithm in `ethorithm` → tag (e.g. `v0.3.0`) →
bump the pin in `ethorithm-sim` → its CI rebuilds and deploys. The site shows
the running library version with a link to the tag.

**Adding an algorithm:** one PR to `ethorithm` (algorithm, parameter schema,
phase announcements, tests), then one PR to `ethorithm-sim` (bump pin,
explanation page, and a new panel only if the algorithm needs one).

### Library (`ethorithm`)

Plain C++17, no dependencies beyond the standard library (Eigen optional, only
if an algorithm truly needs it, e.g. CMA-ES). Installable with CMake
(`find_package(ethorithm)`), usable from ethobot unchanged.

**Problems.** Two kinds. Both can be built from data at runtime, not only from
built-in functions, so later visitor-made problems need no redesign.

- `ContinuousProblem`: dimensions, bounds, objective `f(x) -> double`
  (minimize). v1 benchmark functions: Sphere, Rastrigin, Ackley, Rosenbrock,
  Himmelblau, Schwefel. All visual runs use 2 dimensions.
- `GraphProblem`: nodes with positions and an edge-cost matrix. v1: TSP
  instances (random, a couple of fixed layouts, and visitor-placed cities).

**Algorithm interface** (sketch; exact signatures left to the builder):

```cpp
namespace ethorithm {

class Observer {                       // all optional, default no-op
public:
  virtual ~Observer() = default;
  virtual void on_phase(std::string_view name) {}
  virtual void on_iteration_end(const PopulationView & pop) {}
};

template <class Problem>
class Optimizer {
public:
  virtual ~Optimizer() = default;
  virtual ParamSchema schema() const = 0;          // name, type, range, default, docs
  virtual void initialize(const Problem & p, const Params & params, Seed seed) = 0;
  virtual void step() = 0;                         // one full iteration
  virtual PopulationView population() const = 0;   // positions, fitness, role ids, extra channels
  virtual Solution best() const = 0;
  virtual std::size_t evaluations() const = 0;     // objective evaluations so far
  void set_observer(Observer * o) { observer_ = o; }
protected:
  void announce(std::string_view phase) { if (observer_) observer_->on_phase(phase); }
private:
  Observer * observer_ = nullptr;
};

using ContinuousOptimizer = Optimizer<ContinuousProblem>;  // PSO, GA, ABC, ...
using GraphOptimizer      = Optimizer<GraphProblem>;       // ACO, GA-on-TSP

}  // namespace ethorithm
```

- `schema()` drives the UI controls; there is no per-algorithm UI code.
- `PopulationView` exposes positions, fitness and role ids, plus optional
  named extra channels (velocity, chromosome, per-edge pheromone) that the sim
  may render.
- An algorithm **never pauses mid-iteration**. It only announces phases.
  Without an observer, announcements cost a null check.
- **Determinism:** all randomness flows from the seed (see "Settled after
  builder review").

**Phases.** Each iteration is split into named phases, e.g. PSO:
`velocity_update → position_update → evaluate → update_bests`; Bee Colony:
`employed → onlooker → scout`. Each phase starts with `announce("<name>")`
and runs until the next announcement. Those calls are the only trace of the
simulator in library code, and they also show a reader where phases begin.

### Simulator (`ethorithm-sim`)

**trace (C++).** An `Observer` that records a snapshot of the population at
every phase boundary and at iteration end. Step-by-step teaching mode is
**playback of recorded phase snapshots**, not pausing the algorithm.

**Code view extraction.** At build time a tool reads the pinned library
source and cuts each algorithm into regions at its `announce(...)` calls,
producing a JSON manifest (file, line range, code text, GitHub link at the
pinned tag). The code view highlights the region of the phase being played.

**WASM layer.**

- Emscripten + embind expose: list algorithms and problems, get schemas,
  initialize (including data-built problems), step, and read recorded
  snapshots.
- Snapshots are returned as typed arrays (`Float32Array`) and transferred to
  the main thread without copying.
- Single-threaded WASM in v1 (no SharedArrayBuffer), so no special
  cross-origin headers are needed.

**Web app.**

- **Astro** static site. Explanation pages in **MDX**. The simulator is a
  **React + React Three Fiber** component placed into pages.
- **Web Worker** owns the WASM module. Protocol (roughly):
  `init {algorithm, problem, params, seed}`, `run {speed}`, `pause`,
  `step`, `reset`; the worker replies with recorded snapshots. Phase-by-phase
  stepping is handled by the simulator's playback.
- **Scene types** (the only rendering code; each algorithm picks one):
  - `TerrainScene`: the 2D objective drawn as a 3D height field (low = good),
    agents as instanced meshes coloured by role, optional trails and velocity
    arrows.
  - `GraphScene`: TSP cities as nodes; edges rendered by value (e.g. pheromone
    as glow/thickness); best tour highlighted; click to add/drag cities.
  - Later waves add `FlockScene` (Boids) and `GridScene` (Physarum).
- **Controls panel:** generated from `schema()`, plus problem picker, seed,
  speed, run/pause/step/step-phase/reset, and named presets per algorithm
  ("make PSO get stuck in a local minimum").
- **Code view:** the algorithm's C++ with the current phase region
  highlighted; a link to the exact file and lines at the pinned tag.
- **Convergence chart:** best fitness over iterations (evaluations on the
  comparison page).
- **URL state:** algorithm, problem, params, seed and library version are
  encoded in the URL so any run can be shared.
- **Visitor interaction in v1:** built-in problems, parameters, seed, and
  placing/dragging TSP cities. Sculpting terrain and placing obstacles come in
  a later wave.

### Scripts, labels and video export

Fadi will record videos from the simulator with planned labels. The same
artifact also powers guided tours on the site.

- **Timeline playback.** Every run is a recorded, seed-reproducible timeline:
  scrub, pause, step by phase, change playback speed.
- **Script:** a TypeScript file in `ethorithm-sim` holding the run
  (algorithm, problem, params, seed), camera keyframes, and labels. Typed, so
  mistakes are caught at build time. Times are iteration numbers (phase
  precision allowed).

  ```ts
  export default script({
    run: { algorithm: "pso", problem: "rastrigin", params: { inertia: 0.9 }, seed: 42 },
    camera: [ { at: 0, orbit: "wide" }, { at: 30, focus: "best", zoom: 2 } ],
    labels: [
      { from: 0,  to: 10, target: "best",        text: "Best so far" },
      { from: 25, to: 40, target: { agent: 12 }, text: "Trapped in a local minimum" },
    ],
  });
  ```

- **Label targets:** an agent, a role group, the global best, a terrain
  point, a graph node or edge. Labels follow moving targets and fade in/out.
- **Author mode:** scrub to a moment, click an agent or terrain point, and a
  ready-made label line is copied to the clipboard; a "save camera" button
  does the same for camera keyframes. No timeline editor in v1.
- **Video export:** deterministic frame-by-frame render in the browser
  (WebCodecs + an MP4 muxer) at a fixed frame rate and resolution, e.g.
  1080p60 landscape or 1080x1920 vertical. Frame-by-frame means smooth output
  even when the machine can't render in real time. Author-only; not exposed to
  visitors in v1.
- **Guided tours:** the same script plays live on an explanation page;
  visitors can pause at any point and take over the controls.
- Live drawing/telestration while recording is out of scope.

### Page structure (each algorithm)

1. The biological idea, briefly.
2. Live simulation with controls, optionally as a guided tour (script).
3. The actual update rules, with the math.
4. Code view synced to the simulation.
5. "Try this" presets that demonstrate key behaviours (exploration vs
   exploitation, premature convergence, the effect of each parameter).

Plus: a landing page (catalog by family), and a comparison page.

### Algorithm catalog and waves

| Wave | Contents |
|---|---|
| **1 (first release)** | Foundation: `ethorithm` library, `ethorithm-sim` WASM build, worker, `TerrainScene`, `GraphScene`, controls, timeline playback, scripts with labels and camera keyframes, author mode, video export, guided tours, code view, chart, comparison page, CI/deploy. Algorithms: **PSO**, **Genetic Algorithm** (real-valued on terrain, plus a chromosome panel showing crossover/mutation), **Artificial Bee Colony**, **ACO** (on TSP). |
| 2 | Firefly, Grey Wolf, Cuckoo Search, Bat, Differential Evolution. A "metaphor exposed" comparison page showing which newer swarm methods behave like PSO (after Sörensen, *Metaheuristics — the metaphor exposed*, 2015). GA on TSP (permutation encoding) for a GA-vs-ACO comparison. |
| 3 | Physarum (slime mould network), Boids, CMA-ES, 3D drone path planning with multi-waypoint PSO (links to ethobot). |

### Quality bar

- **Library tests (GoogleTest, in `ethorithm`):** each algorithm converges on Sphere within a set
  budget; bounds are respected; same seed gives an identical run; parameter
  schemas are valid.
- **Library CI** (`ethorithm`): build and test on Linux with GCC and Clang;
  also compile with Emscripten so a release can't break the sim build.
- **WASM smoke test** in Node (`ethorithm-sim`): load the module, run each
  algorithm a few steps, check the snapshot shape.
- **Web:** Playwright smoke test that each algorithm page loads, runs, and
  renders without console errors.
- **Performance target:** 60 fps with ~200 agents on a mid-range laptop;
  usable (≥30 fps, reduced agent count) on a recent phone.

### Build and deploy

- `ethorithm-sim` GitHub Actions: fetch the pinned `ethorithm` tag → build
  WASM with emsdk → run the code-view extractor → build Astro → deploy to
  Vercel with
  `vercel deploy --prebuilt` (Vercel's build image has no Emscripten, so the
  build happens in Actions). (My call.)
- Preview deployments per pull request; production from `main`.
- DNS: a CNAME for the chosen subdomain pointing at Vercel.

### Relation to ethobot

ethobot's `PsoSolver` is currently tied to ROS (it returns ROS messages and
reads the ROS clock). Long-term, ethobot should depend on this library (via
CMake `FetchContent` or a submodule) and keep only a thin ROS adapter. The
only requirement on this project is that `ethorithm` stays ROS-free and
installable with CMake. Migrating ethobot is a separate piece of work.

## Decided by Fadi

- Approach A (C++ → WASM, three.js, static site).
- Hosted on Vercel under a subdomain of fadilabib.com; another host is fine if
  ever needed.
- License MIT or Apache-2.0.
- Algorithms include GA, bee colony, and others beyond PSO/ACO.
- Name: Ethorithm.
- Videos with planned labels; scripts drive both video export and guided tours.
- Two repos: `ethorithm` (library) and `ethorithm-sim` (simulator and site);
  the simulator stays away from the algorithms.

## My calls (correct any)

- MIT license; C++17; Astro + MDX + React Three Fiber.
- `trace` and the WASM bindings live in `ethorithm-sim`, not the library.
- Algorithms announce phases through an optional `Observer`; step-by-step mode
  is playback of recorded phase snapshots, not pausing the algorithm.
- Code-view regions are cut at `announce(...)` calls; no comment markers.
- `ethorithm-sim` pins `ethorithm` by tag via `FetchContent`.
- v1 visitor interaction: built-in problems, parameters, seed, placing TSP
  cities. Terrain sculpting and obstacles later.
- 2D problems rendered as 3D terrain for continuous algorithms.
- Wave split and wave-1 algorithm set as above.
- Phase-region highlighting instead of literal line tracing.
- Build in GitHub Actions, deploy prebuilt to Vercel.
- Single-threaded WASM in v1.

## Settled after builder review (my calls)

- **Algorithm-specific panels.** Scenes stay generic. Beyond them, an
  algorithm may opt into extra panels (e.g. GA's chromosome panel) by
  publishing optional named data channels in its snapshot; the web app keeps a
  small registry of panel components keyed by channel name. Algorithms without
  extra channels need zero frontend code; a panel, once built, is reusable by
  any algorithm emitting that channel. GA's chromosome panel is the first one.
- **Fair comparison.** The library counts objective evaluations. The comparison
  page gives every algorithm the same **evaluation budget** and plots best
  fitness against evaluations, stepping algorithms unevenly as needed.
  Single-algorithm pages show iterations, which is easier to follow. Core
  convergence tests use evaluation budgets.
- **Determinism.** The library ships its own small RNG (e.g. xoshiro256**/PCG)
  and its own uniform/normal sampling, not `std::` distributions, so a seed
  means the same run in every browser. Native and WASM builds are **not**
  required to be bit-identical (libm differences are tolerated); native tests
  check behaviour, not exact trajectories.
- **Shared URLs across releases.** URLs carry the library version. If a link
  is opened on a newer release, the run still loads but a notice says it may
  differ from the original. Old builds are not kept deployed.

## Left to the builder

Visual style, colours, shaders and camera behaviour; exact C++ signatures;
choice of chart library; exact preset values; first drafts of explanation text
(Fadi reviews all explanation text before release).
