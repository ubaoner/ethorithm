#!/usr/bin/env python3
"""Do the tests notice a broken algorithm?

Copies the sources to a temporary folder, breaks one line at a time, and runs the C++ tests on each altered copy.
Prints which alterations the tests caught, and exits with 1 if any survived. See CONTRIBUTING.md.

    python3 tools/mutation_check.py [--jobs N] [--only NAME ...]

Needs Python 3.6 or newer.
"""
import argparse
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Everything CMake needs for the library and its tests.
SOURCES = ("CMakeLists.txt", "cmake", "include", "src", "tests")

COLONY = "src/detail/ant_colony.cpp"
WALK = "src/detail/ant_walk.cpp"
TOUR = "src/detail/tour_search.cpp"
ACO = "src/algorithms/aco.cpp"
MMAS = "src/algorithms/mmas.cpp"
PSO = "src/algorithms/pso.cpp"
BREEDING = "src/detail/bit_breeding.cpp"
ABC = "src/algorithms/abc.cpp"
GA = "src/algorithms/ga.cpp"
GA_BINARY = "src/algorithms/ga_binary.cpp"
PLACEMENT_HEURISTICS = "src/heuristics/placement_heuristics.cpp"
SIGNAL = "src/problems/signal_search.cpp"
SEARCH_HEURISTICS = "src/heuristics/search_heuristics.cpp"
KNAPSACK = "src/problems/knapsack.cpp"
KNAPSACK_EXACT = "src/exact/knapsack_exact.cpp"

# (name, file, text, replacement). The text is part of one line and must be in the file exactly once.
ALTERATIONS = (
    ("ants keep the longest tour as best", COLONY,
     "if (lengths_[a] < best_.fitness) {", "if (lengths_[a] > best_.fitness) {"),
    ("ants prefer long legs", WALK,
     "std::pow(1.0 / std::max(cost, MIN_COST), beta)", "std::pow(std::max(cost, MIN_COST), beta)"),
    ("ants lose the minimum-cost guard", WALK,
     "std::max(cost, MIN_COST)", "cost"),
    ("aco pheromone never evaporates", ACO,
     "std::max((1.0 - evaporation_) * t, min_pheromone_)", "std::max(t, min_pheromone_)"),
    ("aco trails have a fixed floor", ACO,
     "min_pheromone_ = MIN_PHEROMONE * start;", "min_pheromone_ = MIN_PHEROMONE;"),
    ("aco lays no trail on the closing leg", ACO,
     "tours_[a * n_ + (k + 1) % n_]", "tours_[a * n_ + (k + 1 < n_ ? k + 1 : k)]"),
    ("mmas has no upper trail limit", MMAS,
     "t = std::clamp(t, tau_min_, tau_max_);", "t = std::max(t, tau_min_);"),
    ("mmas best tour deposits a round late", MMAS,
     "(iteration() + 1) % global_best_every_ == 0", "iteration() % global_best_every_ == 0"),
    ("pso skips the lower speed limit", PSO,
     "if (v < -max_velocity_[d]) {", "if (v < -1e300) {"),
    ("pso skips the upper bound", PSO,
     "} else if (x > p.upper()[d]) {", "} else if (x > 1e300) {"),
    ("pso personal best keeps the worse point", PSO,
     "if (fitness_[i] < personal_best_fitness_[i]) {", "if (fitness_[i] > personal_best_fitness_[i]) {"),
    ("ga tournament picks the worst", BREEDING,
     "if (fitness_[rival] < fitness_[winner]) winner = rival;",
     "if (fitness_[rival] > fitness_[winner]) winner = rival;"),
    ("ga crossover takes both halves from one parent", BREEDING,
     "std::copy(second + cut, second + bits_, child + cut);", "std::copy(first + cut, first + bits_, child + cut);"),
    ("ga elites are the worst", BREEDING,
     "next_roles_[order[k]] = ELITE;", "next_roles_[order[count_ - 1 - k]] = ELITE;"),
    ("ga reads its Gray code as plain binary", GA,
     "(gray_code ? bits[b] ^ (value & 1) : bits[b])", "(gray_code && count == 0 ? 0 : bits[b])"),
    ("ga_binary lets NaN through", GA_BINARY,
     "if (std::isnan(fitness)) fitness =", "if (false) fitness ="),
    ("ga_binary keeps the worst as best", GA_BINARY,
     "|| fitness < best_.fitness", "|| fitness > best_.fitness"),
    ("breeding cuts a single choice", BREEDING,
     "if (bits_ > 1 && next_roles_", "if (next_roles_"),
    ("breeding hides the flipped bits", BREEDING,
     "mutated_[k] = 1;", "mutated_[k] = 0;"),
    ("a pick may breed with itself", BREEDING,
     "if (other >= one) ++other;", "if (other > one) ++other;"),
    ("kept picks are dropped", GA_BINARY,
     "keep_picks ? chosen.size() : 0;", "keep_picks ? 0 : 0;"),
    ("a kept pick moves without its genes", BREEDING,
     "parents_[i * 2] = parents_[i * 2 + 1] = picks[i];", "parents_[i * 2] = parents_[i * 2 + 1] = i;"),
    ("a child by hand takes the wrong sides of the cut", GA_BINARY,
     "breeding_.splice(parent_a, parent_b, cut,", "breeding_.splice(parent_b, parent_a, cut,"),
    ("every child takes the wrong sides of the cut", BREEDING,
     "splice(parents_[i * 2], parents_[i * 2 + 1], cuts_[i],",
     "splice(parents_[i * 2 + 1], parents_[i * 2], cuts_[i],"),
    ("children made by hand mutate", GA_BINARY,
     "breeding_.mutate(rng(), kept + children.size());", "breeding_.mutate(rng(), kept);"),
    ("failed breeding keeps the unfinished generation", GA_BINARY,
     "breeding_ = std::move(breeding_before);", "(void)breeding_before;"),
    ("failed breeding keeps the best of the unfinished generation", GA_BINARY,
     "best_ = std::move(best_before);", "(void)best_before;"),
    ("failed breeding counts its evaluations", GA_BINARY,
     "restore_evaluations(evaluations_before);", "(void)evaluations_before;"),
    ("failed breeding uses up random numbers", GA_BINARY,
     "rng() = rng_before;", "(void)rng_before;"),
    ("knapsack refuses a load at the limit", KNAPSACK,
     "if (weight <= limit) return", "if (weight < limit) return"),
    ("knapsack overweight costs as little as empty", KNAPSACK,
     "OVERWEIGHT_COST = 1.0;", "OVERWEIGHT_COST = 0.0;"),
    ("knapsack default penalty is too small", KNAPSACK,
     "2.0 * largest", "0.5 * largest"),
    ("exact knapsack takes a parcel twice", KNAPSACK_EXACT,
     "w = capacity; w >= weights[i]; --w", "w = weights[i]; w <= capacity; ++w"),
    ("abc partner may be the source itself", ABC,
     "if (partner >= source) ++partner;", "if (partner > source) ++partner;"),
    ("abc scout comes one failure early", ABC,
     "if (trials_[worn] > limit_) {", "if (trials_[worn] >= limit_) {"),
    ("abc publishes running sums as shares", ABC,
     "usable ? weights[i] / total", "usable ? cumulative[i] / total"),
    ("abc records the start of a move after it", ABC,
     "record_start(bee, from, food_fitness_[source]);", "record_start(bee, x, fitness);"),
    ("abc records its own source as the partner's place", ABC,
     "record_partner(bee, partner, other, d);", "record_partner(bee, partner, from, d);"),
    ("k-means keeps the worst start", PLACEMENT_HEURISTICS,
     "run.squares < squares_", "run.squares > squares_"),
    ("the ground never blocks the signal", SIGNAL,
     "above += std::max(0.0, ground(terrain, x, y) -", "above += 0.0 * std::max(0.0, ground(terrain, x, y) -"),
    ("obstruction has no upper limit", SIGNAL,
     "std::min(OBSTRUCTION_DB_PER_METRE * above, MAX_OBSTRUCTION_DB)", "OBSTRUCTION_DB_PER_METRE * above"),
    ("the loss depends on the direction", SIGNAL,
     "if (std::tie(b.x, b.y) < std::tie(a.x, a.y)) std::swap(a, b);", ""),
    ("a ridge is rounded twice", SIGNAL,
     "std::fma(ridge.metres, slope * slope, hill)", "ridge.metres * (slope * slope) + hill"),
    ("the sweep flies every lane the same way", SEARCH_HEURISTICS,
     "lane % 2 == 0 ? k : per_lane - 1 - k", "k"),
    ("a simple search keeps the worst as best", SEARCH_HEURISTICS,
     "if (value < best_) {", "if (value > best_) {"),
    ("tour length leaves out the closing leg", TOUR,
     "for (std::size_t k = 0; k < n; ++k) total +=", "for (std::size_t k = 0; k + 1 < n; ++k) total +="),
    ("2-opt reverses one stop too few", TOUR,
     "t.begin() + static_cast<std::ptrdiff_t>(j) + 1);", "t.begin() + static_cast<std::ptrdiff_t>(j));"),
)


def check_alterations(alterations):
    """Stops before anything is built if the sources have moved on from the list above."""
    problems = []
    for name, file, text, replacement in alterations:
        lines = (ROOT / file).read_text(encoding="utf-8").splitlines()
        found = sum(line.count(text) for line in lines)
        if found != 1:
            problems.append(f"{name}: {text!r} is in {file} {found} times, not once")
        if text == replacement:
            problems.append(f"{name}: the replacement changes nothing")
    if problems:
        sys.exit("mutation_check: update the list of alterations\n  " + "\n  ".join(problems))


def run(command, log):
    with open(log, "w", encoding="utf-8") as out:
        return subprocess.run(command, stdout=out, stderr=subprocess.STDOUT).returncode


def tail(log, lines=30):
    return "\n".join(Path(log).read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])


def build_and_test(build, jobs, log):
    """Returns None when the build fails, else the names of failed tests (empty: all passed)."""
    if run(["cmake", "--build", str(build), "--parallel", str(jobs)], log) != 0:
        return None
    code = run(["ctest", "--test-dir", str(build), "-j", str(jobs), "--stop-on-failure", "--no-tests=error",
                "--output-on-failure"], log)
    if code == 0:
        return []
    text = Path(log).read_text(encoding="utf-8", errors="replace")
    failed = re.findall(r"^\s*\d+ - (\S+) \((?!Skipped|Disabled)", text, re.MULTILINE)
    if not failed:
        # Not evidence that the tests noticed anything: ctest itself went wrong.
        sys.exit(f"mutation_check: ctest exited with {code} without naming a failed test\n" + tail(log))
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1),
                        help="parallel compiles and tests (default: %(default)s)")
    parser.add_argument("--only", nargs="+", metavar="NAME", help="run only the alterations with these names")
    args = parser.parse_args()

    alterations = ALTERATIONS
    if args.only:
        unknown = set(args.only) - {a[0] for a in ALTERATIONS}
        if unknown:
            sys.exit(f"mutation_check: no alteration named {', '.join(sorted(unknown))}")
        alterations = tuple(a for a in ALTERATIONS if a[0] in args.only)
    check_alterations(ALTERATIONS)
    # SIGTERM would end the script at once; as an exception it lets the temporary folder be removed.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))

    with tempfile.TemporaryDirectory(prefix="mutation_check.") as scratch:
        copy, build, log = Path(scratch, "source"), Path(scratch, "build"), Path(scratch, "log")
        copy.mkdir()
        for entry in SOURCES:
            if (ROOT / entry).is_dir():
                shutil.copytree(ROOT / entry, copy / entry)
            else:
                shutil.copy(ROOT / entry, copy / entry)

        configure = ["cmake", "-S", str(copy), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release",
                     "-DETHORITHM_BUILD_TESTS=ON", "-DETHORITHM_BUILD_EXAMPLES=OFF"]
        if shutil.which("ninja"):
            configure += ["-G", "Ninja"]
        # An earlier build already has GoogleTest; without one, CMake downloads it.
        googletest = ROOT / "build" / "_deps" / "googletest-src"
        if googletest.is_dir():
            configure.append(f"-DFETCHCONTENT_SOURCE_DIR_GOOGLETEST={googletest}")

        print("building the unaltered copy", file=sys.stderr, flush=True)
        if run(configure, log) != 0 or build_and_test(build, args.jobs, log) != []:
            sys.exit("mutation_check: the unaltered sources do not build and pass\n" + tail(log))

        rows = []
        for number, (name, file, text, replacement) in enumerate(alterations, 1):
            print(f"[{number}/{len(alterations)}] {name}", file=sys.stderr, flush=True)
            path = copy / file
            original = path.read_bytes()
            path.write_bytes(original.replace(text.encode(), replacement.encode()))
            failed = build_and_test(build, args.jobs, log)
            if failed is None:
                sys.exit(f"mutation_check: the altered copy '{name}' does not compile\n" + tail(log))
            path.write_bytes(original)
            rows.append((name, file, "caught" if failed else "SURVIVED", failed[0] if failed else ""))

    print("| Alteration | File | Result | A test that failed |")
    print("|---|---|---|---|")
    for row in rows:
        print("| " + " | ".join(row) + " |")
    survived = sum(row[2] == "SURVIVED" for row in rows)
    print(f"\n{len(rows) - survived} of {len(rows)} caught, {survived} survived.")
    return 1 if survived else 0


if __name__ == "__main__":
    sys.exit(main())
