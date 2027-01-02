import contextlib
import dataclasses
import gc
import importlib.metadata
import io
import itertools
import math
import pathlib
import platform
import re
import signal
import subprocess
import sys
import textwrap
import threading
import time
import weakref

import numpy as np
import pytest

import ethorithm


def sphere(x):
    return float(np.sum(x * x))


def bowl(objective=sphere):
    return ethorithm.ContinuousProblem([-5.0, -5.0], [5.0, 5.0], objective)


def count(x):
    return float(x.sum())


def small_problem(algorithm, stops=12):
    """A small problem of the kind the algorithm solves."""
    kinds = {a["id"]: a["kind"] for a in ethorithm.algorithms()}
    return {
        "continuous": bowl,
        "graph": lambda: ethorithm.random_tour(stops, 1),
        "binary": lambda: ethorithm.BinaryProblem(12, count),
    }[kinds[algorithm]]()


def ready(algorithm, seed=1, **params):
    """An initialized optimizer on a small problem of the right kind."""
    optimizer = ethorithm.make(algorithm)
    optimizer.initialize(small_problem(algorithm), seed, **params)
    return optimizer


ALGORITHMS = [a["id"] for a in ethorithm.algorithms()]

# The READMEs show what this platform prints. Elsewhere, rounding in the last digit can send an ant another way.
README_PLATFORM = (sys.platform, platform.machine()) == ("linux", "x86_64")


def test_readme_example_matches_cpp():
    problem = ethorithm.random_tour(30, 7)
    ants = ethorithm.make("aco")
    ants.initialize(problem, seed=42)
    ants.step(100)
    exact = ethorithm.solve_exact(problem)
    if README_PLATFORM:
        assert ants.best_fitness == pytest.approx(45.0250, abs=1e-3)
    assert exact.length - 1e-9 <= ants.best_fitness < 1.2 * exact.length
    assert exact.length == pytest.approx(44.7519, abs=1e-3)
    assert exact.proven is True


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_every_algorithm_steps(algorithm):
    optimizer = ready(algorithm)
    optimizer.step(5)
    assert optimizer.iteration == 5
    assert math.isfinite(optimizer.best_fitness)


def test_wrong_cost_shape_is_value_error():
    with pytest.raises(ValueError, match="costs"):
        ethorithm.GraphProblem(np.zeros((3, 2)), np.ones((3, 4)))


def test_unknown_parameter_is_value_error():
    with pytest.raises(ValueError, match="ant_cuont"):
        ethorithm.make("aco").initialize(ethorithm.random_tour(5, 1), 1, ant_cuont=3)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_step_before_initialize_is_runtime_error(algorithm):
    optimizer = ethorithm.make(algorithm)
    assert optimizer.iteration == 0
    for use in (
        optimizer.step,
        lambda: optimizer.step(0),
        optimizer.population,
        lambda: optimizer.best_fitness,
        lambda: optimizer.best_position,
    ):
        with pytest.raises(RuntimeError, match="initialize"):
            use()


@pytest.mark.parametrize("algorithm", ["pso", "ga", "abc"])
def test_objective_exception_reaches_caller(algorithm):
    error = KeyError("boom")

    def explode(x):
        raise error

    optimizer = ethorithm.make(algorithm)
    with pytest.raises(KeyError) as caught:
        optimizer.initialize(bowl(explode), 1)
    assert caught.value is error
    assert "explode" in [entry.name for entry in caught.traceback]
    with pytest.raises(RuntimeError):
        optimizer.step()

    optimizer.initialize(bowl(), 1)
    optimizer.step()
    assert math.isfinite(optimizer.best_fitness)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_population_is_a_copy(algorithm):
    optimizer = ready(algorithm)
    optimizer.step()
    first = optimizer.population()
    arrays = [first["positions"], first["fitness"], *first["channels"].values()]
    for array in arrays:
        array.fill(-1234.5)
    first["roles"].fill("x")
    optimizer.best_position.fill(-1)
    again = optimizer.population()
    for array in [again["positions"], again["fitness"], *again["channels"].values()]:
        assert not np.any(array == -1234.5)
    assert set(again["roles"]) <= set(again["role_names"])
    assert not np.all(optimizer.best_position == -1)


def test_exact_respects_time_limit():
    problem = ethorithm.random_tour(150, 1)
    start = time.monotonic()
    result = ethorithm.solve_exact(problem, 0.5)
    assert time.monotonic() - start < 5
    assert sorted(result.tour) == list(range(150))


# ---- Package ----


def test_version_is_the_librarys():
    assert ethorithm.__version__ == importlib.metadata.version("ethorithm")
    cmake = pathlib.Path(__file__).parents[2] / "CMakeLists.txt"
    if cmake.exists():  # not when the tests run from a source package
        assert f"project(ethorithm VERSION {ethorithm.__version__} " in cmake.read_text(encoding="utf-8")


def test_licences_are_installed():
    package = importlib.metadata.distribution("ethorithm")
    assert package.metadata["License-Expression"] == "MIT AND BSD-3-Clause"
    assert package.metadata.get_all("License-File") == ["LICENSE", "LICENSE-pybind11.txt"]
    texts = {path.name: path.read_text(encoding="utf-8") for path in package.files if "licenses" in path.parts}
    assert set(texts) == {"LICENSE", "LICENSE-pybind11.txt"}
    assert "Fadi Labib" in texts["LICENSE"]
    assert "Wenzel Jakob" in texts["LICENSE-pybind11.txt"]
    # Libraries bundled into the wheel would bring licences of their own.
    compiled = [path.name for path in package.files if re.search(r"\.(so|pyd|dll|dylib)\b", path.name)]
    assert len(compiled) == 1 and compiled[0].startswith("_core.")

    original = pathlib.Path(__file__).parents[2] / "LICENSE"
    if original.exists():  # not when the tests run from a source package
        assert texts["LICENSE"] == original.read_text(encoding="utf-8")


def test_readme_example_prints_what_it_says():
    here = pathlib.Path(__file__)
    readmes = [here.parents[1] / "README.md"]
    if (here.parents[2] / "CMakeLists.txt").exists():  # not when the tests run from a source package
        readmes.append(here.parents[2] / "README.md")
    examples = []
    for readme in readmes:
        text = readme.read_text(encoding="utf-8")
        found = re.findall(r"```python\n(.*?)```\s+It prints:\s+```text\n(.*?)```", text, re.DOTALL)
        assert found, readme
        examples += found
    for code, expected in examples:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(code, {})
        printed = out.getvalue()
        if not README_PLATFORM:
            printed, expected = (re.sub(r"(ants|hive|swarm): [0-9.]+", r"\1: ?", text) for text in (printed, expected))
        assert printed == expected


def test_algorithms_and_schema():
    assert {a["id"]: (a["family"], a["kind"]) for a in ethorithm.algorithms()} == {
        "pso": ("swarm", "continuous"),
        "aco": ("ants", "graph"),
        "nearest_untangle": ("heuristic", "graph"),
        "mmas": ("ants", "graph"),
        "ga": ("evolutionary", "continuous"),
        "abc": ("swarm", "continuous"),
        "ga_binary": ("evolutionary", "binary"),
    }
    schema = {p["name"]: p for p in ethorithm.make("aco").schema()}
    assert schema["ant_count"]["type"] == "integer"
    assert isinstance(schema["ant_count"]["default"], int)
    assert schema["evaporation"]["type"] == "real"
    assert schema["evaporation"]["default"] == 0.5
    assert all(set(p) == {"name", "type", "min", "max", "default", "description"} for p in schema.values())


def test_mutation_rate_of_ga_binary_is_automatic_by_default():
    spec = next(p for p in ethorithm.make("ga_binary").schema() if p["name"] == "mutation_rate")
    assert (spec["min"], spec["max"], spec["default"]) == (-1, 1, -1)
    assert "automatic" in spec["description"]

    def bits(**params):
        optimizer = ready("ga_binary", **params)
        n = optimizer.population()["positions"].shape[1]
        optimizer.step(20)
        return n, optimizer.population()["positions"]

    n, automatic = bits()
    np.testing.assert_array_equal(automatic, bits(mutation_rate=1 / n)[1])
    np.testing.assert_array_equal(automatic, bits(mutation_rate=-1)[1])
    with pytest.raises(ValueError, match="mutation_rate"):
        bits(mutation_rate=-0.5)


def test_mutation_rate_of_ga_is_automatic_by_default():
    def bits(**params):
        optimizer = ready("ga", **params)
        optimizer.step(20)
        return optimizer.population()["channels"]["chromosome"]

    automatic = bits()
    np.testing.assert_array_equal(automatic, bits(mutation_rate=3 / automatic.shape[1]))
    np.testing.assert_array_equal(automatic, bits(mutation_rate=-1))
    with pytest.raises(ValueError, match="mutation_rate"):
        bits(mutation_rate=-0.5)


@pytest.mark.parametrize("gray", [True, False])
def test_bits_of_ga_are_a_gray_code_unless_told_otherwise(gray):
    spec = next(p for p in ethorithm.make("ga").schema() if p["name"] == "gray_code")
    assert (spec["min"], spec["max"], spec["default"]) == (0, 1, 1)
    optimizer = ready("ga", **({} if gray else {"gray_code": 0}))
    optimizer.step(5)
    population = optimizer.population()
    problem = small_problem("ga")
    dims = len(problem.lower)
    bits = population["channels"]["chromosome"].reshape(-1, dims, 16).astype(int)
    if gray:
        bits = np.bitwise_xor.accumulate(bits, axis=2)
    numbers = bits @ (2 ** np.arange(15, -1, -1))
    expected = problem.lower + (problem.upper - problem.lower) * numbers / (2**16 - 1)
    np.testing.assert_allclose(population["positions"], expected, rtol=1e-12, atol=1e-12)


def test_aco_gives_the_same_tours_in_every_unit():
    spec = next(p for p in ethorithm.make("aco").schema() if p["name"] == "initial_pheromone")
    assert (spec["min"], spec["max"], spec["default"]) == (0, 10, 0)
    assert "automatic" in spec["description"]
    points = np.array(ethorithm.random_tour(20, 1).points)
    kilometres, metres = ethorithm.make("aco"), ethorithm.make("aco")
    kilometres.initialize(ethorithm.GraphProblem(points), 1)
    metres.initialize(ethorithm.GraphProblem(1000 * points), 1)
    for _ in range(10):
        kilometres.step()
        metres.step()
        tours = [ants.population()["channels"]["tour"] for ants in (kilometres, metres)]
        np.testing.assert_array_equal(*tours)
    with pytest.raises(ValueError, match="initial_pheromone"):
        ready("aco", initial_pheromone=0.0001)


def test_make_checks_its_id():
    with pytest.raises(ValueError, match="nope"):
        ethorithm.make("nope")
    with pytest.raises(TypeError, match="id"):
        ethorithm.make(3)


# ---- Input arrays ----

NAN, INF = math.nan, math.inf
POINTS = [[0, 0], [3, 0], [3, 4], [0, 4]]
COSTS = [[0, 1, 2, 3], [4, 0, 5, 6], [7, 8, 0, 9], [10, 11, 12, 0]]  # depends on the direction


def layouts(rows):
    """The same numbers in every memory layout a caller might have."""
    base = np.array(rows, dtype=np.float64)
    padded = np.full((base.shape[0] * 2, base.shape[1] * 3), 99.0)
    padded[::2, ::3] = base
    readonly = base.copy()
    readonly.setflags(write=False)
    return {
        "list": rows,
        "strided": padded[::2, ::3],
        "reversed": base[::-1, ::-1].copy()[::-1, ::-1],
        "fortran": np.asfortranarray(base),
        "transposed": base.T.copy().T,
        "int64": base.astype(np.int64),
        "uint8": base.astype(np.uint8),
        "float32": base.astype(np.float32),
        "big_endian": base.astype(">f8"),
        "readonly": readonly,
    }


@pytest.mark.parametrize("layout", layouts(POINTS))
def test_every_array_layout_is_read_correctly(layout):
    problem = ethorithm.GraphProblem(layouts(POINTS)[layout], layouts(COSTS)[layout])
    np.testing.assert_array_equal(problem.points, POINTS)
    np.testing.assert_array_equal(problem.costs, COSTS)
    box = ethorithm.ContinuousProblem(layouts(POINTS)[layout][1], layouts(COSTS)[layout][3][:2], sphere)
    np.testing.assert_array_equal(box.lower, [3, 0])
    np.testing.assert_array_equal(box.upper, [10, 11])


def test_problems_are_copies():
    points = np.array(POINTS, dtype=float)
    problem = ethorithm.GraphProblem(points, name="square")
    points[:] = 7
    problem.points[:] = 7
    problem.costs[:] = 7
    np.testing.assert_array_equal(problem.points, POINTS)
    assert problem.costs[0, 2] == 5
    assert problem.name == "square"


@pytest.mark.parametrize(
    "points, error",
    [
        ([], ValueError),
        (5, ValueError),
        (np.zeros((4, 3)), ValueError),
        (np.zeros((2, 4)), ValueError),
        (np.zeros((4, 2, 1)), ValueError),
        (np.zeros((2, 2)), ValueError),
        ([[0, 0], [1, 1], [NAN, 0]], ValueError),
        ([[0, 0], [1, 1], [INF, 0]], ValueError),
        ([[0, 0], [1, 1], [2]], ValueError),
        (np.ma.masked_equal(POINTS, 3), ValueError),
        (np.zeros((20001, 2)), ValueError),
        ([[0, 0], [1, 1], [2, None]], TypeError),
        ([["0", "0"], ["1", "1"], ["2", "0"]], TypeError),
        (np.zeros((3, 2), dtype=complex), TypeError),
        (np.zeros((3, 2), dtype=bool), TypeError),
        (None, TypeError),
    ],
)
def test_bad_points(points, error):
    with pytest.raises(error, match="points"):
        ethorithm.GraphProblem(points)


def test_bad_costs():
    for bad in (np.ones(16), np.ones((4, 4, 1)), np.full((4, 4), NAN), np.full((4, 4), INF), np.full((4, 4), -1.0)):
        with pytest.raises(ValueError, match="costs"):
            ethorithm.GraphProblem(POINTS, bad)
    with pytest.raises(TypeError, match="costs"):
        ethorithm.GraphProblem(POINTS, "costs")


@pytest.mark.parametrize(
    "lower, upper, name, error",
    [
        ([0], [1, 1], "lower and upper", ValueError),
        ([1], [0], "lower", ValueError),
        ([], [1], "lower", ValueError),
        ([0], 1, "upper", ValueError),
        ([NAN], [1], "lower", ValueError),
        ([0], [INF], "upper", ValueError),
        ([[0]], [1], "lower", ValueError),
        (["a"], [1], "lower", TypeError),
    ],
)
def test_bad_bounds(lower, upper, name, error):
    with pytest.raises(error, match=name):
        ethorithm.ContinuousProblem(lower, upper, sphere)


def test_bad_objective_and_name():
    with pytest.raises(TypeError, match="objective"):
        ethorithm.ContinuousProblem([0], [1], 3)
    with pytest.raises(TypeError, match="name"):
        ethorithm.ContinuousProblem([0], [1], sphere, name=3)
    with pytest.raises(ValueError, match="name"):
        ethorithm.GraphProblem(POINTS, name="\ud800")


def test_random_tour_checks_its_arguments():
    for n in (-1, 0, 2, 20001, 2**40, 2**70):
        with pytest.raises(ValueError, match="^n"):
            ethorithm.random_tour(n, 1)
    with pytest.raises(TypeError, match="n must be an integer"):
        ethorithm.random_tour(5.0, 1)


def test_objects_without_init_do_not_crash():
    empty = ethorithm.GraphProblem.__new__(ethorithm.GraphProblem)
    empty_function = ethorithm.ContinuousProblem.__new__(ethorithm.ContinuousProblem)
    empty_choices = ethorithm.BinaryProblem.__new__(ethorithm.BinaryProblem)
    for use in (
        lambda: empty.points,
        lambda: ethorithm.solve_exact(empty),
        lambda: ethorithm.make("aco").initialize(empty, 1),
        lambda: ethorithm.make("pso").initialize(empty_function, 1),
        lambda: empty_choices.size,
        lambda: ethorithm.make("ga_binary").initialize(empty_choices, 1),
        lambda: ethorithm.Optimizer.__new__(ethorithm.Optimizer).step(),
    ):
        with pytest.raises(TypeError, match="__init__"):
            use()


# ---- Seeds, counts and parameters ----


def test_seeds():
    optimizer = ethorithm.make("pso")
    for seed in (0, 2**64 - 1, np.int64(3), np.uint64(2**64 - 1)):
        optimizer.initialize(bowl(), seed)
    for seed in (-1, 2**64, np.int64(-1)):
        with pytest.raises(ValueError, match="seed"):
            optimizer.initialize(bowl(), seed)
        with pytest.raises(ValueError, match="seed"):
            ethorithm.random_tour(5, seed)
    for seed in (1.0, "1", None):
        with pytest.raises(TypeError, match="seed"):
            optimizer.initialize(bowl(), seed)


def test_step_counts():
    optimizer = ready("aco")
    optimizer.step(0)
    assert optimizer.iteration == 0
    optimizer.step(n=np.int32(2))
    assert optimizer.iteration == 2
    with pytest.raises(ValueError, match="n must be"):
        optimizer.step(-1)
    with pytest.raises(TypeError, match="n must be"):
        optimizer.step(1.5)
    assert optimizer.iteration == 2


def test_parameter_types():
    # A whole number is an integer whatever its type, and True is 1, as elsewhere in Python.
    for size in (3, 3.0, np.int8(3), np.float32(3), np.array(3)):
        ready("ga", tournament_size=size)
    ready("aco", local_search=True)
    ready("aco", local_search=np.True_)
    ready("aco", alpha=1, beta=np.float32(2.5))
    for size in (3.5, NAN, INF, 99, -1, 10**400):
        with pytest.raises(ValueError, match="tournament_size"):
            ready("ga", tournament_size=size)
    for size in ("3", None, [3], np.array([3]), 3 + 0j, np.complex128(3), np.array("3"), np.str_("3")):
        with pytest.raises(TypeError, match="tournament_size"):
            ready("ga", tournament_size=size)
    with pytest.raises(ValueError, match="alpha"):
        ready("aco", alpha=NAN)


def test_wrong_kind_of_problem():
    with pytest.raises(TypeError, match="problem for 'aco' must be a GraphProblem, not ContinuousProblem"):
        ethorithm.make("aco").initialize(bowl(), 1)
    with pytest.raises(TypeError, match="problem for 'pso' must be a ContinuousProblem, not NoneType"):
        ethorithm.make("pso").initialize(None, 1)


def test_set_explain():
    optimizer = ready("pso")
    optimizer.set_explain(True)
    optimizer.step()
    assert "explain_social" in optimizer.population()["channels"]
    optimizer.set_explain(False)
    assert "explain_social" not in optimizer.population()["channels"]
    with pytest.raises(TypeError, match="on must be a bool"):
        optimizer.set_explain("no")


def test_sizes_that_need_far_too_much_memory():
    wide = ethorithm.ContinuousProblem(np.zeros(200_000), np.ones(200_000), sphere)
    for algorithm, params in (("pso", {"population_size": 1000}), ("ga", {"population_size": 1000}),
                              ("abc", {"food_sources": 500})):
        optimizer = ethorithm.make(algorithm)
        with pytest.raises(ValueError, match="dimensions: must be at most 100000000"):
            optimizer.initialize(wide, 1, **params)
        with pytest.raises(RuntimeError):
            optimizer.step()

    ants = ethorithm.make("aco")
    ants.initialize(ethorithm.random_tour(1500, 1), 1, ant_count=500)
    with pytest.raises(ValueError, match="explain recording"):
        ants.set_explain(True)
    assert "explain_choices" not in ants.population()["channels"]


def test_pso_refuses_bounds_so_wide_that_its_pulls_overflow():
    problem = ethorithm.ContinuousProblem([-8.9e307], [8.9e307], lambda x: abs(x[0]) / 1e300)
    swarm = ethorithm.make("pso")
    with pytest.raises(ValueError, match="dimension 0 is too wide"):
        swarm.initialize(problem, 1, cognitive=4, social=4, max_velocity_fraction=1)


@pytest.mark.skipif(sys.platform != "linux", reason="needs a memory limit")
def test_set_explain_out_of_memory():
    result = run_script("""
    import resource
    import ethorithm

    ants = ethorithm.make("aco")
    ants.initialize(ethorithm.random_tour(1500, 1), 1)  # recording takes 360 MB
    ants.step()
    with open("/proc/self/statm") as statm:
        used = int(statm.read().split()[0]) * resource.getpagesize()
    resource.setrlimit(resource.RLIMIT_AS, (used + 100 * 2**20, resource.RLIM_INFINITY))
    try:
        ants.set_explain(True)
    except MemoryError:
        ants.step()
        print(ants.iteration, sorted(ants.population()["channels"]))
    """)
    assert_quiet_success(result)
    assert result.stdout == "2 ['pheromone', 'tour']\n"


# ---- Runs ----


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_same_seed_same_run(algorithm):
    def run(*steps):
        optimizer = ready(algorithm, seed=5)
        for n in steps:
            optimizer.step(n)
        return optimizer.best_fitness, optimizer.best_position.tolist(), optimizer.population()["positions"].tolist()

    assert run(20) == run(*[1] * 20)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_rejected_arguments_leave_the_run_alone(algorithm):
    optimizer = ready(algorithm)
    optimizer.step(3)
    before = optimizer.best_fitness
    problem = small_problem(algorithm, stops=5)
    with pytest.raises(ValueError, match="seed"):
        optimizer.initialize(problem, -1)
    with pytest.raises(ValueError, match="nonsense"):
        optimizer.initialize(problem, 1, nonsense=1)
    del problem
    gc.collect()
    assert (optimizer.iteration, optimizer.best_fitness) == (3, before)
    optimizer.step()
    assert optimizer.iteration == 4


def test_failed_initialize_after_a_run():
    walker = ready("nearest_untangle")
    with pytest.raises(ValueError, match="symmetric"):
        walker.initialize(ethorithm.GraphProblem(POINTS, COSTS), 1)
    with pytest.raises(RuntimeError, match="initialize"):
        walker.step()
    walker.initialize(ethorithm.random_tour(5, 1), 1)
    walker.step()


# ---- Objectives ----


def test_objective_error_in_a_step():
    calls = 0

    def sometimes(x):
        nonlocal calls
        calls += 1
        if calls == 75:
            raise OSError(5, "sensor lost")
        return sphere(x)

    optimizer = ethorithm.make("pso")
    optimizer.initialize(bowl(sometimes), 1)
    with pytest.raises(OSError, match="sensor lost"):
        optimizer.step(10)
    assert optimizer.iteration == 1  # 30 calls at the start, 30 in step 1, then the error
    optimizer.step()
    assert optimizer.iteration == 2


@pytest.mark.parametrize("result", [None, "1.0", [1.0], np.array([1.0]), 1j, np.complex128(1), np.array("1")])
def test_objective_must_return_a_number(result):
    with pytest.raises(TypeError, match="objective's result must be a number"):
        ethorithm.make("pso").initialize(bowl(lambda x: result), 1)


@pytest.mark.parametrize("result", [1, True, 2.5, np.float32(2.5), np.int64(3), np.array(2.5)])
def test_objective_may_return_any_number(result):
    optimizer = ethorithm.make("pso")
    optimizer.initialize(bowl(lambda x: result), 1)
    assert optimizer.best_fitness == float(result)


@pytest.mark.parametrize("algorithm", ["pso", "ga", "abc"])
def test_nan_never_wins(algorithm):
    optimizer = ethorithm.make(algorithm)
    optimizer.initialize(bowl(lambda x: NAN if x[0] < 0 else sphere(x)), 1)
    optimizer.step(20)
    assert math.isfinite(optimizer.best_fitness)
    assert optimizer.best_position[0] >= 0


def test_objective_gets_its_own_copy():
    def meddle(x):
        assert x.shape == (2,) and x.dtype == np.float64
        value = sphere(x)
        x[:] = 1e9
        return value

    optimizer = ethorithm.make("pso")
    optimizer.initialize(bowl(meddle), 1)
    optimizer.step()
    reference = ready("pso")
    reference.step()
    np.testing.assert_array_equal(optimizer.population()["positions"], reference.population()["positions"])


@pytest.mark.parametrize("during", ["initialize", "step"])
@pytest.mark.parametrize("action", ["step", "initialize", "population", "best_fitness", "set_explain"])
def test_objective_cannot_use_its_own_optimizer(during, action):
    optimizer = ethorithm.make("pso")
    actions = {
        "step": lambda: optimizer.step(),
        "initialize": lambda: optimizer.initialize(bowl(), 1),
        "population": lambda: optimizer.population(),
        "best_fitness": lambda: optimizer.best_fitness,
        "set_explain": lambda: optimizer.set_explain(True),
    }
    active = False

    def recursive(x):
        if active:
            actions[action]()
        return sphere(x)

    problem = bowl(recursive)
    optimizer.initialize(problem, 1)
    active = True
    with pytest.raises(RuntimeError, match="in use"):
        if during == "step":
            optimizer.step()
        else:
            optimizer.initialize(problem, 1)
    active = False
    optimizer.initialize(problem, 1)
    optimizer.step()


# ---- Yes/no problems ----


def test_score_arithmetic_does_not_wrap():
    def score(x):
        assert x.shape == (2,) and x.dtype == np.float64
        return x[0] - x[1]

    optimizer = ethorithm.make("ga_binary")
    optimizer.initialize(ethorithm.BinaryProblem(2, score), 1)
    optimizer.step(20)
    assert optimizer.best_fitness == -1
    np.testing.assert_array_equal(optimizer.best_position, [0, 1])
    assert score(optimizer.best_position) == optimizer.best_fitness


def test_one_gene_per_choice():
    optimizer = ready("ga_binary")
    optimizer.step(3)
    snapshot = optimizer.population()
    assert snapshot["positions"].shape == (40, 12)
    assert {name: channel.shape for name, channel in snapshot["channels"].items()} == {
        "chromosome": (40, 12),
        "parents": (40, 2),
        "crossover_point": (40, 1),
        "mutated_bits": (40, 12),
    }
    np.testing.assert_array_equal(snapshot["positions"], snapshot["channels"]["chromosome"])


def test_binary_problem_checks_its_arguments():
    for n in (-1, 0, 10001, 2**32 + 1):
        with pytest.raises(ValueError, match="size|n must be"):
            ethorithm.BinaryProblem(n, sphere)
    with pytest.raises(TypeError, match="n must be an integer"):
        ethorithm.BinaryProblem(2.0, sphere)
    with pytest.raises(TypeError, match="score must be callable"):
        ethorithm.BinaryProblem(2, 3)
    with pytest.raises(TypeError, match="problem for 'ga_binary' must be a BinaryProblem, not ContinuousProblem"):
        ethorithm.make("ga_binary").initialize(bowl(), 1)


def test_binary_problem_name_and_size():
    problem = ethorithm.BinaryProblem(np.int64(10000), count)
    assert (problem.name, problem.size) == ("choices", 10000)
    assert ethorithm.BinaryProblem(1, count, name="van").name == "van"
    with pytest.raises(AttributeError):
        problem.size = 3


def test_score_exception_reaches_caller():
    error = KeyError("boom")

    def explode(x):
        raise error

    optimizer = ethorithm.make("ga_binary")
    with pytest.raises(KeyError) as caught:
        optimizer.initialize(ethorithm.BinaryProblem(12, explode), 1)
    assert caught.value is error
    assert "explode" in [entry.name for entry in caught.traceback]
    with pytest.raises(RuntimeError):
        optimizer.step()

    optimizer.initialize(ethorithm.BinaryProblem(12, count), 1)
    optimizer.step()
    assert math.isfinite(optimizer.best_fitness)


def test_score_error_in_a_step():
    calls = 0

    def sometimes(x):
        nonlocal calls
        calls += 1
        if calls == 100:
            raise OSError(5, "sensor lost")
        return count(x)

    optimizer = ethorithm.make("ga_binary")
    optimizer.initialize(ethorithm.BinaryProblem(12, sometimes), 1)
    with pytest.raises(OSError, match="sensor lost"):
        optimizer.step(10)
    assert optimizer.iteration == 1  # 40 calls at the start, 39 in step 1; call 100 is in step 2
    optimizer.step()
    assert optimizer.iteration == 2


@pytest.mark.parametrize("result", [None, "1.0", [1.0], np.array([1.0]), 1j, np.complex128(1), np.array("1")])
def test_score_must_return_a_number(result):
    with pytest.raises(TypeError, match="score's result must be a number"):
        ethorithm.make("ga_binary").initialize(ethorithm.BinaryProblem(2, lambda x: result), 1)


def test_nan_score_never_wins():
    optimizer = ethorithm.make("ga_binary")
    optimizer.initialize(ethorithm.BinaryProblem(12, lambda x: NAN if x[0] == 0 else count(x)), 1)
    optimizer.step(20)
    assert math.isfinite(optimizer.best_fitness)
    assert optimizer.best_position[0] == 1


def test_score_gets_its_own_copy():
    def meddle(x):
        value = count(x)
        x[:] = 1e9
        return value

    optimizer = ethorithm.make("ga_binary")
    optimizer.initialize(ethorithm.BinaryProblem(12, meddle), 1)
    optimizer.step()
    reference = ready("ga_binary")
    reference.step()
    np.testing.assert_array_equal(optimizer.population()["positions"], reference.population()["positions"])


def test_binary_optimizer_keeps_its_problem_alive():
    score = Counted()
    released = weakref.ref(score)
    optimizer = ethorithm.make("ga_binary")
    optimizer.initialize(ethorithm.BinaryProblem(2, score), 1)
    del score
    gc.collect()
    with pytest.raises(ValueError, match="nonsense"):
        optimizer.initialize(ethorithm.BinaryProblem(2, count), 1, nonsense=1)
    gc.collect()
    assert released() is not None
    optimizer.step(3)
    optimizer.initialize(ethorithm.BinaryProblem(2, count), 1)  # the next problem replaces it
    gc.collect()
    assert released() is None


def test_cycle_through_the_score_is_collected():
    score = Counted()
    score.optimizer = ethorithm.make("ga_binary")
    score.optimizer.initialize(ethorithm.BinaryProblem(2, score), 1)
    released = weakref.ref(score)
    del score
    gc.collect()
    assert released() is None


# ---- Lifetimes ----


class Counted:
    """An objective whose release can be observed."""

    def __call__(self, x):
        return sphere(x)


def test_optimizer_keeps_its_problem_alive():
    objective = Counted()
    released = weakref.ref(objective)
    optimizer = ethorithm.make("pso")
    optimizer.initialize(bowl(objective), 1)
    del objective
    gc.collect()
    assert released() is not None
    optimizer.step(3)
    optimizer.initialize(bowl(), 1)  # the next problem replaces it
    gc.collect()
    assert released() is None

    ants = ethorithm.make("aco")
    ants.initialize(ethorithm.random_tour(10, 1), 1)
    gc.collect()
    ants.step(3)


def test_cycle_through_the_objective_is_collected():
    objective = Counted()
    objective.optimizer = ethorithm.make("pso")
    objective.optimizer.initialize(bowl(objective), 1)
    released = weakref.ref(objective)
    del objective
    gc.collect()
    assert released() is None


# ---- The van ----

# Twelve parcels, their values, and what the van carries: the constants of tests/support/van.hpp.
VAN = ([12, 7, 11, 8, 9, 6, 14, 3, 10, 5, 13, 4], [24, 13, 23, 15, 16, 11, 28, 5, 19, 9, 27, 7], 50)
VAN_BEST = [1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0]


def test_van():
    exact = ethorithm.solve_knapsack(*VAN)
    assert (exact.value, exact.weight, exact.proven) == (102, 50, True)
    np.testing.assert_array_equal(exact.picks, VAN_BEST)
    for overweight, seed in (("worthless", 1), ("penalty", 4)):
        optimizer = ethorithm.make("ga_binary")
        optimizer.initialize(ethorithm.knapsack_problem(*VAN, overweight=overweight), seed)
        optimizer.step(100)
        assert optimizer.best_fitness == -102
        np.testing.assert_array_equal(optimizer.best_position, exact.picks)


def test_van_problem_and_load_types():
    problem = ethorithm.knapsack_problem(*VAN)
    assert isinstance(problem, ethorithm.BinaryProblem)
    assert (problem.name, problem.size) == ("knapsack", 12)
    exact = ethorithm.solve_knapsack(*VAN)
    assert isinstance(exact, ethorithm.ExactLoad)
    assert [field.name for field in dataclasses.fields(exact)] == ["picks", "value", "weight", "proven"]
    assert exact.picks.dtype == np.float64
    assert (type(exact.value), type(exact.weight), type(exact.proven)) == (float, int, bool)
    with pytest.raises(dataclasses.FrozenInstanceError):
        exact.value = 0
    assert exact == exact and exact != ethorithm.solve_knapsack(*VAN)


def test_van_wants_whole_numbers():
    ethorithm.knapsack_problem([1.0, 2.0], [1, 2], 2.0)  # whole floats are fine, as for parameters
    for make in (ethorithm.knapsack_problem, ethorithm.solve_knapsack):
        with pytest.raises(ValueError, match="weights must be whole numbers.*smaller unit"):
            make([1.5, 2], [1, 2], 3)
        with pytest.raises(ValueError, match="limit must be a whole number.*smaller unit"):
            make([1, 2], [1, 2], 2.5)


@pytest.mark.parametrize(
    "arguments, field",
    [
        (([-1, 2], [1, 2], 3), "weights"),
        (([1e300, 2], [1, 2], 3), "weights"),
        (([1, 2], [-1, 2], 3), "values"),
        (([1, 2], [1], 3), "values"),
        (([1, 2], [1, 2], -1), "limit"),
        (([1, 2], [1, 2], NAN), "limit"),
        (([1, 2], [1, 2], INF), "limit"),
        (([1, 2], [1, 2], -INF), "limit"),
        (([1, 2], [1, 2], 1e300), "limit"),
        (([1, 2], [1, 2], -1e300), "limit"),
    ],
)
def test_van_checks_its_arguments(arguments, field):
    for make in (ethorithm.knapsack_problem, ethorithm.solve_knapsack):
        with pytest.raises(ValueError, match=f"^{field} "):
            make(*arguments)


def test_van_overweight_rule_and_penalty():
    ethorithm.knapsack_problem(*VAN, overweight="penalty", penalty=100)
    with pytest.raises(ValueError, match="overweight must be 'worthless' or 'penalty', not 'heavy'"):
        ethorithm.knapsack_problem(*VAN, overweight="heavy")
    with pytest.raises(ValueError, match="penalty is only used with overweight='penalty'"):
        ethorithm.knapsack_problem(*VAN, penalty=5)
    with pytest.raises(ValueError, match="^penalty "):
        ethorithm.knapsack_problem(*VAN, overweight="penalty", penalty=0)
    with pytest.raises(TypeError, match="^penalty "):
        ethorithm.knapsack_problem(*VAN, overweight="penalty", penalty="5")


def test_exact_van_takes_at_most_64_parcels():
    with pytest.raises(ValueError, match="^weights .*64"):
        ethorithm.solve_knapsack([1] * 65, [1] * 65, 3)


def test_exact_van_refuses_too_heavy_a_load():
    assert ethorithm.solve_knapsack([1], [1], 500001).weight == 1  # only the smaller of the two counts
    with pytest.raises(ValueError, match="^limit and the total weight are both above 500000"):
        ethorithm.solve_knapsack([500001], [1], 500001)


def test_one_optimizer_takes_the_van_and_a_python_score():
    # Whether step() may release the lock must follow the problem of the run.
    optimizer = ethorithm.make("ga_binary")
    for problem in (ethorithm.knapsack_problem(*VAN), ethorithm.BinaryProblem(12, count)) * 2:
        optimizer.initialize(problem, 1)
        optimizer.step(3)
        assert optimizer.iteration == 3


def refused_while_stepping(optimizer, steps):
    """Step in a thread, and count the calls another thread got in meanwhile: none, if step() keeps the lock."""
    return refused_during(optimizer, lambda: optimizer.step(steps))


def refused_during(optimizer, work):
    """Do the work in a thread, and count the calls that find the optimizer in use meanwhile."""
    worker = threading.Thread(target=work)
    refused = 0
    worker.start()
    while worker.is_alive():
        try:
            optimizer.iteration
        except RuntimeError as error:
            assert "in use" in str(error)
            refused += 1
        time.sleep(0.001)
    worker.join()
    return refused


def test_rejected_van_leaves_a_python_score_with_the_lock():
    # A rejected parameter leaves the earlier run usable. Its score is Python code, so step() must go on keeping the
    # lock; without it, the interpreter would crash.
    calls = 0

    def counted(x):
        nonlocal calls
        calls += 1
        return count(x)

    optimizer = ethorithm.make("ga_binary")
    optimizer.initialize(ethorithm.BinaryProblem(12, counted), 1)
    with pytest.raises(ValueError, match="nonsense"):
        optimizer.initialize(ethorithm.knapsack_problem(*VAN), 1, nonsense=1)
    before = calls
    optimizer.step(3)
    assert optimizer.iteration == 3
    assert calls > before


def test_rejected_python_score_leaves_the_van_without_the_lock():
    optimizer = ethorithm.make("ga_binary")
    optimizer.initialize(ethorithm.knapsack_problem(*VAN), 1, population_size=1000)
    with pytest.raises(ValueError, match="nonsense"):
        optimizer.initialize(ethorithm.BinaryProblem(12, count), 1, nonsense=1)
    assert refused_while_stepping(optimizer, 2000) > 0
    assert optimizer.iteration == 2000


def test_van_after_a_score_that_raised_in_initialize():
    def explode(x):
        raise KeyError("boom")

    optimizer = ethorithm.make("ga_binary")
    with pytest.raises(KeyError):
        optimizer.initialize(ethorithm.BinaryProblem(12, explode), 1)
    with pytest.raises(RuntimeError, match="initialize"):
        optimizer.step()
    optimizer.initialize(ethorithm.knapsack_problem(*VAN), 1, population_size=1000)
    assert refused_while_stepping(optimizer, 2000) > 0
    assert optimizer.iteration == 2000


# ---- Stations ----

HOMES = [[0, 0], [3, 4], [6, 8]]


def test_placement_trips():
    one = ethorithm.placement_trips(HOMES, [0, 0])
    assert (one.average, one.longest) == (5, 10)
    two = ethorithm.placement_trips(HOMES, [0, 0, 6, 8])
    assert isinstance(two, ethorithm.PlacementTrips)
    assert [field.name for field in dataclasses.fields(two)] == ["nearest", "km", "average", "longest"]
    assert (two.nearest.dtype, two.km.dtype) == (np.int64, np.float64)
    np.testing.assert_array_equal(two.nearest, [0, 0, 1])  # home 1 is 5 km from both
    np.testing.assert_array_equal(two.km, [0, 5, 0])
    assert (type(two.average), type(two.longest)) == (float, float)
    assert (two.average, two.longest) == (pytest.approx(5 / 3), 5)
    with pytest.raises(dataclasses.FrozenInstanceError):
        two.average = 0


def test_placement_trips_compare_by_value():
    trips = ethorithm.placement_trips(HOMES, [0, 0, 6, 8])
    assert trips == ethorithm.placement_trips(HOMES, [0, 0, 6, 8])
    assert trips != ethorithm.placement_trips(HOMES, [6, 8, 0, 0])  # the same trips, but to stations in another order
    assert trips != ethorithm.placement_trips(HOMES, [0, 0])
    assert trips != 3


def test_placement_problem():
    problem = ethorithm.placement_problem(HOMES, 2)
    assert isinstance(problem, ethorithm.ContinuousProblem)
    assert problem.name == "placement"
    np.testing.assert_array_equal(problem.lower, [0, 0, 0, 0])
    np.testing.assert_array_equal(problem.upper, [6, 8, 6, 8])


@pytest.mark.parametrize("algorithm", ["abc", "pso", "ga"])
def test_placement_run(algorithm):
    homes = ethorithm.make_town(300, 5, 4.0, 1)
    optimizer = ethorithm.make(algorithm)
    optimizer.initialize(ethorithm.placement_problem(homes, 3), seed=1)
    start = optimizer.best_fitness
    optimizer.step(100)
    assert optimizer.best_fitness < start
    assert optimizer.best_position.shape == (6,)
    assert optimizer.best_fitness == ethorithm.placement_trips(homes, optimizer.best_position).average


def test_make_town():
    town = ethorithm.make_town(300, 5, 4.0, 1)
    assert (town.shape, town.dtype) == ((300, 2), np.float64)
    assert town.min() >= 0 and town.max() <= 4
    np.testing.assert_array_equal(town, ethorithm.make_town(300, 5, 4, seed=1))
    assert (town != ethorithm.make_town(300, 5, 4.0, 2)).any()


def test_kmeans_placement():
    layout = ethorithm.kmeans_placement([[0, 0], [0, 2], [10, 0], [10, 2]], 2, 1)
    assert layout.dtype == np.float64
    np.testing.assert_array_equal(layout, [0, 1, 10, 1])
    np.testing.assert_array_equal(ethorithm.kmeans_placement(HOMES, 1, 1, starts=1), [3, 4])


def test_placement_checks_its_arguments():
    takes_homes = (
        lambda homes: ethorithm.placement_problem(homes, 1),
        lambda homes: ethorithm.placement_trips(homes, [0, 0]),
        lambda homes: ethorithm.kmeans_placement(homes, 1, 1),
    )
    for call in takes_homes:
        for homes in ([1, 2], [[1, 2, 3]], np.zeros((2, 2, 2))):
            with pytest.raises(ValueError, match=r"^homes must have shape \(n, 2\), not"):
                call(homes)
        for homes in (np.zeros((0, 2)), [[NAN, 0]], [[2e6, 0]]):
            with pytest.raises(ValueError, match="^homes must"):
                call(homes)
        with pytest.raises(TypeError, match="^homes must hold real numbers"):
            call([["1", "2"]])
    for call in (
        lambda stations: ethorithm.placement_problem(HOMES, stations),
        lambda stations: ethorithm.kmeans_placement(HOMES, stations, 1),
    ):
        with pytest.raises(TypeError, match="^stations must be a number, not str"):
            call("3")
        for stations in (0, -1, 101, 2.5, NAN, INF, 1e300):
            with pytest.raises(ValueError, match="^stations must"):
                call(stations)
        call(2.0)  # whole floats are fine, as for parameters
    for layout in ([1], [[0, 0]], [], [NAN, 0], [1] * 202, [1e200, 0]):
        with pytest.raises(ValueError, match="^layout must"):
            ethorithm.placement_trips(HOMES, layout)
    for starts in (0, -1, 1.5, 10_001, 10**18):
        with pytest.raises(ValueError, match="^starts must"):
            ethorithm.kmeans_placement(HOMES, 1, 1, starts=starts)
    for arguments, field in (
        ((0, 1, 4), "homes"),
        ((1e300, 1, 4), "homes"),
        ((10, 11, 4), "clusters"),
        ((10, 1.5, 4), "clusters"),
        ((10, 1, 0), "size"),
        ((10, 1, 0.00099), "size"),
        ((10, 1, NAN), "size"),
    ):
        with pytest.raises(ValueError, match=f"^{field} must"):
            ethorithm.make_town(*arguments, seed=1)


def test_one_optimizer_takes_a_town_and_a_python_objective():
    # Whether step() may release the lock must follow the problem of the run.
    optimizer = ethorithm.make("abc")
    for problem in (ethorithm.placement_problem(HOMES, 2), bowl()) * 2:
        optimizer.initialize(problem, 1)
        optimizer.step(3)
        assert optimizer.iteration == 3


def test_rejected_town_leaves_a_python_objective_with_the_lock():
    calls = 0

    def counted(x):
        nonlocal calls
        calls += 1
        return sphere(x)

    optimizer = ethorithm.make("abc")
    optimizer.initialize(bowl(counted), 1)
    with pytest.raises(ValueError, match="nonsense"):
        optimizer.initialize(ethorithm.placement_problem(HOMES, 2), 1, nonsense=1)
    before = calls
    optimizer.step(3)
    assert optimizer.iteration == 3
    assert calls > before


def test_a_town_outlives_its_problem_object():
    optimizer = ethorithm.make("abc")
    optimizer.initialize(ethorithm.placement_problem(ethorithm.make_town(300, 5, 4.0, 1), 3), 1)
    gc.collect()
    optimizer.step(10)
    assert optimizer.iteration == 10


# ---- Signal search ----


def flat_terrain(cells=16):
    return ethorithm.Terrain(4.0, cells, np.full((cells + 1, cells + 1), 100.0))


def test_make_terrain():
    terrain = ethorithm.make_terrain(1)
    assert isinstance(terrain, ethorithm.Terrain)
    assert [field.name for field in dataclasses.fields(terrain)] == ["size_km", "cells", "heights_m"]
    assert (terrain.size_km, terrain.cells) == (4.0, 128)
    assert (type(terrain.size_km), type(terrain.cells)) == (float, int)
    assert (terrain.heights_m.shape, terrain.heights_m.dtype) == ((129, 129), np.float64)
    # The heights the C++ tests pin, [row, column]: the same terrain on every platform.
    for seed, row, column, metres in (
        (1, 0, 128, 20.915352496798846),
        (1, 48, 40, 207.34837382287634),
        (1, 128, 128, 12.13322707132318),
        (2, 20, 96, 19.586731644889554),
    ):
        assert ethorithm.make_terrain(seed).heights_m[row, column] == metres
    assert terrain == ethorithm.make_terrain(1, size_km=4, ridges=3.0, cells=128)
    assert terrain != ethorithm.make_terrain(2)
    assert terrain != 3
    assert ethorithm.make_terrain(1, ridges=0).heights_m.max() <= 30 < 200 < terrain.heights_m.max()
    with pytest.raises(dataclasses.FrozenInstanceError):
        terrain.cells = 3


def test_terrain_height():
    terrain = flat_terrain()
    terrain.heights_m[2, 1:3] = 10, 20  # y = 0.5 km, x = 0.25 and 0.5 km
    assert ethorithm.terrain_height(terrain, 0.25, 0.5) == pytest.approx(10)
    assert ethorithm.terrain_height(terrain, 0.375, 0.5) == pytest.approx(15)
    assert ethorithm.terrain_height(terrain, 4, 4) == 100


def test_signal_loss():
    flat = flat_terrain()
    assert ethorithm.signal_loss_db(flat, 1, 1, 1, 1) == 0
    assert ethorithm.signal_loss_db(flat, 1, 1, 1.6, 1.8) == pytest.approx(60)
    wall = flat_terrain()
    wall.heights_m[:, 8] = 300  # at x = 2 km
    open_ground = ethorithm.signal_loss_db(flat, 1, 2, 3, 2)
    behind = ethorithm.signal_loss_db(wall, 1, 2, 3, 2)
    assert open_ground + 1 < behind < open_ground + 40
    assert ethorithm.signal_loss_db(wall, 3, 2, 1, 2) == behind
    assert ethorithm.signal_loss_db(wall, 1, 1, 1, 3) == ethorithm.signal_loss_db(flat, 1, 1, 1, 3)


def test_signal_field():
    terrain = ethorithm.make_terrain(1)
    field = ethorithm.signal_field(terrain, 3.0, 1.0, 41)
    assert (field.shape, field.dtype) == ((41, 41), np.float64)
    assert np.unravel_index(field.argmin(), field.shape) == (10, 30)  # row y = 1 km, column x = 3 km
    for row, column in ((0, 0), (40, 7), (12, 40)):
        loss = ethorithm.signal_loss_db(terrain, 3.0, 1.0, column / 10, row / 10)
        assert field[row, column] == pytest.approx(loss, abs=1e-9)


def test_loss_is_lowest_at_the_phone():
    rng = np.random.default_rng(1)
    for seed in range(20):
        terrain = ethorithm.make_terrain(seed, ridges=seed % 13, cells=64)
        phone = rng.uniform(0, 4, 2)
        assert ethorithm.signal_loss_db(terrain, *phone, *phone) == 0
        assert ethorithm.signal_field(terrain, *phone, 30).min() > 0
        assert min(ethorithm.random_search(ethorithm.signal_search_problem(terrain, *phone), 300, seed).values) > 0


def test_signal_search_problem():
    problem = ethorithm.signal_search_problem(ethorithm.make_terrain(1, 2.5), 0.5, 2.5)
    assert isinstance(problem, ethorithm.ContinuousProblem)
    assert problem.name == "signal_search"
    np.testing.assert_array_equal(problem.lower, [0, 0])
    np.testing.assert_array_equal(problem.upper, [2.5, 2.5])


def test_the_swarm_finds_the_phone():
    terrain = ethorithm.make_terrain(1)
    swarm = ethorithm.make("pso")
    swarm.initialize(ethorithm.signal_search_problem(terrain, 3.1, 2.7), seed=1)
    swarm.step(20)
    # The C++ tests pin the same numbers.
    assert swarm.best_fitness == pytest.approx(18.564191185932351, abs=1e-6)
    np.testing.assert_allclose(swarm.best_position, [3.1051165668032192, 2.7067579196426332], atol=1e-6)
    assert swarm.best_fitness == ethorithm.signal_loss_db(terrain, 3.1, 2.7, *swarm.best_position)
    swarm.step(80)
    assert math.dist(swarm.best_position, (3.1, 2.7)) <= 0.025


@pytest.mark.parametrize("phone", [(0, 2), (4, 1), (0, 0), (4, 0), (0, 4), (4, 4)])
def test_phone_on_the_edge(phone):
    terrain = ethorithm.make_terrain(6)
    assert ethorithm.signal_loss_db(terrain, *phone, *phone) == 0
    swarm = ethorithm.make("pso")
    swarm.initialize(ethorithm.signal_search_problem(terrain, *phone), 1)
    swarm.step(5)
    assert math.isfinite(swarm.best_fitness)


def test_a_terrain_outlives_its_python_object():
    terrain = ethorithm.make_terrain(1)
    problem = ethorithm.signal_search_problem(terrain, 3.1, 2.7)
    before = ethorithm.lane_sweep(problem, 5, 5)
    terrain.heights_m.fill(0)
    del terrain
    gc.collect()
    assert ethorithm.lane_sweep(problem, 5, 5) == before


def test_signal_search_checks_its_arguments():
    for arguments, field in (
        ({"size_km": 0.09}, "size_km"),
        ({"size_km": NAN}, "size_km"),
        ({"size_km": INF}, "size_km"),
        ({"size_km": 1.1e6}, "size_km"),
        ({"ridges": 13}, "ridges"),
        ({"ridges": 1.5}, "ridges"),
        ({"ridges": -1}, "ridges"),
        ({"cells": 15}, "cells"),
        ({"cells": 513}, "cells"),
        ({"cells": 1e300}, "cells"),
    ):
        with pytest.raises(ValueError, match=f"^{field} must"):
            ethorithm.make_terrain(1, **arguments)
    with pytest.raises(TypeError, match="^ridges must be a number, not str"):
        ethorithm.make_terrain(1, ridges="3")
    with pytest.raises(ValueError, match="^seed must"):
        ethorithm.make_terrain(-1)

    terrain = flat_terrain()
    takes_terrain = (
        lambda terrain: ethorithm.terrain_height(terrain, 1, 1),
        lambda terrain: ethorithm.signal_loss_db(terrain, 1, 1, 2, 2),
        lambda terrain: ethorithm.signal_field(terrain, 1, 1, 5),
        lambda terrain: ethorithm.signal_search_problem(terrain, 1, 1),
    )
    for call in takes_terrain:
        with pytest.raises(TypeError, match="^terrain must be a Terrain, not ndarray"):
            call(terrain.heights_m)
        for changes in (
            {"size_km": 0},
            {"size_km": NAN},
            {"cells": 15},
            {"cells": 17},
            {"cells": 1e300},
            {"cells": 16.5},
            {"heights_m": terrain.heights_m.ravel()},
            {"heights_m": terrain.heights_m[:, :16]},
            {"heights_m": terrain.heights_m * NAN},
            {"heights_m": terrain.heights_m * 1e4},
        ):
            with pytest.raises(ValueError, match="^terrain"):
                call(dataclasses.replace(terrain, **changes))
    for bad in (-0.001, 4.001, NAN, INF):
        for call, field in (
            (lambda: ethorithm.signal_search_problem(terrain, bad, 1), "phone_x"),
            (lambda: ethorithm.signal_search_problem(terrain, 1, bad), "phone_y"),
            (lambda: ethorithm.signal_field(terrain, bad, 1, 5), "phone_x"),
            (lambda: ethorithm.signal_field(terrain, 1, bad, 5), "phone_y"),
            (lambda: ethorithm.signal_loss_db(terrain, bad, 1, 1, 1), "phone_x"),
            (lambda: ethorithm.signal_loss_db(terrain, 1, bad, 1, 1), "phone_y"),
            (lambda: ethorithm.signal_loss_db(terrain, 1, 1, bad, 1), "x"),
            (lambda: ethorithm.signal_loss_db(terrain, 1, 1, 1, bad), "y"),
            (lambda: ethorithm.terrain_height(terrain, bad, 1), "x_km"),
            (lambda: ethorithm.terrain_height(terrain, 1, bad), "y_km"),
        ):
            with pytest.raises(ValueError, match=f"^{field} must"):
                call()
    for n in (0, 1, 1025, 2.5):
        with pytest.raises(ValueError, match="^n must"):
            ethorithm.signal_field(terrain, 1, 1, n)


# ---- Simple searches ----


def test_lane_sweep():
    problem = ethorithm.ContinuousProblem([0, 10], [6, 14], lambda x: abs(x[0] - 5) + x[1])
    trace = ethorithm.lane_sweep(problem, 2, 3)
    assert isinstance(trace, ethorithm.SearchTrace)
    assert [field.name for field in dataclasses.fields(trace)] == ["points", "values", "best_values", "best_index"]
    np.testing.assert_array_equal(trace.points, [[1, 11], [3, 11], [5, 11], [5, 13], [3, 13], [1, 13]])
    np.testing.assert_array_equal(trace.values, [15, 13, 11, 13, 15, 17])
    np.testing.assert_array_equal(trace.best_values, [15, 13, 11, 11, 11, 11])
    np.testing.assert_array_equal(trace.best_index, [0, 1, 2, 2, 2, 2])
    assert (trace.points.dtype, trace.best_index.dtype) == (np.float64, np.int64)
    np.testing.assert_array_equal(ethorithm.lane_sweep(problem, 1, 2).points, [[1.5, 12], [4.5, 12]])
    np.testing.assert_array_equal(ethorithm.lane_sweep(problem, 2, 1).points, [[3, 11], [3, 13]])
    assert trace == ethorithm.lane_sweep(problem, 2.0, 3)
    assert trace != ethorithm.lane_sweep(problem, 3, 2)
    assert trace != 3


def test_random_search():
    problem = ethorithm.signal_search_problem(ethorithm.make_terrain(1), 3.1, 2.7)
    trace = ethorithm.random_search(problem, 500, seed=5)
    assert trace.points.shape == (500, 2)
    assert trace.points.min() >= 0 and trace.points.max() <= 4
    np.testing.assert_array_equal(trace.best_values, np.minimum.accumulate(trace.values))
    np.testing.assert_array_equal(trace.values[trace.best_index], trace.best_values)
    assert trace == ethorithm.random_search(problem, 500, 5)
    assert trace != ethorithm.random_search(problem, 500, 6)


def test_simple_searches_with_nan():
    problem = ethorithm.ContinuousProblem([0, 0], [1, 1], lambda x: NAN)
    trace = ethorithm.random_search(problem, 3, 1)
    assert np.isnan(trace.values).all()
    np.testing.assert_array_equal(trace.best_values, [INF] * 3)
    assert trace == ethorithm.random_search(problem, 3, 1)


def test_simple_searches_check_their_arguments():
    for dims in (1, 3):
        problem = ethorithm.ContinuousProblem([0] * dims, [1] * dims, sphere)
        with pytest.raises(ValueError, match="^problem must have 2 dimensions"):
            ethorithm.lane_sweep(problem, 2, 2)
        with pytest.raises(ValueError, match="^problem must have 2 dimensions"):
            ethorithm.random_search(problem, 2, 1)
    with pytest.raises(TypeError, match="^problem must be a ContinuousProblem, not GraphProblem"):
        ethorithm.lane_sweep(ethorithm.random_tour(5, 1), 2, 2)
    for bad in (0, -1, 1.5, 1_000_001, 1e300, NAN):
        with pytest.raises(ValueError, match="^lanes must"):
            ethorithm.lane_sweep(bowl(), bad, 1)
        with pytest.raises(ValueError, match="^per_lane must"):
            ethorithm.lane_sweep(bowl(), 1, bad)
        with pytest.raises(ValueError, match="^count must"):
            ethorithm.random_search(bowl(), bad, 1)
    with pytest.raises(ValueError, match="^lanes times per_lane must be at most 1000000"):
        ethorithm.lane_sweep(bowl(), 1001, 1000)


def test_what_the_objective_raises_ends_a_simple_search():
    def fail(x):
        raise KeyError("boom")

    with pytest.raises(KeyError, match="boom"):
        ethorithm.lane_sweep(bowl(fail), 2, 2)
    with pytest.raises(KeyError, match="boom"):
        ethorithm.random_search(bowl(fail), 2, 1)


# ---- Breeding from chosen parents ----


def bred_state(optimizer):
    """Everything a caller can see of a run, in a form that compares with ==."""
    population = optimizer.population()
    channels = {name: channel.tolist() for name, channel in population["channels"].items()}
    best = optimizer.best_fitness, optimizer.best_position.tolist()
    return optimizer.iteration, best, population["fitness"].tolist(), population["roles"].tolist(), channels


def breeding_problems():
    return [ethorithm.BinaryProblem(12, count), ethorithm.knapsack_problem(*VAN)]


@pytest.mark.parametrize("problem", breeding_problems(), ids=["score", "van"])
@pytest.mark.parametrize("sequence", [list, tuple, np.array])
def test_breed_from(problem, sequence):
    optimizer = ethorithm.make("ga_binary")
    optimizer.initialize(problem, 1)
    before = optimizer.population()["positions"]
    by_hand = optimizer.child_of(20, 31, 7)
    assert (by_hand.shape, by_hand.dtype) == ((12,), np.float64)
    np.testing.assert_array_equal(by_hand, np.concatenate([before[20, :7], before[31, 7:]]))
    np.testing.assert_array_equal(optimizer.child_of(np.int64(20), 31, 0), before[20])

    optimizer.breed_from(sequence([9, 2, 9]), keep_picks=True, children=sequence([(20, 31, 7)]))
    assert optimizer.iteration == 1
    after = optimizer.population()
    np.testing.assert_array_equal(after["positions"][:3], [before[9], before[2], by_hand])
    assert after["roles"].tolist() == ["elite"] * 2 + ["offspring"] * 38
    parents = after["channels"]["parents"].astype(int)
    assert parents[:3].tolist() == [[9, 9], [2, 2], [20, 31]]
    assert {tuple(pair) for pair in parents[3:].tolist()} == {(2, 9), (9, 2)}
    assert after["channels"]["crossover_point"][2, 0] == 7
    assert after["fitness"].min() >= optimizer.best_fitness

    optimizer.breed_from(sequence([0, 1]))
    assert "elite" not in optimizer.population()["roles"]
    optimizer.step(2)
    assert optimizer.iteration == 4


def test_breeding_repeats_with_the_same_seed():
    def run(seed):
        optimizer = ethorithm.make("ga_binary")
        optimizer.initialize(ethorithm.knapsack_problem(*VAN), seed)
        optimizer.breed_from([1, 2, 3], True, [(4, 5, 6)])
        optimizer.step()
        return bred_state(optimizer)

    assert run(1) == run(1)
    assert run(1) != run(2)


@pytest.mark.parametrize("problem", breeding_problems(), ids=["score", "van"])
def test_breeding_checks_its_arguments(problem):
    optimizer = ethorithm.make("ga_binary")
    optimizer.initialize(problem, 1)
    before = bred_state(optimizer)
    for arguments, error, message in [
        (([],), ValueError, "^picks"),
        (([3, 3],), ValueError, "^picks"),
        (([3, 40],), ValueError, "^picks"),
        (([3, -1],), ValueError, r"^picks\[1\]"),
        (([3, 2**64 - 1],), ValueError, "^picks"),
        (([3, 1.0],), TypeError, r"^picks\[1\]"),
        ((3,), TypeError, "^picks"),
        ((np.array([True, False]),), TypeError, r"^picks\[0\]"),
        (([3, True],), TypeError, r"^picks\[1\]"),
        (([3, np.False_],), TypeError, r"^picks\[1\]"),
        (([np.array(True), 3],), TypeError, r"^picks\[0\]"),
        ((range(40), True), ValueError, "^keep_picks"),
        (([0, 1], 1), TypeError, "^keep_picks"),
        (([0, 1], False, 3), TypeError, "^children"),
        (([0, 1], False, [3]), TypeError, r"^children\[0\]"),
        (([0, 1], False, (3, 4, 5)), TypeError, r"^children\[0\]"),
        (([0, 1], False, [(3, 4)]), ValueError, r"^children\[0\]"),
        (([0, 1], False, [(3, 4, 5.0)]), TypeError, r"^children\[0\]: cut"),
        (([0, 1], False, [(True, 4, 5)]), TypeError, r"^children\[0\]: parent_a"),
        (([0, 1], False, [(3, np.True_, 5)]), TypeError, r"^children\[0\]: parent_b"),
        (([0, 1], False, [(3, 4, False)]), TypeError, r"^children\[0\]: cut"),
        (([0, 1], False, np.array([[True, False, True]])), TypeError, r"^children\[0\]: parent_a"),
        (([0, 1], False, [(3, 4, 12)]), ValueError, "^children: .*cut"),
        (([0, 1], False, [(3, 40, 1)]), ValueError, "^children: .*parent_b"),
        (([0, 1], True, [(3, 4, 5)] * 39), ValueError, "^children"),
    ]:
        with pytest.raises(error, match=message):
            optimizer.breed_from(*arguments)
    for arguments, error, message in [
        ((40, 0, 1), ValueError, "^parent_a"),
        ((0, 40, 1), ValueError, "^parent_b"),
        ((0, 1, 12), ValueError, "^cut"),
        ((0, 1, -1), ValueError, "^cut"),
        ((0, 1, 1.5), TypeError, "^cut"),
        ((True, 0, 1), TypeError, "^parent_a"),
        ((0, np.True_, 1), TypeError, "^parent_b"),
        ((0, 1, False), TypeError, "^cut"),
    ]:
        with pytest.raises(error, match=message):
            optimizer.child_of(*arguments)
    assert bred_state(optimizer) == before

    untouched = ethorithm.make("ga_binary")
    untouched.initialize(problem, 1)
    for run in (optimizer, untouched):
        run.breed_from([0, 1])
    assert bred_state(optimizer) == bred_state(untouched)


def test_breeding_takes_iterators_and_passes_on_their_errors():
    optimizer, other = ready("ga_binary"), ready("ga_binary")
    optimizer.breed_from(iter([1, 2]), True, (iter(child) for child in [(3, 4, 5)]))
    other.breed_from([1, 2], True, [(3, 4, 5)])
    before = bred_state(optimizer)
    assert before == bred_state(other)

    def broken(error):
        yield 1
        raise error

    for error in (TypeError("my own mistake"), KeyError("lost")):
        for arguments in ((broken(error),), ([1, 2], False, broken(error)), ([1, 2], False, [broken(error)])):
            with pytest.raises(type(error)) as caught:
                optimizer.breed_from(*arguments)
            assert caught.value is error
    assert bred_state(optimizer) == before


def test_breeding_needs_an_initialized_ga_binary():
    optimizer = ethorithm.make("ga_binary")
    with pytest.raises(RuntimeError, match="initialize"):
        optimizer.breed_from([0, 1])
    with pytest.raises(RuntimeError, match="initialize"):
        optimizer.child_of(0, 1, 0)
    for algorithm in ("ga", "aco"):
        with pytest.raises(TypeError, match="ga_binary"):
            ready(algorithm).breed_from([0, 1])
        with pytest.raises(TypeError, match="ga_binary"):
            ready(algorithm).child_of(0, 1, 0)


@pytest.mark.parametrize("error", [OSError, KeyboardInterrupt])
def test_score_error_while_breeding_changes_nothing(error):
    calls, fail_at = 0, 60

    def sometimes(x):
        nonlocal calls
        calls += 1
        if calls == fail_at:
            raise error("sensor lost")
        return count(x)

    optimizer, untouched = ethorithm.make("ga_binary"), ethorithm.make("ga_binary")
    optimizer.initialize(ethorithm.BinaryProblem(12, sometimes), 1)
    untouched.initialize(ethorithm.BinaryProblem(12, count), 1)
    with pytest.raises(error, match="sensor lost"):
        optimizer.breed_from([1, 2, 3], keep_picks=True)
    assert calls == 60
    assert bred_state(optimizer) == bred_state(untouched)
    for run in (optimizer, untouched):
        run.breed_from([1, 2, 3], keep_picks=True)
        run.step()
    assert bred_state(optimizer) == bred_state(untouched)


def test_score_cannot_breed_with_its_own_optimizer():
    optimizer = ethorithm.make("ga_binary")
    refused = 0

    def meddle(x):
        nonlocal refused
        for call in (lambda: optimizer.breed_from([0, 1]), lambda: optimizer.child_of(0, 1, 1)):
            with pytest.raises(RuntimeError, match="in use"):
                call()
            refused += 1
        return count(x)

    optimizer.initialize(ethorithm.BinaryProblem(12, meddle), 1)
    optimizer.breed_from([0, 1])
    assert refused == 2 * 80


def test_breeding_keeps_the_lock_only_for_a_python_score():
    # Another thread gets a call in while breed_from() runs only if the lock is free.
    weights = np.arange(1, 5001)
    van, scored = ethorithm.make("ga_binary"), ethorithm.make("ga_binary")
    van.initialize(ethorithm.knapsack_problem(weights, weights, 1000), 1, population_size=1000)
    scored.initialize(ethorithm.BinaryProblem(12, count), 1)
    # After a rejected van, the run still has its Python score. Called without the lock, it would crash the interpreter.
    with pytest.raises(ValueError, match="nonsense"):
        scored.initialize(ethorithm.knapsack_problem(*VAN), 1, nonsense=1)
    scored.breed_from([0, 1])

    def breed():
        for _ in range(10):
            van.breed_from([0, 1])

    assert refused_during(van, breed) > 0
    assert van.iteration == 10


def van_run(optimizer):
    return optimizer.best_fitness, optimizer.best_position.tolist(), optimizer.population()["positions"].tolist()


def test_two_threads_step_one_van_optimizer():
    problem = ethorithm.knapsack_problem(*VAN)
    optimizer = ethorithm.make("ga_binary")
    optimizer.initialize(problem, 1, population_size=200)
    succeeded = [0, 0]
    unexpected = []

    def work(index):
        for _ in range(100):
            try:
                optimizer.step(20)
                succeeded[index] += 1
            except Exception as error:
                if not (isinstance(error, RuntimeError) and "in use" in str(error)):
                    unexpected.append(error)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not unexpected
    # A refused call runs no step, and the others run as if one thread had made them.
    assert optimizer.iteration == 20 * sum(succeeded) > 0
    alone = ethorithm.make("ga_binary")
    alone.initialize(problem, 1, population_size=200)
    alone.step(optimizer.iteration)
    assert van_run(optimizer) == van_run(alone)


def test_two_optimizers_step_one_van_problem_in_parallel():
    problem = ethorithm.knapsack_problem(*VAN)

    def run(seed, results):
        optimizer = ethorithm.make("ga_binary")
        optimizer.initialize(problem, seed, population_size=200)
        optimizer.step(500)
        results[seed] = van_run(optimizer)

    serial, parallel = {}, {}
    for seed in range(2):
        run(seed, serial)
    threads = [threading.Thread(target=run, args=(seed, parallel)) for seed in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert parallel == serial


# ---- Threads and signals ----


def test_other_threads_run_while_a_graph_problem_steps():
    optimizer = ethorithm.make("aco")
    optimizer.initialize(ethorithm.random_tour(100, 1), 1)
    assert refused_while_stepping(optimizer, 300) > 0
    assert optimizer.iteration == 300


def test_other_threads_run_while_a_van_problem_steps():
    optimizer = ethorithm.make("ga_binary")
    optimizer.initialize(ethorithm.knapsack_problem(*VAN), 1, population_size=1000)
    assert refused_while_stepping(optimizer, 2000) > 0
    assert optimizer.iteration == 2000


def test_other_threads_run_while_a_placement_problem_steps():
    optimizer = ethorithm.make("abc")
    optimizer.initialize(ethorithm.placement_problem(ethorithm.make_town(300, 5, 4.0, 1), 3), 1)
    assert refused_while_stepping(optimizer, 20000) > 0
    assert optimizer.iteration == 20000


def test_other_threads_run_while_a_signal_search_steps():
    optimizer = ethorithm.make("pso")
    optimizer.initialize(ethorithm.signal_search_problem(ethorithm.make_terrain(1), 3.1, 2.7), 1)
    assert refused_while_stepping(optimizer, 10000) > 0
    assert optimizer.iteration == 10000


@pytest.mark.parametrize("algorithm", ["aco", "pso", "ga_binary"])
def test_two_threads_on_one_optimizer(algorithm):
    optimizer = ready(algorithm)
    problem = small_problem(algorithm)
    succeeded = [0, 0]
    unexpected = []

    def work(index):
        for i in range(300):
            try:
                if i % 50 == 49:
                    optimizer.initialize(problem, i)
                else:
                    optimizer.step(2)
                    optimizer.population()
                succeeded[index] += 1
            except Exception as error:
                if not (isinstance(error, RuntimeError) and "in use" in str(error)):
                    unexpected.append(error)

    threads = [threading.Thread(target=work, args=(i,), daemon=True) for i in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
        assert not thread.is_alive()
    assert not unexpected
    assert sum(succeeded) > 0
    optimizer.step()


def test_two_optimizers_in_parallel_match_one_after_the_other():
    problem = ethorithm.random_tour(40, 3)

    def run(seed, results):
        optimizer = ethorithm.make("mmas")
        optimizer.initialize(problem, seed)
        optimizer.step(50)
        results[seed] = optimizer.best_fitness

    serial, parallel = {}, {}
    for seed in range(4):
        run(seed, serial)
    threads = [threading.Thread(target=run, args=(seed, parallel)) for seed in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert parallel == serial


def run_script(code, timeout=60):
    """Run code in a new process: a hang fails the test instead of stopping the whole run."""
    code = textwrap.dedent(code)
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=timeout)


def assert_quiet_success(result):
    assert (result.returncode, result.stderr) == (0, "")


CTRL_C = """
    import _thread, signal, threading, time
    import ethorithm

    signal.signal(signal.SIGINT, signal.default_int_handler)  # it may be ignored in the parent process
    threading.Timer(0.3, _thread.interrupt_main).start()
"""


def test_ctrl_c_stops_a_long_step():
    script = CTRL_C + """
    optimizer = ethorithm.make("aco")
    optimizer.initialize(ethorithm.random_tour(12, 1), 1)
    try:
        optimizer.step(10**12)
    except KeyboardInterrupt:
        done = optimizer.iteration
        assert done > 0
        optimizer.step()  # only whole steps ran, so the run can go on
        assert optimizer.iteration == done + 1
        print("stopped")
    """
    result = run_script(script)
    assert_quiet_success(result)
    assert result.stdout == "stopped\n"


def test_ctrl_c_stops_a_long_van_step():
    script = CTRL_C + """
    optimizer = ethorithm.make("ga_binary")
    optimizer.initialize(ethorithm.knapsack_problem([1, 2, 3], [1, 2, 3], 3), 1)
    try:
        optimizer.step(10**12)
    except KeyboardInterrupt:
        done = optimizer.iteration
        assert done > 0
        optimizer.step()
        assert optimizer.iteration == done + 1
        print("stopped")
    """
    result = run_script(script)
    assert_quiet_success(result)
    assert result.stdout == "stopped\n"


def test_ctrl_c_stops_a_long_placement_step():
    script = CTRL_C + """
    optimizer = ethorithm.make("abc")
    optimizer.initialize(ethorithm.placement_problem([[0, 0], [3, 4], [6, 8]], 2), 1)
    try:
        optimizer.step(10**12)
    except KeyboardInterrupt:
        done = optimizer.iteration
        assert done > 0
        optimizer.step()
        assert optimizer.iteration == done + 1
        print("stopped")
    """
    result = run_script(script)
    assert_quiet_success(result)
    assert result.stdout == "stopped\n"


@pytest.mark.parametrize("search", ["lane_sweep(problem, 1000, 1000)", "random_search(problem, 1_000_000, 1)"])
def test_ctrl_c_stops_a_simple_search(search):
    script = CTRL_C + f"""
    problem = ethorithm.placement_problem(ethorithm.make_town(100_000, 5, 4.0, 1), 1)
    try:
        ethorithm.{search}
    except KeyboardInterrupt:
        print("stopped")
    """
    # With so many homes, a million measurements take far longer than this.
    result = run_script(script, timeout=15)
    assert_quiet_success(result)
    assert result.stdout == "stopped\n"


def test_ctrl_c_stops_kmeans():
    script = CTRL_C + """
    town = ethorithm.make_town(20_000, 50, 100, 1)
    try:
        ethorithm.kmeans_placement(town, 50, 1, starts=10_000)
    except KeyboardInterrupt:
        print("stopped")
    """
    # All the starts together take far longer than this.
    result = run_script(script, timeout=15)
    assert_quiet_success(result)
    assert result.stdout == "stopped\n"


def test_ctrl_c_stops_the_exact_solver():
    script = CTRL_C + """
    try:
        ethorithm.solve_exact(ethorithm.random_tour(200, 1), 10**9)
    except KeyboardInterrupt:
        print("stopped")
    """
    # The search itself takes longer than this. Were it to end first, the late Ctrl-C would look like a success.
    result = run_script(script, timeout=15)
    assert_quiet_success(result)
    assert result.stdout == "stopped\n"


def test_ctrl_c_stops_the_exact_solver_in_its_first_node():
    script = """
    import ethorithm
    problem = ethorithm.random_tour(3000, 1)
    """ + CTRL_C + """
    try:
        ethorithm.solve_exact(problem, 10**9)
    except KeyboardInterrupt:
        print("stopped")
    """
    # The first node of this map takes far longer than this.
    result = run_script(script, timeout=15)
    assert_quiet_success(result)
    assert result.stdout == "stopped\n"


def test_exact_time_limit_stops_the_first_node():
    problem = ethorithm.random_tour(2000, 1)
    # The first node of this map takes more than ten times the limit. Without time for any node, the answer is the
    # starting tour.
    start = ethorithm.solve_exact(problem, 0)
    before = time.monotonic()
    result = ethorithm.solve_exact(problem, 0.5)
    assert time.monotonic() - before < 5
    assert not result.proven
    assert sorted(result.tour) == list(range(2000))
    assert list(result.tour) == list(start.tour)
    assert result.length == start.length


def test_exact_time_limit_during_later_nodes_gives_a_tour():
    problem = ethorithm.random_tour(200, 1)
    # The first node is done well within the limit, the whole search is not.
    start = ethorithm.solve_exact(problem, 0)
    result = ethorithm.solve_exact(problem, 0.3)
    assert not result.proven
    assert sorted(result.tour) == list(range(200))
    assert result.length <= start.length


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs a signal timer")
def test_signals_arrive_when_the_objective_is_not_python_code():
    result = run_script("""
    import math, signal
    import ethorithm

    class Alarm(Exception):
        pass

    def ring(signum, frame):
        raise Alarm

    optimizer = ethorithm.make("pso")
    optimizer.initialize(ethorithm.ContinuousProblem([-5, -5], [5, 5], math.fsum), 1)
    signal.signal(signal.SIGALRM, ring)
    signal.setitimer(signal.ITIMER_REAL, 0.2)
    try:
        optimizer.step(10**12)
    except Alarm:
        print("stopped")
    """)
    assert_quiet_success(result)
    assert result.stdout == "stopped\n"


# ---- Shutdown ----

DAEMON_WORK = {
    "step": """
        ants = ethorithm.make("aco")
        ants.initialize(ethorithm.random_tour(12, 1), 1)
        running.set()
        ants.step(10**12)
    """,
    "van step": """
        genes = ethorithm.make("ga_binary")
        genes.initialize(ethorithm.knapsack_problem([1, 2, 3], [1, 2, 3], 3), 1)
        running.set()
        genes.step(10**12)
    """,
    "solve_exact": """
        problem = ethorithm.random_tour(150, 1)
        running.set()
        ethorithm.solve_exact(problem, 10**9)
    """,
    "population": """
        ants = ethorithm.make("aco")
        ants.initialize(ethorithm.random_tour(400, 1), 1)
        running.set()
        while True:
            ants.population()
    """,
    "arrays": """
        costs = numpy.ones((500000, 3), dtype="float32")  # converting it lets go of the lock
        running.set()
        while True:
            try:
                ethorithm.GraphProblem([[0, 0], [1, 0], [0, 1]], costs)
            except ValueError:
                pass
    """,
    "objective in step": """
        swarm = ethorithm.make("pso")
        swarm.initialize(ethorithm.ContinuousProblem([0], [1], slow), 1, population_size=2)
        running.set()
        swarm.step(10**12)
    """,
    "objective in initialize": """
        running.set()
        swarm = ethorithm.make("pso")
        swarm.initialize(ethorithm.ContinuousProblem([0], [1], slow), 1, population_size=1000)
    """,
    "score in step": """
        genes = ethorithm.make("ga_binary")
        genes.initialize(ethorithm.BinaryProblem(1, slow), 1, population_size=2)
        running.set()
        genes.step(10**12)
    """,
    "score in initialize": """
        running.set()
        genes = ethorithm.make("ga_binary")
        genes.initialize(ethorithm.BinaryProblem(1, slow), 1, population_size=1000)
    """,
}


@pytest.mark.parametrize("work", DAEMON_WORK)
def test_exit_while_a_daemon_thread_is_busy(work):
    # Python before 3.14 ends a daemon thread that asks for the interpreter lock during shutdown. Linger lets go of the
    # lock at that time, so that the thread always gets to ask. It hangs on sys, which is cleared last.
    script = """
    import os, sys, threading, time
    import ethorithm, numpy

    running = threading.Event()

    def slow(x):
        time.sleep(0.01)
        return x[0]

    class Linger:
        def __del__(self, clock=time.monotonic, stat=os.stat, write=os.write):
            end = clock() + 0.3
            while clock() < end:
                stat(".")  # lets go of the lock for a moment; time.sleep fails this late on Windows
            write(1, b"lingered\\n")

    sys.linger = Linger()

    def work():
    """ + DAEMON_WORK[work] + """
    threading.Thread(target=work, daemon=True).start()
    running.wait()
    time.sleep(0.1)
    print("end", flush=True)
    """
    result = run_script(script)
    assert_quiet_success(result)
    assert result.stdout == "end\nlingered\n"


def test_exit_handlers_and_finalizers_may_use_the_library():
    # The first handler runs last, after the package's import could have registered any of its own.
    result = run_script("""
    import atexit, threading

    def last():
        stop.set()
        worker.join()
        ants.step(5)
        print("last", ants.iteration > 5, ethorithm.solve_exact(problem).proven)

    atexit.register(last)
    import ethorithm

    problem = ethorithm.random_tour(12, 1)
    ants = ethorithm.make("aco")
    ants.initialize(problem, 1)
    stop = threading.Event()

    def work():
        while not stop.is_set():
            ants.step(5)

    class Finalizer:
        def __del__(self, swarm=ethorithm.make("aco"), problem=problem, print=print):
            swarm.initialize(problem, 1)
            swarm.step(3)
            print("finalizer", swarm.iteration)

    finalizer = Finalizer()
    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    """)
    assert_quiet_success(result)
    assert result.stdout == "last True True\nfinalizer 3\n"


# ---- Population ----


def test_population_shapes():
    ants = ready("aco", ant_count=7)
    ants.set_explain(True)
    ants.step()
    snapshot = ants.population()
    assert set(snapshot) == {"positions", "fitness", "roles", "role_names", "channels"}
    assert snapshot["positions"].shape == (7, 2)
    assert snapshot["fitness"].shape == (7,)
    assert {name: channel.shape for name, channel in snapshot["channels"].items()} == {
        "tour": (7, 12),
        "pheromone": (12, 12),
        "explain_choices": (7, 11 * 12),
        "explain_deposit": (7, 1),
        "explain_raw_tours": (7, 12),
    }

    bees = ready("abc", food_sources=6)
    snapshot = bees.population()
    assert snapshot["positions"].shape == (12, 2)
    channels = snapshot["channels"]
    assert channels["source_index"].shape == (12, 1)
    assert channels["food_positions"].shape == (6, 2)
    assert channels["move_from"].shape == channels["move_partner_position"].shape == (12, 2)
    for name in ("move_from_fitness", "move_partner", "move_dimension", "move_kept", "move_trials"):
        assert channels[name].shape == (12, 1), name
    assert channels["food_fitness"].shape == channels["trials"].shape == (6,)
    np.testing.assert_allclose(channels["food_fitness"], [sphere(x) for x in channels["food_positions"]])
    np.testing.assert_array_equal(channels["onlooker_shares"], np.zeros(6))
    bees.step()
    assert bees.population()["channels"]["onlooker_shares"].sum() == pytest.approx(1)


def test_pheromone_is_indexed_from_to():
    # Only the round 0, 1, 2, 3 is cheap, and only in that direction.
    costs = np.full((4, 4), 100.0)
    for i in range(4):
        costs[i, (i + 1) % 4] = 1
    ants = ethorithm.make("aco")
    ants.initialize(ethorithm.GraphProblem(POINTS, costs), 1)
    ants.step(20)
    pheromone = ants.population()["channels"]["pheromone"]
    assert ants.best_fitness == 4
    assert all(pheromone[i, (i + 1) % 4] > pheromone[(i + 1) % 4, i] for i in range(4))


def test_roles():
    optimizer = ready("ga", elitism=2)
    optimizer.step()
    snapshot = optimizer.population()
    assert snapshot["role_names"] == ["elite", "offspring"]
    assert np.count_nonzero(snapshot["roles"] == "elite") == 2
    assert snapshot["roles"].shape == snapshot["fitness"].shape


def test_best_position():
    ants = ready("aco")
    assert ants.best_position.shape == (0,)  # no ant has walked yet
    assert ants.best_fitness == INF
    ants.step()
    tour = ants.best_position
    assert np.issubdtype(tour.dtype, np.integer)
    costs = ethorithm.random_tour(12, 1).costs
    assert costs[tour, np.roll(tour, -1)].sum() == pytest.approx(ants.best_fitness)

    swarm = ready("pso")
    assert swarm.best_position.shape == (2,)
    assert sphere(swarm.best_position) == pytest.approx(swarm.best_fitness)


# ---- Exact solver and TSPLIB ----


def test_exact_result():
    problem = ethorithm.random_tour(12, 1)
    result = ethorithm.solve_exact(problem)
    assert isinstance(result, ethorithm.ExactResult)
    assert result.proven is True
    assert result.length == pytest.approx(problem.costs[result.tour, np.roll(result.tour, -1)].sum())
    assert ethorithm.solve_exact(problem, INF).length == result.length
    assert ethorithm.solve_exact(problem, 0).proven is False


def test_solve_exact_refuses_costs_whose_sum_overflows():
    costs = np.full((4, 4), 1e308)
    np.fill_diagonal(costs, 0)
    problem = ethorithm.GraphProblem([[0, 0], [1, 0], [1, 1], [0, 1]], costs)
    with pytest.raises(ValueError, match="costs are too large"):
        ethorithm.solve_exact(problem)


def test_solve_exact_is_right_about_maps_with_forbidden_legs():
    """Legs priced to be avoided once led to tours "proven" to be the shortest that were not."""
    rng = np.random.default_rng(1)
    for price in (1e13, 1e54, 1e307):
        for _ in range(20):
            points = rng.uniform(0, 10, (6, 2))
            costs = np.hypot(*(points[:, None] - points[None]).transpose(2, 0, 1))
            forbidden = np.triu(rng.random((6, 6)) < 0.3, 1)
            costs[forbidden | forbidden.T] = price
            shortest = min(
                sum(costs[a, b] for a, b in zip((0, *rest), (*rest, 0)))
                for rest in itertools.permutations(range(1, 6))
            )
            problem = ethorithm.GraphProblem(points, costs)
            if shortest > 1e300:  # no tour avoids the forbidden legs
                with pytest.raises(ValueError, match="every tour is longer than 1e300"):
                    ethorithm.solve_exact(problem)
                continue
            result = ethorithm.solve_exact(problem)
            assert result.proven
            assert result.length == pytest.approx(shortest, rel=1e-8)


def test_exact_result_is_a_frozen_dataclass():
    result = ethorithm.solve_exact(ethorithm.random_tour(5, 1))
    assert [field.name for field in dataclasses.fields(result)] == ["tour", "length", "proven"]
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.length = 0
    assert result == result and result != ethorithm.solve_exact(ethorithm.random_tour(5, 1))


def test_exact_checks_its_arguments():
    problem = ethorithm.random_tour(5, 1)
    for seconds in (-1, NAN):
        with pytest.raises(ValueError, match="max_seconds"):
            ethorithm.solve_exact(problem, seconds)
    with pytest.raises(TypeError, match="max_seconds"):
        ethorithm.solve_exact(problem, "1")
    with pytest.raises(TypeError, match="problem"):
        ethorithm.solve_exact(bowl())
    with pytest.raises(ValueError, match="symmetric"):
        ethorithm.solve_exact(ethorithm.GraphProblem(POINTS, COSTS))


SQUARE_TSP = """NAME: square
TYPE: TSP
DIMENSION: 4
EDGE_WEIGHT_TYPE: EUC_2D
NODE_COORD_SECTION
1 0 0
2 3 0
3 3 4
4 0 4
EOF
"""


def test_load_tsplib(tmp_path):
    path = tmp_path / "Größe.tsp"
    path.write_text(SQUARE_TSP)
    for argument in (path, str(path)):
        problem = ethorithm.load_tsplib(argument)
        assert problem.name == "square"
        np.testing.assert_array_equal(problem.points, POINTS)
        assert ethorithm.solve_exact(problem).length == 14


def test_load_tsplib_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="missing.tsp"):
        ethorithm.load_tsplib(tmp_path / "missing.tsp")
    damaged = tmp_path / "damaged.tsp"
    damaged.write_text(SQUARE_TSP.replace("3 3 4", "3 3 four"))
    with pytest.raises(ValueError, match=r"damaged\.tsp.*line 8"):
        ethorithm.load_tsplib(damaged)
    with pytest.raises(TypeError):
        ethorithm.load_tsplib(3)


def test_tsplib_text_that_is_not_utf8(tmp_path):
    path = tmp_path / "latin1.tsp"
    latin1 = SQUARE_TSP.replace("square", "gr\u00fcn").encode("latin-1")
    path.write_bytes(latin1)
    assert ethorithm.load_tsplib(path).name == "gr\ufffdn"
    for text in (b"3 3 4", b"TYPE: TSP", b"EUC_2D"):
        path.write_bytes(latin1.replace(text, b"gr\xfcn"))
        with pytest.raises(ValueError, match=r"latin1\.tsp.*gr\?n") as caught:
            ethorithm.load_tsplib(path)
        assert type(caught.value) is ValueError
