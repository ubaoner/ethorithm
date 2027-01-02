import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, ClassVar, Literal, NoReturn, SupportsFloat, SupportsIndex, TypedDict

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "BinaryProblem",
    "ContinuousProblem",
    "ExactLoad",
    "ExactResult",
    "GraphProblem",
    "Optimizer",
    "PlacementTrips",
    "SearchTrace",
    "Terrain",
    "__version__",
    "algorithms",
    "kmeans_placement",
    "knapsack_problem",
    "lane_sweep",
    "load_tsplib",
    "make",
    "make_terrain",
    "make_town",
    "placement_problem",
    "placement_trips",
    "random_search",
    "random_tour",
    "signal_field",
    "signal_loss_db",
    "signal_search_problem",
    "solve_exact",
    "solve_knapsack",
    "terrain_height",
]

__version__: str

class _Algorithm(TypedDict):
    id: str
    name: str
    family: Literal["evolutionary", "swarm", "ants", "heuristic"]
    kind: Literal["continuous", "graph", "binary"]

class _Parameter(TypedDict):
    name: str
    type: Literal["integer", "real"]
    min: float
    max: float
    default: float
    description: str

class _Population(TypedDict):
    positions: NDArray[np.float64]
    """Shape (agents, dims). For graph problems, where each agent starts its tour: (agents, 2)."""
    fitness: NDArray[np.float64]
    """Shape (agents,). Lower is better."""
    roles: NDArray[np.str_]
    """Shape (agents,): the name of each agent's role."""
    role_names: list[str]
    """Every role an agent can have, in the library's order."""
    channels: dict[str, NDArray[np.float64]]
    """What else the algorithm publishes, by name.

    - A channel with data per agent has shape (agents, k), also when k is 1. "tour" is (agents, n): the stops in
      visiting order, as floats. "explain_choices" is (agents, (n - 1) * n): n probabilities for each decision.
    - The edge channel "pheromone" has shape (n, n): [i, j] is the trail on the leg from stop i to stop j. With
      symmetric costs, [i, j] equals [j, i]. The diagonal has no meaning.
    - "food_positions" has shape (sources, dims).
    - Any other channel shared by all agents has shape (k,).
    """

@dataclass(frozen=True, eq=False)
class ExactResult:
    tour: NDArray[np.int64]
    """Stop indices, starting with 0."""
    length: float
    proven: bool
    """True if no tour can be shorter; False if the time ran out."""

@dataclass(frozen=True, eq=False)
class ExactLoad:
    picks: NDArray[np.float64]
    """0.0 and 1.0, one per parcel, like best_position."""
    value: float
    weight: int
    proven: bool
    """True if no load within the limit is worth more; always True from solve_knapsack()."""

@dataclass(frozen=True, eq=False)
class PlacementTrips:
    """Two of them are equal if all their numbers are. They have no hash."""

    nearest: NDArray[np.int64]
    """Shape (homes,): each home's nearest station; the lowest index if several are as near."""
    km: NDArray[np.float64]
    """Shape (homes,): the trip there."""
    average: float
    """The value of the layout in placement_problem()."""
    longest: float
    def __eq__(self, other: object) -> bool: ...
    __hash__: ClassVar[None]  # type: ignore[assignment]

@dataclass(frozen=True, eq=False)
class Terrain:
    """A square map. You can also fill one in yourself. Two of them are equal if all their numbers are. They have no
    hash."""

    size_km: float
    """0.1 to 1e6."""
    cells: int
    """Squares either way, 16 to 512."""
    heights_m: NDArray[np.float64]
    """Shape (cells + 1, cells + 1): [j, i] is the height in metres at x = i * size_km / cells and
    y = j * size_km / cells. At most 1e5 up or down."""
    def __eq__(self, other: object) -> bool: ...
    __hash__: ClassVar[None]  # type: ignore[assignment]

@dataclass(frozen=True, eq=False)
class SearchTrace:
    """Every measurement of a search, in order. Two of them are equal if all their numbers are. They have no hash."""

    points: NDArray[np.float64]
    """Shape (count, 2)."""
    values: NDArray[np.float64]
    """Shape (count,): as the problem gave them, NaN too."""
    best_values: NDArray[np.float64]
    """Shape (count,): the lowest value so far, never NaN; infinity until there is a lower one."""
    best_index: NDArray[np.int64]
    """Shape (count,): which measurement gave it, the first if several did; 0 while it is infinity."""
    def __eq__(self, other: object) -> bool: ...
    __hash__: ClassVar[None]  # type: ignore[assignment]

class GraphProblem:
    """A round trip through points on a map."""

    def __init__(self, points: ArrayLike, costs: ArrayLike | None = None, name: str = "tour") -> None:
        """points: shape (n, 2), n >= 3.

        costs: shape (n, n), costs[i, j] from i to j, finite and not negative. Left out, they are the
        straight-line distances, for at most 20000 points.
        """
    @property
    def name(self) -> str: ...
    @property
    def points(self) -> NDArray[np.float64]:
        """A copy, shape (n, 2)."""
    @property
    def costs(self) -> NDArray[np.float64]:
        """A copy, shape (n, n)."""

class ContinuousProblem:
    """A function to minimise inside a box."""

    def __init__(
        self,
        lower: ArrayLike,
        upper: ArrayLike,
        objective: Callable[[NDArray[np.float64]], SupportsFloat | SupportsIndex],
        name: str = "function",
    ) -> None:
        """lower, upper: the box, shape (dims,) each.

        objective gets its own array of shape (dims,) and returns a number. NaN counts as the worst value.
        """
    @property
    def name(self) -> str: ...
    @property
    def lower(self) -> NDArray[np.float64]:
        """A copy, shape (dims,)."""
    @property
    def upper(self) -> NDArray[np.float64]:
        """A copy, shape (dims,)."""

class BinaryProblem:
    """n yes/no choices and a score to minimise. To maximise something, return its negative."""

    def __init__(
        self,
        n: SupportsIndex,
        score: Callable[[NDArray[np.float64]], SupportsFloat | SupportsIndex],
        name: str = "choices",
    ) -> None:
        """n: the number of choices, 1 to 10000.

        score gets its own float64 array of shape (n,) with 0.0 and 1.0 and returns a number; lower is better. Use
        x.astype(bool) to index with it. NaN counts as the worst value.
        """
    @property
    def name(self) -> str: ...
    @property
    def size(self) -> int:
        """The number of choices."""

class Optimizer:
    """One algorithm, run step by step. Create it with make().

    One call at a time: a second call while one runs, from another thread or from the objective or score itself, raises
    RuntimeError.
    """

    def __init__(self, use_make_instead: NoReturn, /) -> None:
        """Raises TypeError. No argument fits, so type checkers reject every direct call."""
    def initialize(
        self,
        problem: GraphProblem | ContinuousProblem | BinaryProblem,
        seed: SupportsIndex,
        **params: SupportsFloat | SupportsIndex,
    ) -> None:
        """Start a new run. schema() lists the parameters.

        Some parameters have a value that means "automatic", which is also their default; schema() describes it. For
        mutation_rate it is -1: 1 / number of choices for "ga_binary", and 3 / number of bits for "ga", which has
        dimensions * bits_per_dimension of them. Any number from 0 to 1 is a fixed rate. For
        initial_pheromone of "aco" it is 0: ant_count / length of a nearest-neighbour tour, in any unit.

        seed: 0 to 2**64 - 1. Integer parameters also take whole floats such as 3.0; 3.5 is a ValueError.

        A bad seed or problem type, or a parameter that is unknown or out of range, leaves an earlier run as it was.
        After any other error, initialize() must succeed before the optimizer can be used again. Examples are an
        elitism that is not below population_size, a mutation_rate between -1 and 0, an initial_pheromone between 0
        and 0.001, a map without symmetric costs where they are needed, and an error raised by the objective or score.
        """
    def step(self, n: SupportsIndex = 1) -> None:
        """Run n iterations.

        Python's interpreter lock is released for runs that call no Python code, as with graph problems,
        knapsack_problem(), placement_problem() and signal_search_problem(), but not for a Python objective or score.
        Ctrl-C works between iterations. If the objective or score raises, or Ctrl-C arrives inside it, the iteration is
        left unfinished: the optimizer still works, but the run no longer matches one with the same seed.
        """
    def breed_from(
        self,
        picks: Iterable[SupportsIndex],
        keep_picks: bool = False,
        children: Iterable[Iterable[SupportsIndex]] = (),
    ) -> None:
        """Only "ga_binary": breed the next generation from the individuals you pick, in place of step().

        Rows and cuts are integers; True and False are refused, so that a mask is not taken for rows.

        picks: rows of population(), at least two different ones; repeats are ignored. Apart from the
        children made by hand, every child has two different picks as parents, is cut at a random point, and then
        mutates at mutation_rate. crossover_rate, tournament_size and elitism do not apply.

        keep_picks: the picks go into the new generation unchanged, first and in the given order, with the role "elite".

        children: children made by hand, as (parent_a, parent_b, cut), or an integer array of shape (k, 3). They are
        what child_of() returns, take the next places and do not mutate. Their parents can be any individuals.

        Kept picks alone must leave at least one place free; together with children they may fill the population
        exactly, but not exceed it.

        ValueError: fewer than two different picks, a row or cut out of range, a child that is not three numbers, or
        kept picks and children that break the rule above. TypeError: an argument of the wrong type, or another
        algorithm than "ga_binary".

        If it raises, also when the score does, the population, the best result, iteration and the random numbers to
        come are as they were before the call. The interpreter lock is released as in step().
        """
    def child_of(self, parent_a: SupportsIndex, parent_b: SupportsIndex, cut: SupportsIndex) -> NDArray[np.float64]:
        """Only "ga_binary": the child of two rows of population(), without mutation: 0.0 and 1.0, shape (n,).

        cut, from 0 to n - 1, is what the channel "crossover_point" shows: the first choice taken from parent_b. All
        before it come from parent_a; 0 copies parent_a. Changes nothing, not even the random numbers to come.
        """
    def set_explain(self, on: bool) -> None:
        """Record the numbers behind each step, in channels named explain_*. Never changes the results.

        ValueError if "aco" or "mmas" would record more than 10**9 numbers, ants * (n - 1) * n.
        """
    def schema(self) -> list[_Parameter]: ...
    def population(self) -> _Population:
        """The current agents. All arrays are copies."""
    @property
    def best_position(self) -> NDArray[Any]:
        """A copy of the best point so far, floats of shape (dims,).

        For binary problems, the best choices: 0.0 and 1.0, shape (n,).

        For graph problems, the best tour: stop indices (integers) in visiting order, shape (n,). With "aco" and
        "mmas" it is empty before the first step, and for as long as the length of every tour overflows to infinity.
        """
    @property
    def best_fitness(self) -> float:
        """The value of the best point, or the length of the best tour."""
    @property
    def iteration(self) -> int:
        """Iterations since initialize()."""

def algorithms() -> list[_Algorithm]: ...
def make(id: str) -> Optimizer:
    """The optimizer with this id. ValueError if there is none."""

def random_tour(n: SupportsIndex, seed: SupportsIndex) -> GraphProblem:
    """n random stops in a 10 x 10 square, 3 to 20000."""

def load_tsplib(path: str | os.PathLike[str]) -> GraphProblem:
    """Read a map in the TSPLIB format. Bytes of its name that are not UTF-8 are replaced.

    OSError if the file cannot be opened (FileNotFoundError if it is missing), ValueError with the line if it is
    damaged or unsupported.
    """

def solve_exact(problem: GraphProblem, max_seconds: SupportsFloat | SupportsIndex = 10.0) -> ExactResult:
    """Search for the shortest tour of a map with symmetric costs, for about max_seconds.

    If the time runs out, the result is the best tour so far, with proven False. The search stops also in the middle of
    a node. Building the starting tour before the search is not limited, so a map with thousands of stops can take
    longer than a short limit. ValueError for costs that are not symmetric, or so large that every tour is longer than
    1e300.
    """

def knapsack_problem(
    weights: ArrayLike,
    values: ArrayLike,
    limit: SupportsFloat | SupportsIndex,
    overweight: Literal["worthless", "penalty"] = "worthless",
    penalty: SupportsFloat | SupportsIndex | None = None,
) -> BinaryProblem:
    """Pack the van (0/1 knapsack): choice i puts parcel i in. A load within the limit costs minus its value.

    weights: whole numbers from 0 to 1e9, 1 to 10000 of them; for fractions, use a smaller unit. values: one per
    weight, finite and not negative. limit: a whole number, not negative and at most 2**53.

    overweight: with "worthless", every load over the limit costs 1; with "penalty", it costs
    penalty * (weight - limit) - value. penalty: only with "penalty", above 0; left out, it is twice the largest value
    (1 if all values are 0), which keeps every overweight load worse than the best legal one.
    """

def solve_knapsack(weights: ArrayLike, values: ArrayLike, limit: SupportsFloat | SupportsIndex) -> ExactLoad:
    """The most valuable load within the limit, for at most 64 parcels. The input is that of knapsack_problem().

    The smaller of the limit and the total weight must be at most 500000, else ValueError; it is never approximated.
    """

def placement_problem(homes: ArrayLike, stations: SupportsFloat | SupportsIndex) -> ContinuousProblem:
    """Place the stations: the average straight-line trip in km from each home to its nearest station.

    homes: shape (n, 2), 1 to 100000 homes, coordinates in km, at most 1e6 either way. stations: 1 to 100.

    A layout, such as best_position, is x0, y0, x1, y1, ... with shape (2 * stations,). Every station stays in the box
    around all homes; a direction in which all homes agree gets half a kilometre either way.
    """

def placement_trips(homes: ArrayLike, layout: ArrayLike) -> PlacementTrips:
    """Every home's trip to its nearest station under one layout: x0, y0, x1, y1, ..., shape (2 * stations,).

    1 to 100 stations, coordinates at most 2e6 km either way.
    """

def make_town(
    homes: SupportsFloat | SupportsIndex,
    clusters: SupportsFloat | SupportsIndex,
    size: SupportsFloat | SupportsIndex,
    seed: SupportsIndex,
) -> NDArray[np.float64]:
    """A made-up town: homes in clusters of uneven size, in a square of size x size km. Shape (homes, 2).

    homes: 1 to 100000. clusters: 1 to homes. size: 0.001 (one metre) to 1e6. Coordinates are whole metres, and the same
    seed gives the same town on every platform.
    """

def kmeans_placement(
    homes: ArrayLike,
    stations: SupportsFloat | SupportsIndex,
    seed: SupportsIndex,
    starts: SupportsFloat | SupportsIndex = 10,
) -> NDArray[np.float64]:
    """Stations at the centres of the groups of homes that k-means finds, as a layout of shape (2 * stations,).

    The best of `starts` runs by the sum of squared distances, stations ordered by x, then y. It minimises squared
    distances, not the average trip: a good simple rule, not the best layout. stations: at most one per home.
    starts: 1 to 10000. Ctrl-C works between starts.
    """

def make_terrain(
    seed: SupportsIndex,
    size_km: SupportsFloat | SupportsIndex = 4.0,
    ridges: SupportsFloat | SupportsIndex = 3,
    cells: SupportsFloat | SupportsIndex = 128,
) -> Terrain:
    """A made-up landscape: gentle hills up to 30 m high, and on them long ridges of 200 to 450 m.

    size_km: 0.1 to 1e6; below 4, all heights shrink with the size. ridges: 0 to 12; 0 gives the hills alone. cells: 16
    to 512, how finely the landscape is measured. The same arguments give the same heights on every platform.
    """

def terrain_height(
    terrain: Terrain, x_km: SupportsFloat | SupportsIndex, y_km: SupportsFloat | SupportsIndex
) -> float:
    """The height in metres at a place on the map, interpolated between the four corners around it."""

def signal_loss_db(
    terrain: Terrain,
    phone_x: SupportsFloat | SupportsIndex,
    phone_y: SupportsFloat | SupportsIndex,
    x: SupportsFloat | SupportsIndex,
    y: SupportsFloat | SupportsIndex,
) -> float:
    """How much weaker a phone's signal is at (x, y) than one metre from the phone, in dB. Lower is better.

    20 * log10 of the distance in metres, plus 0.02 dB for each metre of ground above the straight line between the two
    antennas, 2 m above their ground, at each of 64 places along it, up to 40 dB. A simplified model to search in, not
    one for planning radio links. Places are in km and must be on the map.

    Every call copies the terrain. For many places, signal_field() or a search on signal_search_problem() is faster.
    """

def signal_search_problem(
    terrain: Terrain, phone_x: SupportsFloat | SupportsIndex, phone_y: SupportsFloat | SupportsIndex
) -> ContinuousProblem:
    """Find the phone: where on the map is signal_loss_db() lowest? It is 0 at the phone and up to a metre from it.

    The two numbers are x and y in km, each from 0 to size_km. The problem keeps its own copy of the terrain.
    """

def signal_field(
    terrain: Terrain,
    phone_x: SupportsFloat | SupportsIndex,
    phone_y: SupportsFloat | SupportsIndex,
    n: SupportsFloat | SupportsIndex,
) -> NDArray[np.float64]:
    """The signal loss on an even grid over the whole map, to draw it: shape (n, n), n from 2 to 1024.

    [j, i] is the loss at x = i * size_km / (n - 1) and y = j * size_km / (n - 1).
    """

def lane_sweep(
    problem: ContinuousProblem, lanes: SupportsFloat | SupportsIndex, per_lane: SupportsFloat | SupportsIndex
) -> SearchTrace:
    """Measure the middles of lanes * per_lane equal rectangles lane by lane, back and forth, as a single aircraft does.

    For a problem with 2 dimensions. Lanes run along the first one. At most 1000000 measurements. Ctrl-C works between
    measurements.
    """

def random_search(
    problem: ContinuousProblem, count: SupportsFloat | SupportsIndex, seed: SupportsIndex
) -> SearchTrace:
    """Measure count places drawn at random, 1 to 1000000, for a problem with 2 dimensions.

    The same seed gives the same places, and a longer search starts with the places of a shorter one. Ctrl-C works
    between measurements.
    """
