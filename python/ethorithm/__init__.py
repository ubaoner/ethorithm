"""Nature-inspired optimisation you can look inside, step by step."""

import os
from dataclasses import dataclass

import numpy

from . import _core
from ._core import (
    BinaryProblem,
    ContinuousProblem,
    GraphProblem,
    Optimizer,
    __version__,
    algorithms,
    kmeans_placement,
    knapsack_problem,
    make,
    make_town,
    placement_problem,
    random_tour,
)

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


@dataclass(frozen=True, eq=False)  # comparing the tours would give an array, not a bool
class ExactResult:
    """The best tour found, its length, and whether no tour can be shorter."""

    tour: numpy.ndarray
    length: float
    proven: bool


@dataclass(frozen=True, eq=False)
class ExactLoad:
    """The most valuable load of a van, its value and weight, and whether no load within the limit is worth more."""

    picks: numpy.ndarray
    value: float
    weight: int
    proven: bool


@dataclass(frozen=True, eq=False)
class PlacementTrips:
    """Every home's trip to its nearest station, in km. Two of them are equal if all their numbers are."""

    nearest: numpy.ndarray
    km: numpy.ndarray
    average: float
    longest: float

    def __eq__(self, other):
        if not isinstance(other, PlacementTrips):
            return NotImplemented
        return (
            (self.average, self.longest) == (other.average, other.longest)
            and numpy.array_equal(self.nearest, other.nearest)
            and numpy.array_equal(self.km, other.km)
        )

    __hash__ = None  # arrays have no hash


@dataclass(frozen=True, eq=False)
class Terrain:
    """A square map of size_km x size_km with a height in metres at every corner of cells x cells equal squares."""

    size_km: float
    cells: int
    heights_m: numpy.ndarray

    def __eq__(self, other):
        if not isinstance(other, Terrain):
            return NotImplemented
        return (self.size_km, self.cells) == (other.size_km, other.cells) and numpy.array_equal(
            self.heights_m, other.heights_m
        )

    __hash__ = None


@dataclass(frozen=True, eq=False)
class SearchTrace:
    """Every measurement of a search, in order, and the best so far after each."""

    points: numpy.ndarray
    values: numpy.ndarray
    best_values: numpy.ndarray
    best_index: numpy.ndarray

    def __eq__(self, other):
        if not isinstance(other, SearchTrace):
            return NotImplemented
        # The other arrays follow from these two.
        return numpy.array_equal(self.points, other.points) and numpy.array_equal(
            self.values, other.values, equal_nan=True
        )

    __hash__ = None


def load_tsplib(path):
    """Read a map in the TSPLIB format.

    A file that cannot be opened raises OSError (FileNotFoundError if it is missing), a damaged or
    unsupported one ValueError.
    """
    path = os.fspath(path)
    # Opened here, not in C++: Python reports what went wrong, and handles every path on Windows.
    with open(path, "rb") as file:
        data = file.read()
    try:
        return _core.read_tsplib(data)
    except ValueError as error:
        raise ValueError(f"{os.fsdecode(path)}: {error}") from None


def solve_exact(problem, max_seconds=10.0):
    """Search for the shortest tour of a map with symmetric costs, for about max_seconds.

    If the time runs out, the result is the best tour so far, with proven False.
    """
    return ExactResult(*_core.solve_exact(problem, max_seconds))


def solve_knapsack(weights, values, limit):
    """The most valuable load within the limit, for at most 64 parcels. Weights and the limit are whole numbers.

    The smaller of the limit and the total weight must be at most 500000; it is never approximated.
    """
    return ExactLoad(*_core.solve_knapsack(weights, values, limit))


def placement_trips(homes, layout):
    """Every home's trip to its nearest station under one layout x0, y0, x1, y1, ... of the stations, in km."""
    return PlacementTrips(*_core.placement_trips(homes, layout))


def make_terrain(seed, size_km=4.0, ridges=3, cells=128):
    """A made-up landscape with long ridges on gentle hills. The same seed gives the same one on every platform."""
    return Terrain(*_core.make_terrain(seed, size_km, ridges, cells))


def _fields(terrain):
    if not isinstance(terrain, Terrain):
        raise TypeError(f"terrain must be a Terrain, not {type(terrain).__name__}")
    return terrain.size_km, terrain.cells, terrain.heights_m


def terrain_height(terrain, x_km, y_km):
    """The height in metres at a place, interpolated between the four corners around it."""
    return _core.terrain_height(*_fields(terrain), x_km, y_km)


def signal_loss_db(terrain, phone_x, phone_y, x, y):
    """How much weaker a phone's signal is at (x, y) than one metre from the phone, in dB. Places are in km."""
    return _core.signal_loss_db(*_fields(terrain), phone_x, phone_y, x, y)


def signal_search_problem(terrain, phone_x, phone_y):
    """Find the phone: where on the map is the signal loss lowest? A ContinuousProblem with the numbers x and y in km."""
    return _core.signal_search_problem(*_fields(terrain), phone_x, phone_y)


def signal_field(terrain, phone_x, phone_y, n):
    """The signal loss on an even grid over the whole map, edges included. Shape (n, n), [y, x]."""
    return _core.signal_field(*_fields(terrain), phone_x, phone_y, n)


def lane_sweep(problem, lanes, per_lane):
    """Measure a problem with 2 dimensions lane by lane, back and forth, as a single aircraft searches an area."""
    return SearchTrace(*_core.lane_sweep(problem, lanes, per_lane))


def random_search(problem, count, seed):
    """Measure a problem with 2 dimensions at count places drawn at random."""
    return SearchTrace(*_core.random_search(problem, count, seed))
