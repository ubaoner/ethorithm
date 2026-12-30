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
    "__version__",
    "algorithms",
    "kmeans_placement",
    "knapsack_problem",
    "load_tsplib",
    "make",
    "make_town",
    "placement_problem",
    "placement_trips",
    "random_tour",
    "solve_exact",
    "solve_knapsack",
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
