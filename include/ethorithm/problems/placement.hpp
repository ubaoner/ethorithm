#ifndef ETHORITHM_PROBLEMS_PLACEMENT_HPP
#define ETHORITHM_PROBLEMS_PLACEMENT_HPP

#include <cstddef>
#include <vector>

#include "ethorithm/problems/continuous_problem.hpp"
#include "ethorithm/problems/graph_problem.hpp"
#include "ethorithm/rng.hpp"

namespace ethorithm {

constexpr std::size_t MAX_HOMES = 100'000;
constexpr std::size_t MAX_STATIONS = 100;
constexpr double MAX_HOME_COORDINATE = 1e6;     // km either way
constexpr double MAX_STATION_COORDINATE = 2e6;  // km either way; no useful station is beyond the homes

// "Place the stations": where should they go so that the average trip from a home to its nearest station is shortest?
// A layout of the stations is the list x0, y0, x1, y1, ...: station s stands at numbers 2s and 2s + 1, in km. Trips are
// straight lines.
//
// The problem is called "placement" and has 2 * stations dimensions. Its value is the average trip in km. Every
// station is kept in the box around all homes, because no place outside it is better; a direction in which all homes
// agree gets half a kilometre either way. known_minimizer() is empty: nobody knows the best layout in general.
//
// Throws std::invalid_argument, starting with the field's name, for: no homes or more than MAX_HOMES; a home's
// coordinate that is not finite or beyond MAX_HOME_COORDINATE; no stations or more than MAX_STATIONS.
ContinuousProblem placement_problem(std::vector<Point2> homes, std::size_t stations);

struct PlacementTrips {
  std::vector<std::size_t> nearest;  // per home: its nearest station (ties: the lowest index)
  std::vector<double> km;            // per home: the trip there
  double average = 0.0;              // the same number, to the last bit, as placement_problem's value of the layout
  double longest = 0.0;
};

// Every home's trip under one layout. Throws std::invalid_argument, starting with the field's name, for the homes
// placement_problem refuses, and for a layout that is empty, has an odd number of numbers, more than MAX_STATIONS
// stations or a number that is not finite or beyond MAX_STATION_COORDINATE. The problem's evaluate() refuses the same
// numbers.
PlacementTrips placement_trips(const std::vector<Point2>& homes, const std::vector<double>& layout);

// A made-up town: homes in [0, size] x [0, size] km, in clusters of uneven size. Each cluster gets at least one home,
// and the first ones tend to be the largest. Clusters can overlap. Coordinates are whole metres, and the same seed
// gives the same town on every platform and compiler (with IEEE 754 doubles, and without options such as -ffast-math).
//
// Throws std::invalid_argument, starting with the field's name, for: no homes or more than MAX_HOMES; no clusters or
// more than homes; a size below 0.001 (one metre) or beyond MAX_HOME_COORDINATE.
std::vector<Point2> make_town(std::size_t homes, std::size_t clusters, double size, Seed seed);

}  // namespace ethorithm

#endif  // ETHORITHM_PROBLEMS_PLACEMENT_HPP
