#ifndef ETHORITHM_PROBLEMS_SIGNAL_SEARCH_HPP
#define ETHORITHM_PROBLEMS_SIGNAL_SEARCH_HPP

#include <cstddef>
#include <vector>

#include "ethorithm/problems/continuous_problem.hpp"
#include "ethorithm/rng.hpp"

namespace ethorithm {

constexpr double MIN_TERRAIN_SIZE = 0.1;  // km
constexpr double MAX_TERRAIN_SIZE = 1e6;  // km
constexpr std::size_t MIN_TERRAIN_CELLS = 16;
constexpr std::size_t MAX_TERRAIN_CELLS = 512;
constexpr std::size_t MAX_RIDGES = 12;
constexpr double MAX_TERRAIN_HEIGHT = 1e5;  // m, up or down
constexpr std::size_t MIN_SIGNAL_FIELD = 2;
constexpr std::size_t MAX_SIGNAL_FIELD = 1024;

// The signal model, see signal_loss_db().
constexpr double ANTENNA_HEIGHT_M = 2.0;            // of both antennas, above their ground
constexpr std::size_t SIGHT_LINE_SAMPLES = 64;      // places between the two antennas where the ground is compared
constexpr double OBSTRUCTION_DB_PER_METRE = 0.02;   // for each metre of ground above the line, at each of those places
constexpr double MAX_OBSTRUCTION_DB = 40.0;

// A square map of size_km x size_km with a height at every corner of cells x cells equal squares. Heights are in
// metres, (cells + 1) * (cells + 1) of them, row by row: the corner at x = i * size_km / cells and
// y = j * size_km / cells has number j * (cells + 1) + i.
//
// You can fill one in yourself. Every function that takes a terrain throws std::invalid_argument, starting with
// "terrain", for: a size_km outside MIN_TERRAIN_SIZE to MAX_TERRAIN_SIZE; cells outside MIN_TERRAIN_CELLS to
// MAX_TERRAIN_CELLS; another number of heights; a height that is not finite or beyond MAX_TERRAIN_HEIGHT.
// terrain_height() and signal_loss_db() look only at the heights they need, so that a single question stays cheap.
struct Terrain {
  double size_km = 0.0;
  std::size_t cells = 0;
  std::vector<double> heights_m;
};

// The height in metres at a place in km, interpolated between the four corners around it (bilinear).
//
// Throws std::invalid_argument, starting with the field's name, for a bad terrain, and for an x_km or y_km that is not
// a number from 0 to size_km: nothing is known about the ground outside the map.
double terrain_height(const Terrain& terrain, double x_km, double y_km);

// A made-up landscape: gentle hills up to 30 m high, and on them `ridges` long ridges of 200 to 450 m, at random places
// and in random directions. Where ridges meet, the higher one counts. ridges = 0 gives open ground, the same hills
// alone. On maps smaller than 4 km all heights shrink with the size, so that slopes do not get steeper.
//
// `cells` changes only how finely the landscape is measured, not the landscape. The same arguments give the same
// heights, to the last bit, on every platform and compiler (with IEEE 754 doubles, and without options such as
// -ffast-math).
//
// Throws std::invalid_argument, starting with the field's name, for: a size_km outside MIN_TERRAIN_SIZE to
// MAX_TERRAIN_SIZE; more than MAX_RIDGES ridges; cells outside MIN_TERRAIN_CELLS to MAX_TERRAIN_CELLS.
Terrain make_terrain(Seed seed, double size_km = 4.0, std::size_t ridges = 3, std::size_t cells = 128);

// How much weaker a phone's signal is at the place (x, y) than one metre from the phone, in dB; lower is better. Places
// are in km. The sum of two parts:
// - distance: 20 * log10(d / 1 m), where d is the straight distance on the map, at least 1 m. Ten times as far away
//   costs 20 dB.
// - obstruction: a straight line joins the two antennas, each ANTENNA_HEIGHT_M above its ground. At SIGHT_LINE_SAMPLES
//   evenly spaced places between them, every metre of ground above the line costs OBSTRUCTION_DB_PER_METRE, up to
//   MAX_OBSTRUCTION_DB in all.
//
// This is a simplified model to search in, not one for planning radio links: it knows no frequency, no reflections and
// no bending of waves around a ridge.
//
// The loss is never below 0, and it is 0 at the phone and up to a metre from it. Exchanging the two places gives the
// same loss, to the last bit.
//
// Throws std::invalid_argument, starting with the field's name, for a bad terrain, and for a phone_x, phone_y, x or y
// that is not a number from 0 to size_km.
double signal_loss_db(const Terrain& terrain, double phone_x, double phone_y, double x, double y);

// "Find the phone": where on the map is the signal strongest? Ridges make places that are better than all around them
// and yet far from the phone.
//
// The problem is called "signal_search" and has 2 dimensions, x and y in km, each from 0 to size_km. Its value is
// signal_loss_db(), to the last bit. known_minimizer() is the phone. The problem keeps its own copy of the terrain.
//
// Throws std::invalid_argument, starting with the field's name, for a bad terrain and for a phone outside the map. So
// does evaluate() for a place outside the map or a NaN; no optimizer of the library asks about one.
ContinuousProblem signal_search_problem(Terrain terrain, double phone_x, double phone_y);

// The loss at n * n places on an even grid over the whole map, to draw it. Row by row: number j * n + i is the loss at
// x = i * size_km / (n - 1) and y = j * size_km / (n - 1), so the outer places are on the map's edge.
//
// Throws std::invalid_argument, starting with the field's name, for a bad terrain, a phone outside the map, and an n
// outside MIN_SIGNAL_FIELD to MAX_SIGNAL_FIELD.
std::vector<double> signal_field(const Terrain& terrain, double phone_x, double phone_y, std::size_t n);

}  // namespace ethorithm

#endif  // ETHORITHM_PROBLEMS_SIGNAL_SEARCH_HPP
