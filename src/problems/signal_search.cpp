#include "ethorithm/problems/signal_search.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

#include "ethorithm/problems/graph_problem.hpp"

namespace ethorithm {

namespace {

constexpr double FULL_RELIEF_SIZE = 4.0;  // km; smaller maps get lower heights
constexpr std::size_t HILL_SQUARES = 4;   // either way; a power of two, so that multiplying by it is exact
constexpr double MAX_HILL = 30.0;         // m

// ---- Checks ----

// All but the heights themselves.
void check_shape(const Terrain& terrain) {
  // Written so that NaN is refused too.
  if (!(terrain.size_km >= MIN_TERRAIN_SIZE && terrain.size_km <= MAX_TERRAIN_SIZE))
    throw std::invalid_argument("terrain must have a size_km between 0.1 and 1000000 km");
  if (terrain.cells < MIN_TERRAIN_CELLS || terrain.cells > MAX_TERRAIN_CELLS)
    throw std::invalid_argument("terrain must have between " + std::to_string(MIN_TERRAIN_CELLS) + " and " +
                                std::to_string(MAX_TERRAIN_CELLS) + " cells");
  const std::size_t corners = (terrain.cells + 1) * (terrain.cells + 1);
  if (terrain.heights_m.size() != corners)
    throw std::invalid_argument("terrain must have (cells + 1) * (cells + 1) heights_m, here " +
                                std::to_string(corners) + ", not " + std::to_string(terrain.heights_m.size()));
}

double checked_height(double metres) {
  if (!(std::fabs(metres) <= MAX_TERRAIN_HEIGHT))  // refuses NaN too
    throw std::invalid_argument("terrain must have finite heights_m, at most 100000 m up or down");
  return metres;
}

void check_terrain(const Terrain& terrain) {
  check_shape(terrain);
  for (const double metres : terrain.heights_m) checked_height(metres);
}

void check_on_map(const char* field, double km, const Terrain& terrain) {
  if (!(km >= 0.0 && km <= terrain.size_km))  // refuses NaN too
    throw std::invalid_argument(std::string(field) + " must be on the map, between 0 and size_km");
}

// ---- The model ----

// For a place on the map. Also checks the heights it reads.
double ground(const Terrain& terrain, double x, double y) {
  const double scale = static_cast<double>(terrain.cells);
  const double column = x / terrain.size_km * scale;
  const double row = y / terrain.size_km * scale;
  // The far edges belong to the last squares.
  const std::size_t i = std::min(static_cast<std::size_t>(column), terrain.cells - 1);
  const std::size_t j = std::min(static_cast<std::size_t>(row), terrain.cells - 1);
  const double right = column - static_cast<double>(i);
  const double up = row - static_cast<double>(j);
  const auto corner = [&terrain](std::size_t column_number, std::size_t row_number) {
    return checked_height(terrain.heights_m[row_number * (terrain.cells + 1) + column_number]);
  };
  const double south = (1.0 - right) * corner(i, j) + right * corner(i + 1, j);
  const double north = (1.0 - right) * corner(i, j + 1) + right * corner(i + 1, j + 1);
  return (1.0 - up) * south + up * north;
}

// For two places on the map.
double loss_between(const Terrain& terrain, Point2 a, Point2 b) {
  // Always from the same end, so that rounding cannot tell the two directions apart.
  if (std::tie(b.x, b.y) < std::tie(a.x, a.y)) std::swap(a, b);
  const double dx = b.x - a.x;
  const double dy = b.y - a.y;
  const double metres = 1000.0 * std::sqrt(dx * dx + dy * dy);
  const double distance_db = 20.0 * std::log10(std::max(metres, 1.0));

  const double from = ground(terrain, a.x, a.y) + ANTENNA_HEIGHT_M;
  const double to = ground(terrain, b.x, b.y) + ANTENNA_HEIGHT_M;
  double above = 0.0;  // metres of ground above the line, over all samples
  for (std::size_t k = 1; k <= SIGHT_LINE_SAMPLES; ++k) {
    const double share = static_cast<double>(k) / static_cast<double>(SIGHT_LINE_SAMPLES + 1);
    // Rounding must not carry the line off the map.
    const double x = std::min(a.x + share * dx, terrain.size_km);
    const double y = std::clamp(a.y + share * dy, 0.0, terrain.size_km);
    above += std::max(0.0, ground(terrain, x, y) - (from + share * (to - from)));
  }
  return distance_db + std::min(OBSTRUCTION_DB_PER_METRE * above, MAX_OBSTRUCTION_DB);
}

}  // namespace

double terrain_height(const Terrain& terrain, double x_km, double y_km) {
  check_shape(terrain);
  check_on_map("x_km", x_km, terrain);
  check_on_map("y_km", y_km, terrain);
  return ground(terrain, x_km, y_km);
}

Terrain make_terrain(Seed seed, double size_km, std::size_t ridges, std::size_t cells) {
  if (!(size_km >= MIN_TERRAIN_SIZE && size_km <= MAX_TERRAIN_SIZE))  // refuses NaN too
    throw std::invalid_argument("size_km must be between 0.1 and 1000000 km");
  if (ridges > MAX_RIDGES) throw std::invalid_argument("ridges must be at most " + std::to_string(MAX_RIDGES));
  if (cells < MIN_TERRAIN_CELLS || cells > MAX_TERRAIN_CELLS)
    throw std::invalid_argument("cells must be between " + std::to_string(MIN_TERRAIN_CELLS) + " and " +
                                std::to_string(MAX_TERRAIN_CELLS));

  // The same terrain on every platform: only operations with one correct result, so no sine or cosine for the
  // directions and no exponential for the slopes. Compilers may turn a * b + c into one rounding instead of two, even
  // across statements. So nothing here adds to a product but std::fma, which always rounds once, unless the product is
  // exact. Rng::uniform(lo, hi) is such a sum too.
  Rng rng(seed);
  const auto between = [&rng](double lo, double hi) { return std::fma(hi - lo, rng.uniform(), lo); };

  // All places and lengths are shares of the map's size. The hills are random heights at the corners of large squares.
  constexpr std::size_t KNOTS = HILL_SQUARES + 1;
  std::array<double, KNOTS * KNOTS> hills{};
  for (double& metres : hills) metres = between(0.0, MAX_HILL);
  struct Ridge {
    Point2 middle;
    Point2 direction;  // of length 1
    double half_length;
    double half_width;
    double metres;
  };
  std::vector<Ridge> chain;
  for (std::size_t r = 0; r < ridges; ++r) {
    Ridge ridge{};
    ridge.middle.x = between(0.15, 0.85);
    ridge.middle.y = between(0.15, 0.85);
    // A random point in a ring around the origin gives a direction; those outside are drawn again.
    double squared = 0.0;
    do {
      ridge.direction.x = between(-1.0, 1.0);
      ridge.direction.y = between(-1.0, 1.0);
      squared = std::fma(ridge.direction.x, ridge.direction.x, ridge.direction.y * ridge.direction.y);
    } while (squared > 1.0 || squared < 0.01);
    const double length = std::sqrt(squared);
    ridge.direction.x /= length;
    ridge.direction.y /= length;
    ridge.half_length = between(0.2, 0.4);
    ridge.half_width = between(0.08, 0.14);
    ridge.metres = between(200.0, 450.0);
    chain.push_back(ridge);
  }

  // Between two corners of the large squares, the hills follow a curve that is level at both.
  struct Step {
    std::size_t knot;
    double share;
  };
  const auto step_at = [](double place) {
    const double knots = place * static_cast<double>(HILL_SQUARES);
    const std::size_t knot = std::min(static_cast<std::size_t>(knots), HILL_SQUARES - 1);
    const double rest = knots - static_cast<double>(knot);
    return Step{knot, rest * rest * std::fma(-2.0, rest, 3.0)};
  };
  const auto blend = [](double from, double to, double share) { return std::fma(to - from, share, from); };

  const double relief = std::min(1.0, size_km / FULL_RELIEF_SIZE);
  Terrain terrain{size_km, cells, {}};
  terrain.heights_m.reserve((cells + 1) * (cells + 1));
  for (std::size_t j = 0; j <= cells; ++j) {
    const double y = static_cast<double>(j) / static_cast<double>(cells);
    const Step up = step_at(y);
    for (std::size_t i = 0; i <= cells; ++i) {
      const double x = static_cast<double>(i) / static_cast<double>(cells);
      const Step right = step_at(x);
      const double* low = &hills[up.knot * KNOTS + right.knot];
      const double* high = low + KNOTS;
      const double hill =
          blend(blend(low[0], low[1], right.share), blend(high[0], high[1], right.share), up.share);
      double metres = hill;
      for (const Ridge& ridge : chain) {
        const double dx = x - ridge.middle.x;
        const double dy = y - ridge.middle.y;
        const double along = std::fma(dx, ridge.direction.x, dy * ridge.direction.y) / ridge.half_length;
        const double across = std::fma(dx, ridge.direction.y, -(dy * ridge.direction.x)) / ridge.half_width;
        const double squared = std::fma(along, along, across * across);
        if (squared >= 1.0) continue;  // beyond the foot of the ridge
        const double slope = 1.0 - squared;
        metres = std::max(metres, std::fma(ridge.metres, slope * slope, hill));
      }
      terrain.heights_m.push_back(relief * metres);
    }
  }
  return terrain;
}

double signal_loss_db(const Terrain& terrain, double phone_x, double phone_y, double x, double y) {
  check_shape(terrain);
  check_on_map("phone_x", phone_x, terrain);
  check_on_map("phone_y", phone_y, terrain);
  check_on_map("x", x, terrain);
  check_on_map("y", y, terrain);
  return loss_between(terrain, {phone_x, phone_y}, {x, y});
}

ContinuousProblem signal_search_problem(Terrain terrain, double phone_x, double phone_y) {
  check_terrain(terrain);
  check_on_map("phone_x", phone_x, terrain);
  check_on_map("phone_y", phone_y, terrain);
  const double size = terrain.size_km;
  // Shared by all copies of the problem, and never changed.
  auto map = std::make_shared<const Terrain>(std::move(terrain));
  return ContinuousProblem(
      "signal_search", {0.0, 0.0}, {size, size},
      [map = std::move(map), phone = Point2{phone_x, phone_y}](const std::vector<double>& place) {
        check_on_map("x", place[0], *map);
        check_on_map("y", place[1], *map);
        return loss_between(*map, phone, {place[0], place[1]});
      },
      {phone_x, phone_y});
}

std::vector<double> signal_field(const Terrain& terrain, double phone_x, double phone_y, std::size_t n) {
  check_terrain(terrain);
  check_on_map("phone_x", phone_x, terrain);
  check_on_map("phone_y", phone_y, terrain);
  if (n < MIN_SIGNAL_FIELD || n > MAX_SIGNAL_FIELD)
    throw std::invalid_argument("n must be between " + std::to_string(MIN_SIGNAL_FIELD) + " and " +
                                std::to_string(MAX_SIGNAL_FIELD));
  const auto place = [&terrain, n](std::size_t i) {
    return std::min(static_cast<double>(i) * terrain.size_km / static_cast<double>(n - 1), terrain.size_km);
  };
  std::vector<double> field;
  field.reserve(n * n);
  for (std::size_t j = 0; j < n; ++j) {
    for (std::size_t i = 0; i < n; ++i)
      field.push_back(loss_between(terrain, {phone_x, phone_y}, {place(i), place(j)}));
  }
  return field;
}

}  // namespace ethorithm
