#ifndef ETHORITHM_PROBLEMS_TSPLIB_HPP
#define ETHORITHM_PROBLEMS_TSPLIB_HPP

#include <cstddef>
#include <istream>
#include <string>

#include "ethorithm/problems/graph_problem.hpp"

namespace ethorithm {

// Reads maps in the TSPLIB format, the usual file format for published tour problems.
//
// Supported: TYPE TSP and ATSP; EDGE_WEIGHT_TYPE EUC_2D, CEIL_2D, ATT, GEO and EXPLICIT, the last with
// EDGE_WEIGHT_FORMAT FULL_MATRIX, UPPER_ROW, LOWER_ROW, UPPER_DIAG_ROW or LOWER_DIAG_ROW. Costs are the format's
// own rounded distances, so tour lengths compare with published ones; a stop's cost to itself is 0. Points are the
// file's coordinates as written (GEO: latitude, longitude). EXPLICIT maps take theirs from DISPLAY_DATA_SECTION,
// or else NODE_COORD_SECTION, or else stand on a circle.
//
// Other types, and sections that would change the answer (such as FIXED_EDGES_SECTION), are errors. Unknown
// "KEY: value" lines are ignored.
namespace tsplib {

inline constexpr std::size_t MAX_STOPS = 5000;  // the cost matrix is n*n doubles

// Throws std::invalid_argument naming the field and line.
GraphProblem read(std::istream& in);

// Reads the file at path. Errors, also for a file that cannot be opened, start with the path.
GraphProblem load(const std::string& path);

}  // namespace tsplib
}  // namespace ethorithm

#endif  // ETHORITHM_PROBLEMS_TSPLIB_HPP
