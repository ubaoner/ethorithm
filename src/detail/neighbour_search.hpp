// Internal: the tour polish on nearest-stop lists, shared by heuristics::local_search and the ant algorithms.
// Not installed and not part of the public API. Costs must be symmetric; callers check.
#ifndef ETHORITHM_DETAIL_NEIGHBOUR_SEARCH_HPP
#define ETHORITHM_DETAIL_NEIGHBOUR_SEARCH_HPP

#include <cstddef>

#include "detail/tour_search.hpp"
#include "ethorithm/heuristics/tsp_heuristics.hpp"

namespace ethorithm {
namespace detail {

// Improves t with 2-opt and Or-opt moves that create a leg from a stop to one of its nearest in `near` (built
// for m.n stops), looking again only around stops whose legs changed, so a second call can still find a move.
// The stop at position 0 stays at position 0; the rest may come back in the opposite direction. A tour whose
// length overflows to infinity is left as it is. Returns the number of moves.
std::size_t local_search(Costs m, const heuristics::NeighbourLists& near, Tour& t,
                         std::size_t* two_opt_moves = nullptr, std::size_t* or_opt_moves = nullptr);

}  // namespace detail
}  // namespace ethorithm

#endif  // ETHORITHM_DETAIL_NEIGHBOUR_SEARCH_HPP
