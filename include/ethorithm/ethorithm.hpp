#ifndef ETHORITHM_ETHORITHM_HPP
#define ETHORITHM_ETHORITHM_HPP

// Umbrella header: pulls in every public Ethorithm header.
#include "ethorithm/version.hpp"
#include "ethorithm/rng.hpp"
#include "ethorithm/params.hpp"
#include "ethorithm/population.hpp"
#include "ethorithm/observer.hpp"
#include "ethorithm/optimizer.hpp"
#include "ethorithm/registry.hpp"
#include "ethorithm/problems/continuous_problem.hpp"
#include "ethorithm/problems/benchmarks.hpp"
#include "ethorithm/problems/graph_problem.hpp"
#include "ethorithm/problems/binary_problem.hpp"
#include "ethorithm/problems/knapsack.hpp"
#include "ethorithm/problems/placement.hpp"
#include "ethorithm/problems/tsp.hpp"
#include "ethorithm/problems/tsplib.hpp"
#include "ethorithm/problems/road_network.hpp"
#include "ethorithm/exact/tsp_exact.hpp"
#include "ethorithm/exact/branch_and_bound.hpp"
#include "ethorithm/exact/knapsack_exact.hpp"
#include "ethorithm/heuristics/tsp_heuristics.hpp"
#include "ethorithm/bounds/held_karp_bound.hpp"
#include "ethorithm/algorithms/pso.hpp"
#include "ethorithm/algorithms/aco.hpp"
#include "ethorithm/algorithms/nearest_untangle.hpp"
#include "ethorithm/algorithms/mmas.hpp"
#include "ethorithm/algorithms/ga.hpp"
#include "ethorithm/algorithms/ga_binary.hpp"
#include "ethorithm/algorithms/abc.hpp"

#endif  // ETHORITHM_ETHORITHM_HPP
