#include "ethorithm/registry.hpp"

#include <stdexcept>
#include <string>

#include "ethorithm/algorithms/abc.hpp"
#include "ethorithm/algorithms/aco.hpp"
#include "ethorithm/algorithms/ga.hpp"
#include "ethorithm/algorithms/ga_binary.hpp"
#include "ethorithm/algorithms/mmas.hpp"
#include "ethorithm/algorithms/nearest_untangle.hpp"
#include "ethorithm/algorithms/pso.hpp"

namespace ethorithm {

std::vector<AlgorithmInfo> algorithms() {
  return {
      {"pso", "Particle Swarm Optimization", Family::Swarm, ProblemKind::Continuous},
      {"aco", "Ant Colony Optimization", Family::Ants, ProblemKind::Graph},
      {"nearest_untangle", "Nearest Neighbour + Local Search", Family::Heuristic, ProblemKind::Graph},
      {"mmas", "MAX-MIN Ant System", Family::Ants, ProblemKind::Graph},
      {"ga", "Genetic Algorithm", Family::Evolutionary, ProblemKind::Continuous},
      {"abc", "Artificial Bee Colony", Family::Swarm, ProblemKind::Continuous},
      {"ga_binary", "Genetic Algorithm (yes/no)", Family::Evolutionary, ProblemKind::Binary},
  };
}

std::unique_ptr<ContinuousOptimizer> make_continuous(std::string_view id) {
  if (id == "pso") return std::make_unique<Pso>();
  if (id == "ga") return std::make_unique<Ga>();
  if (id == "abc") return std::make_unique<Abc>();
  for (const auto& a : algorithms()) {
    if (a.id == id) {
      throw std::invalid_argument("registry: algorithm '" + std::string(id) +
                                  "' is not a continuous optimizer");
    }
  }
  throw std::invalid_argument("registry: unknown algorithm id '" + std::string(id) + "'");
}

std::unique_ptr<GraphOptimizer> make_graph(std::string_view id) {
  if (id == "aco") return std::make_unique<Aco>();
  if (id == "nearest_untangle") return std::make_unique<NearestUntangle>();
  if (id == "mmas") return std::make_unique<Mmas>();
  for (const auto& a : algorithms()) {
    if (a.id == id) {
      throw std::invalid_argument("registry: algorithm '" + std::string(id) +
                                  "' is not a graph optimizer");
    }
  }
  throw std::invalid_argument("registry: unknown algorithm id '" + std::string(id) + "'");
}

std::unique_ptr<BinaryOptimizer> make_binary(std::string_view id) {
  if (id == "ga_binary") return std::make_unique<GaBinary>();
  for (const auto& a : algorithms()) {
    if (a.id == id) {
      throw std::invalid_argument("registry: algorithm '" + std::string(id) +
                                  "' is not a binary optimizer");
    }
  }
  throw std::invalid_argument("registry: unknown algorithm id '" + std::string(id) + "'");
}

}  // namespace ethorithm
