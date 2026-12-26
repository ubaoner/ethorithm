#ifndef ETHORITHM_REGISTRY_HPP
#define ETHORITHM_REGISTRY_HPP

#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "ethorithm/optimizer.hpp"

namespace ethorithm {

enum class ProblemKind { Continuous, Graph, Binary };
// Heuristic: classic constructive and local-search methods (baselines for the bio-inspired families).
enum class Family { Evolutionary, Swarm, Ants, Heuristic };

struct AlgorithmInfo {
  std::string id;
  std::string name;
  Family family;
  ProblemKind kind;
};

// All registered algorithms, in a stable order.
std::vector<AlgorithmInfo> algorithms();

// Throw std::invalid_argument on unknown id or an algorithm of another kind.
std::unique_ptr<ContinuousOptimizer> make_continuous(std::string_view id);
std::unique_ptr<GraphOptimizer> make_graph(std::string_view id);
std::unique_ptr<BinaryOptimizer> make_binary(std::string_view id);

}  // namespace ethorithm

#endif  // ETHORITHM_REGISTRY_HPP
