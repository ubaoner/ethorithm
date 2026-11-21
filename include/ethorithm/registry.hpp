#ifndef ETHORITHM_REGISTRY_HPP
#define ETHORITHM_REGISTRY_HPP

#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "ethorithm/optimizer.hpp"

namespace ethorithm {

enum class ProblemKind { Continuous, Graph };
enum class Family { Evolutionary, Swarm, Ants };

struct AlgorithmInfo {
  std::string id;
  std::string name;
  Family family;
  ProblemKind kind;
};

// All registered algorithms, in a stable order.
std::vector<AlgorithmInfo> algorithms();

// Throw std::invalid_argument on unknown id or an algorithm of the other kind.
std::unique_ptr<ContinuousOptimizer> make_continuous(std::string_view id);
std::unique_ptr<GraphOptimizer> make_graph(std::string_view id);

}  // namespace ethorithm

#endif  // ETHORITHM_REGISTRY_HPP
