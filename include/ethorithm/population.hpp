#ifndef ETHORITHM_POPULATION_HPP
#define ETHORITHM_POPULATION_HPP

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace ethorithm {

enum class ChannelScope { Agent, Global };

// Named, algorithm-specific data attached to a population snapshot.
// Agent scope: data.size() == population.size() * stride. Global: data.size() == stride.
struct Channel {
  std::string name;
  ChannelScope scope = ChannelScope::Agent;
  std::size_t stride = 0;
  std::vector<double> data;
};

// Snapshot of an optimizer's agents.
struct Population {
  std::size_t dimensions = 0;
  std::vector<double> positions;      // size() * dimensions, row-major
  std::vector<double> fitness;        // one per agent
  std::vector<std::uint8_t> roles;    // one per agent, index into role_names
  std::vector<std::string> role_names;
  std::vector<Channel> channels;

  std::size_t size() const { return fitness.size(); }

  // nullptr if absent.
  const Channel* channel(const std::string& name) const {
    for (const auto& c : channels) {
      if (c.name == name) return &c;
    }
    return nullptr;
  }
};

struct Solution {
  std::vector<double> position;
  double fitness = std::numeric_limits<double>::infinity();
};

}  // namespace ethorithm

#endif  // ETHORITHM_POPULATION_HPP
