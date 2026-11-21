#include <ethorithm/ethorithm.hpp>

extern "C" double consumer_plugin_sphere_dimensions() {
  return static_cast<double>(ethorithm::benchmarks::sphere().dimensions());
}
