// libFuzzer target for tsplib::read: any bytes must give a map or std::invalid_argument. Anything else, such as
// another exception or a sanitizer report, stops the run. See CONTRIBUTING.md.
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <sstream>
#include <stdexcept>
#include <string>

#include "ethorithm/problems/tsplib.hpp"

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
  std::istringstream in(std::string(reinterpret_cast<const char*>(data), size));
  try {
    const ethorithm::GraphProblem map = ethorithm::tsplib::read(in);
    if (map.size() < 3 || map.size() > ethorithm::tsplib::MAX_STOPS) std::abort();
  } catch (const std::invalid_argument&) {
    // The documented answer to a damaged file.
  }
  return 0;
}
