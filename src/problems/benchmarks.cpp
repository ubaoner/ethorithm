#include "ethorithm/problems/benchmarks.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace ethorithm {
namespace benchmarks {

namespace {

constexpr double PI = 3.14159265358979323846;
constexpr double E = 2.71828182845904523536;

void require_dims(std::size_t dims) {
  if (dims == 0) throw std::invalid_argument("dims must be at least 1");
  if (dims > MAX_DIMS) throw std::invalid_argument("dims must be at most " + std::to_string(MAX_DIMS));
}

ContinuousProblem make(const char* name, std::size_t dims, double lo, double hi, double minimizer,
                       ContinuousProblem::Objective f) {
  require_dims(dims);
  return ContinuousProblem(name, std::vector<double>(dims, lo), std::vector<double>(dims, hi),
                           std::move(f), std::vector<double>(dims, minimizer));
}

}  // namespace

ContinuousProblem sphere(std::size_t dims) {
  return make("sphere", dims, -5.12, 5.12, 0.0, [](const std::vector<double>& x) {
    double s = 0;
    for (double v : x) s += v * v;
    return s;
  });
}

ContinuousProblem rastrigin(std::size_t dims) {
  return make("rastrigin", dims, -5.12, 5.12, 0.0, [](const std::vector<double>& x) {
    double s = 10.0 * static_cast<double>(x.size());
    for (double v : x) s += v * v - 10.0 * std::cos(2.0 * PI * v);
    return s;
  });
}

ContinuousProblem ackley(std::size_t dims) {
  return make("ackley", dims, -5.0, 5.0, 0.0, [](const std::vector<double>& x) {
    const double n = static_cast<double>(x.size());
    double sq = 0, cs = 0;
    for (double v : x) {
      sq += v * v;
      cs += std::cos(2.0 * PI * v);
    }
    return -20.0 * std::exp(-0.2 * std::sqrt(sq / n)) - std::exp(cs / n) + 20.0 + E;
  });
}

ContinuousProblem rosenbrock(std::size_t dims) {
  return make("rosenbrock", dims, -2.048, 2.048, 1.0, [](const std::vector<double>& x) {
    double s = 0;
    for (std::size_t i = 0; i + 1 < x.size(); ++i) {
      const double a = x[i + 1] - x[i] * x[i];
      const double b = 1.0 - x[i];
      s += 100.0 * a * a + b * b;
    }
    return s;
  });
}

ContinuousProblem himmelblau() {
  return ContinuousProblem(
      "himmelblau", {-5.0, -5.0}, {5.0, 5.0},
      [](const std::vector<double>& x) {
        const double a = x[0] * x[0] + x[1] - 11.0;
        const double b = x[0] + x[1] * x[1] - 7.0;
        return a * a + b * b;
      },
      {3.0, 2.0});
}

ContinuousProblem schwefel(std::size_t dims) {
  return make("schwefel", dims, -500.0, 500.0, 420.9687, [](const std::vector<double>& x) {
    double s = 418.9829 * static_cast<double>(x.size());
    for (double v : x) s -= v * std::sin(std::sqrt(std::fabs(v)));
    return s;
  });
}

std::vector<std::string> names() {
  return {"sphere", "rastrigin", "ackley", "rosenbrock", "himmelblau", "schwefel"};
}

ContinuousProblem by_name(const std::string& name, std::size_t dims) {
  require_dims(dims);
  if (name == "sphere") return sphere(dims);
  if (name == "rastrigin") return rastrigin(dims);
  if (name == "ackley") return ackley(dims);
  if (name == "rosenbrock") return rosenbrock(dims);
  if (name == "himmelblau") {
    if (dims != 2) throw std::invalid_argument("himmelblau supports dims == 2 only");
    return himmelblau();
  }
  if (name == "schwefel") return schwefel(dims);
  throw std::invalid_argument("unknown benchmark name: " + name);
}

}  // namespace benchmarks
}  // namespace ethorithm
