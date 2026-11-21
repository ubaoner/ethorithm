#ifndef ETHORITHM_TESTS_SUPPORT_RANDOM_SEARCH_HPP
#define ETHORITHM_TESTS_SUPPORT_RANDOM_SEARCH_HPP

#include <cstddef>
#include <limits>
#include <string_view>
#include <vector>

#include "ethorithm/optimizer.hpp"

namespace ethorithm {
namespace testing {

// Minimal test double used only to exercise OptimizerBase / Optimizer.
// Each step draws `samples` uniform points in the problem box and keeps the best.
class RandomSearch : public ContinuousOptimizer {
 public:
  std::string_view id() const override { return "random_search"; }
  std::string_view name() const override { return "Random Search"; }
  ParamSchema schema() const override {
    return {{"samples", ParamType::Integer, 1, 1000, 10, "Points sampled per iteration"}};
  }
  std::vector<std::string_view> phases() const override { return {"sample", "update_best"}; }

  Population population() const override {
    require_initialized();
    return population_;
  }

  Solution best() const override {
    require_initialized();
    return best_;
  }

 protected:
  void do_initialize(const ResolvedParams& params) override {
    samples_ = params.integer("samples");
    const std::size_t dims = problem().dimensions();
    population_ = Population{};
    population_.dimensions = dims;
    population_.role_names = {"sample"};
    best_ = Solution{std::vector<double>(dims, 0.0), std::numeric_limits<double>::infinity()};
  }

  void do_step() override {
    const auto& p = problem();
    const std::size_t dims = p.dimensions();
    population_.positions.assign(samples_ * dims, 0.0);
    population_.fitness.assign(samples_, 0.0);
    population_.roles.assign(samples_, 0);
    std::vector<double> x(dims);
    for (std::size_t i = 0; i < samples_; ++i) {
      for (std::size_t d = 0; d < dims; ++d) {
        x[d] = rng().uniform(p.lower()[d], p.upper()[d]);
        population_.positions[i * dims + d] = x[d];
      }
      population_.fitness[i] = p.evaluate(x);
    }
    count_evaluations(samples_);
    announce("sample");

    for (std::size_t i = 0; i < samples_; ++i) {
      if (population_.fitness[i] < best_.fitness) {
        best_.fitness = population_.fitness[i];
        best_.position.assign(population_.positions.begin() + static_cast<std::ptrdiff_t>(i * dims),
                              population_.positions.begin() +
                                  static_cast<std::ptrdiff_t>((i + 1) * dims));
      }
    }
    announce("update_best");
  }

 private:
  void require_initialized() const {
    if (!initialized()) throw std::logic_error("RandomSearch: not initialized");
  }

  std::size_t samples_ = 0;
  Population population_;
  Solution best_{{}, std::numeric_limits<double>::infinity()};
};

}  // namespace testing
}  // namespace ethorithm

#endif  // ETHORITHM_TESTS_SUPPORT_RANDOM_SEARCH_HPP
