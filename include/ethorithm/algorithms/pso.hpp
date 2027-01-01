#ifndef ETHORITHM_ALGORITHMS_PSO_HPP
#define ETHORITHM_ALGORITHMS_PSO_HPP

#include <cstddef>
#include <string_view>
#include <vector>

#include "ethorithm/optimizer.hpp"

namespace ethorithm {

// Particle Swarm Optimization (global-best topology).
//
// population().fitness shows a NaN objective value as it came, unlike ga and abc, which show +infinity. A NaN never
// becomes a personal best or best(). Until the first finite value is found, best() is the first particle's starting
// point with fitness +infinity.
//
// initialize() throws std::invalid_argument for bounds so wide (around 1e308) that the pulls of a particle could
// overflow and cancel out.
class Pso final : public ContinuousOptimizer {
 public:
  std::string_view id() const override { return "pso"; }
  std::string_view name() const override { return "Particle Swarm Optimization"; }
  ParamSchema schema() const override;
  std::vector<std::string_view> phases() const override;
  Population population() const override;
  Solution best() const override;

 protected:
  void do_initialize(const ResolvedParams& params) override;
  void do_step() override;
  void on_explain_changed() override;

 private:
  void require_initialized() const;
  void reset_explain_storage();

  std::size_t count_ = 0;
  std::size_t dims_ = 0;
  double inertia_ = 0.0;
  double cognitive_ = 0.0;
  double social_ = 0.0;
  std::vector<double> max_velocity_;
  std::vector<double> positions_;
  std::vector<double> velocities_;
  std::vector<double> fitness_;
  std::vector<double> personal_best_;
  std::vector<double> personal_best_fitness_;
  Solution global_best_{{}, 0.0};
  // Explain storage (count_ * dims_ each); empty while explain is off.
  std::vector<double> explain_momentum_;
  std::vector<double> explain_cognitive_;
  std::vector<double> explain_social_;
  std::vector<double> explain_clamped_;
};

}  // namespace ethorithm

#endif  // ETHORITHM_ALGORITHMS_PSO_HPP
