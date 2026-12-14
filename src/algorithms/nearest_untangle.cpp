#include "ethorithm/algorithms/nearest_untangle.hpp"

#include <stdexcept>

#include "detail/tour_search.hpp"

namespace ethorithm {

ParamSchema NearestUntangle::schema() const {
  return {
      {"start", ParamType::Integer, 0, 10000, 0,
       "Stop the nearest-neighbour tour starts from (taken modulo the number of stops)."},
      {"moves_per_iteration", ParamType::Integer, 1, 100000, 1,
       "Improving moves (2-opt reversals or Or-opt moves) applied per iteration."},
  };
}

std::vector<std::string_view> NearestUntangle::phases() const { return {"untangle"}; }

void NearestUntangle::require_initialized() const {
  if (!initialized()) throw std::logic_error("NearestUntangle: not initialized");
}

Population NearestUntangle::population() const {
  require_initialized();
  const auto& pts = problem().points();
  Population pop;
  pop.dimensions = 2;
  pop.positions = {pts[start_].x, pts[start_].y};
  pop.fitness = {length_};
  pop.roles = {0};
  pop.role_names = {"walker"};
  pop.channels.push_back({"tour", ChannelScope::Agent, n_, std::vector<double>(tour_.begin(), tour_.end())});
  return pop;
}

Solution NearestUntangle::best() const {
  require_initialized();
  return Solution{std::vector<double>(tour_.begin(), tour_.end()), length_};
}

void NearestUntangle::do_initialize(const ResolvedParams& params) {
  const auto& p = problem();
  if (!p.is_symmetric()) throw std::invalid_argument("nearest_untangle needs symmetric costs");
  n_ = p.size();
  start_ = params.integer("start") % n_;
  moves_per_iteration_ = params.integer("moves_per_iteration");
  tour_ = detail::nearest_neighbour(detail::costs_of(p), start_);
  length_ = detail::tour_length(detail::costs_of(p), tour_);
  count_evaluations();
  cursor_ = 0;
  converged_ = false;
}

void NearestUntangle::do_step() {
  announce("untangle");
  const detail::Costs m = detail::costs_of(problem());
  for (std::size_t k = 0; k < moves_per_iteration_ && !converged_; ++k) {
    if (detail::improve_once(m, tour_, cursor_) == detail::Move::None) {
      converged_ = true;
    } else {
      count_evaluations();
    }
  }
  length_ = detail::tour_length(m, tour_);
}

}  // namespace ethorithm
