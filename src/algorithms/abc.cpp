#include "ethorithm/algorithms/abc.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "detail/table_size.hpp"

namespace ethorithm {

namespace {

// Indices into role_names.
constexpr std::uint8_t EMPLOYED = 0;
constexpr std::uint8_t ONLOOKER = 1;
constexpr std::uint8_t SCOUT = 2;

constexpr double NONE = -1.0;  // in move_partner and move_dimension

}  // namespace

ParamSchema Abc::schema() const {
  return {
      {"food_sources", ParamType::Integer, 2, 500, 20,
       "Number of food sources. Each has one employed bee, and there are as many onlookers."},
      {"limit", ParamType::Integer, 1, 1000, 200,
       "Failed moves in a row a food source survives; with more, a scout replaces it."},
  };
}

std::vector<std::string_view> Abc::phases() const { return {"employed", "onlooker", "scout"}; }

void Abc::require_initialized() const {
  if (!initialized()) throw std::logic_error("Abc: not initialized");
}

Population Abc::population() const {
  require_initialized();
  const auto numbers = [](const auto& v) { return std::vector<double>(v.begin(), v.end()); };
  Population pop;
  pop.dimensions = dims_;
  pop.positions = positions_;
  pop.fitness = fitness_;
  pop.roles = roles_;
  pop.role_names = {"employed", "onlooker", "scout"};
  pop.channels.push_back({"source_index", ChannelScope::Agent, 1, numbers(source_index_)});
  pop.channels.push_back({"food_positions", ChannelScope::Global, sources_ * dims_, food_positions_});
  pop.channels.push_back({"food_fitness", ChannelScope::Global, sources_, food_fitness_});
  pop.channels.push_back({"trials", ChannelScope::Global, sources_, numbers(trials_)});
  pop.channels.push_back({"onlooker_shares", ChannelScope::Global, sources_, onlooker_shares_});
  pop.channels.push_back({"move_from", ChannelScope::Agent, dims_, move_from_});
  pop.channels.push_back({"move_from_fitness", ChannelScope::Agent, 1, move_from_fitness_});
  pop.channels.push_back({"move_partner", ChannelScope::Agent, 1, move_partner_});
  pop.channels.push_back({"move_partner_position", ChannelScope::Agent, dims_, move_partner_position_});
  pop.channels.push_back({"move_dimension", ChannelScope::Agent, 1, move_dimension_});
  pop.channels.push_back({"move_kept", ChannelScope::Agent, 1, move_kept_});
  pop.channels.push_back({"move_trials", ChannelScope::Agent, 1, move_trials_});
  return pop;
}

Solution Abc::best() const {
  require_initialized();
  return best_;
}

double Abc::evaluate(const std::vector<double>& x) {
  double fitness = problem().evaluate(x);
  count_evaluations();
  // NaN compares false with everything, so a source that starts on one could never be improved.
  if (std::isnan(fitness)) fitness = std::numeric_limits<double>::infinity();
  // The first point counts even at infinity, so best() is always a point inside the bounds.
  if (best_.position.empty() || fitness < best_.fitness) best_ = Solution{x, fitness};
  return fitness;
}

void Abc::place_bee(std::size_t bee, std::size_t source, const std::vector<double>& x, double fitness) {
  std::copy(x.begin(), x.end(), positions_.begin() + static_cast<std::ptrdiff_t>(bee * dims_));
  fitness_[bee] = fitness;
  source_index_[bee] = source;
}

void Abc::place_source(std::size_t source, const std::vector<double>& x, double fitness) {
  std::copy(x.begin(), x.end(), food_positions_.begin() + static_cast<std::ptrdiff_t>(source * dims_));
  food_fitness_[source] = fitness;
  trials_[source] = 0;
}

std::vector<double> Abc::source_point(std::size_t source) const {
  const auto row = food_positions_.begin() + static_cast<std::ptrdiff_t>(source * dims_);
  return {row, row + static_cast<std::ptrdiff_t>(dims_)};
}

void Abc::record_start(std::size_t bee, const std::vector<double>& from, double fitness) {
  const auto offset = static_cast<std::ptrdiff_t>(bee * dims_);
  std::copy(from.begin(), from.end(), move_from_.begin() + offset);
  std::copy(from.begin(), from.end(), move_partner_position_.begin() + offset);
  move_from_fitness_[bee] = fitness;
  move_partner_[bee] = NONE;
  move_dimension_[bee] = NONE;
}

void Abc::record_partner(std::size_t bee, std::size_t partner, const std::vector<double>& point,
                         std::size_t dimension) {
  std::copy(point.begin(), point.end(), move_partner_position_.begin() + static_cast<std::ptrdiff_t>(bee * dims_));
  move_partner_[bee] = static_cast<double>(partner);
  move_dimension_[bee] = static_cast<double>(dimension);
}

void Abc::record_end(std::size_t bee, bool kept, std::size_t trials) {
  move_kept_[bee] = kept ? 1.0 : 0.0;
  move_trials_[bee] = static_cast<double>(trials);
}

std::vector<double> Abc::random_point() {
  const auto& p = problem();
  std::vector<double> x(dims_);
  for (std::size_t d = 0; d < dims_; ++d) x[d] = rng().uniform(p.lower()[d], p.upper()[d]);
  return x;
}

void Abc::try_move(std::size_t bee, std::size_t source) {
  // One draw per statement: within one expression, their order would be the compiler's choice.
  const std::size_t d = rng().uniform_index(dims_);
  std::size_t partner = rng().uniform_index(sources_ - 1);
  if (partner >= source) ++partner;  // any source but this one
  const double phi = rng().uniform(-1.0, 1.0);

  const std::vector<double> from = source_point(source);
  const std::vector<double> other = source_point(partner);
  std::vector<double> x = from;
  x[d] = std::clamp(x[d] + phi * (x[d] - other[d]), problem().lower()[d], problem().upper()[d]);
  const double fitness = evaluate(x);
  place_bee(bee, source, x, fitness);
  // The record waits for evaluate(): if the objective throws, the bee's row still shows its last move.
  record_start(bee, from, food_fitness_[source]);
  record_partner(bee, partner, other, d);
  const bool kept = fitness < food_fitness_[source];
  if (kept) {
    place_source(source, x, fitness);
  } else {
    ++trials_[source];
  }
  record_end(bee, kept, trials_[source]);
}

void Abc::do_initialize(const ResolvedParams& params) {
  sources_ = params.integer("food_sources");
  limit_ = params.integer("limit");
  dims_ = problem().dimensions();
  detail::check_table("2 * food_sources * dimensions", {2, sources_, dims_}, detail::MAX_COORDINATES);

  food_positions_.assign(sources_ * dims_, 0.0);
  food_fitness_.assign(sources_, 0.0);
  trials_.assign(sources_, 0);
  onlooker_shares_.assign(sources_, 0.0);
  positions_.assign(2 * sources_ * dims_, 0.0);
  fitness_.assign(2 * sources_, 0.0);
  roles_.assign(2 * sources_, EMPLOYED);
  std::fill(roles_.begin() + static_cast<std::ptrdiff_t>(sources_), roles_.end(), ONLOOKER);
  source_index_.assign(2 * sources_, 0);
  move_from_.assign(2 * sources_ * dims_, 0.0);
  move_from_fitness_.assign(2 * sources_, 0.0);
  move_partner_.assign(2 * sources_, NONE);
  move_partner_position_.assign(2 * sources_ * dims_, 0.0);
  move_dimension_.assign(2 * sources_, NONE);
  move_kept_.assign(2 * sources_, 0.0);
  move_trials_.assign(2 * sources_, 0.0);
  best_ = Solution{};
  for (std::size_t i = 0; i < sources_; ++i) {
    const std::vector<double> x = random_point();
    const double fitness = evaluate(x);
    place_source(i, x, fitness);
    for (const std::size_t bee : {i, sources_ + i}) {
      place_bee(bee, i, x, fitness);
      record_start(bee, x, fitness);
    }
  }
}

void Abc::do_step() {
  announce("employed");
  for (std::size_t i = 0; i < sources_; ++i) {
    roles_[i] = EMPLOYED;  // the last step's scout is back at work
    try_move(i, i);
  }

  // Before the announcement, so that an observer sees the shares the onlookers are about to draw by.
  std::vector<double> weights(sources_), cumulative(sources_);
  double total = 0.0;
  for (std::size_t i = 0; i < sources_; ++i) {
    const double f = food_fitness_[i];
    weights[i] = f >= 0.0 ? 1.0 / (1.0 + f) : 1.0 + std::fabs(f);
    total += weights[i];
    cumulative[i] = total;
  }
  const bool usable = total > 0.0 && std::isfinite(total);
  for (std::size_t i = 0; i < sources_; ++i) {
    onlooker_shares_[i] = usable ? weights[i] / total : 1.0 / static_cast<double>(sources_);
  }

  announce("onlooker");
  for (std::size_t i = 0; i < sources_; ++i) {
    std::size_t source = 0;
    if (usable) {
      // Drawn from the running sums, not from the shares, which are rounded.
      // Below the total even if the product rounds up to it, so there is always a source above the draw.
      const double draw = std::min(rng().uniform() * total, std::nextafter(total, 0.0));
      // The first source whose running sum is above the draw; one without weight never is.
      source = static_cast<std::size_t>(std::upper_bound(cumulative.begin(), cumulative.end(), draw) -
                                        cumulative.begin());
    } else {
      source = rng().uniform_index(sources_);
    }
    try_move(sources_ + i, source);
  }

  announce("scout");
  // max_element returns the first of equal ones, so the lowest index wins a tie.
  const auto worn = static_cast<std::size_t>(std::max_element(trials_.begin(), trials_.end()) - trials_.begin());
  if (trials_[worn] > limit_) {
    const std::vector<double> x = random_point();
    const double fitness = evaluate(x);
    record_start(worn, source_point(worn), food_fitness_[worn]);
    place_source(worn, x, fitness);
    record_end(worn, true, trials_[worn]);
    place_bee(worn, worn, x, fitness);
    roles_[worn] = SCOUT;
  }
}

}  // namespace ethorithm
