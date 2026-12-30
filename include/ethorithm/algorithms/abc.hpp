#ifndef ETHORITHM_ALGORITHMS_ABC_HPP
#define ETHORITHM_ALGORITHMS_ABC_HPP

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include "ethorithm/optimizer.hpp"

namespace ethorithm {

// Artificial Bee Colony: F = food_sources points are kept as food sources, and two bees per source look for better
// ones nearby. Every bee makes one move per step. It takes the point x of a source i, draws one dimension j, another
// source k and phi in [-1, 1], and tries x_j + phi * (x_j - x_kj), clamped to the bounds. If that point is better, it
// becomes the source and the source's trials go back to 0. Otherwise, also when it is equally good, the source stays
// and its trials go up by 1. Bees move one after another, so a move already sees the sources the moves before it
// improved.
//
//   employed  Employed bee i tries a move from source i.
//   onlooker  Each onlooker picks a source by roulette and tries a move from it. A source with objective value f
//             weighs 1 / (1 + f) if f >= 0, else 1 + |f|. As in the standard algorithm, the weights are fixed when
//             the phase starts: what the onlookers find changes them only in the next step. If the total is 0 or not
//             finite, all sources are equally likely.
//   scout     The source with the most trials (ties: the lowest index) is abandoned if it has more than `limit`:
//             it moves to a uniform random point with trials 0, even if it held the best value found so far. best()
//             keeps that value.
//
// A NaN objective value counts as +infinity.
//
// population() has 2F agents: rows 0 to F-1 are the employed bees, F to 2F-1 the onlookers. A bee's position and
// fitness are those of the point it last evaluated, whether or not that point was kept. If a source was abandoned,
// its employed bee has role "scout" until the next step's employed phase has run, and its position is the random
// point it found, which is the source's new place. At most one bee is a scout.
//
// These channels are always there, with or without explain recording:
//   "source_index"    agent, 1: the source the bee last worked on. For employed bees and the scout, their own row.
//   "food_positions"  global, F * dimensions: the points of the sources, source after source.
//   "food_fitness"    global, F: the objective value of each source, lower is better. Not the roulette weight.
//   "trials"          global, F: failed moves of each source since it last improved or was abandoned.
//   "onlooker_shares" global, F: each source's share of the onlookers' roulette, as set when the last `onlooker` phase
//                     started; adds up to 1 (within rounding). All 0 before the first.
//
// and these, which record each bee's last move. The point it tried is its position, the source its "source_index":
//   "move_from"              agent, dimensions: the source's point just before the move.
//   "move_from_fitness"      agent, 1: the source's objective value then.
//   "move_partner"           agent, 1: the other source used; -1 if none.
//   "move_partner_position"  agent, dimensions: that source's point then; without a partner, the same as "move_from".
//   "move_dimension"         agent, 1: the dimension drawn to be changed; -1 if none.
//   "move_kept"              agent, 1: 1 if the source moved to the point tried, else 0.
//   "move_trials"            agent, 1: the source's trials right after the move.
// The scout's row is overwritten when it lands: "move_from" is the abandoned point, partner and dimension are -1, kept
// is 1 and trials 0. Clamping can leave the point tried equal to "move_from", also in the dimension drawn.
//
// Before the first step nobody has moved yet: employed bee i and onlooker F+i both stand on source i, and trials are 0.
// "move_from" is then the bee's own point, with partner and dimension -1, kept 0 and trials 0.
//
// During a step everything is up to date at the start of each phase, best() included: at `employed` an observer sees
// the end of the last step, at `onlooker` the employed bees' moves as well, and at `scout` also those of the
// onlookers, which until then show their last step's move. The scout appears only once `scout` has run. An onlooker
// that worked on the abandoned source still names it in "source_index", although that source is elsewhere by then.
class Abc final : public ContinuousOptimizer {
 public:
  std::string_view id() const override { return "abc"; }
  std::string_view name() const override { return "Artificial Bee Colony"; }
  ParamSchema schema() const override;
  std::vector<std::string_view> phases() const override;
  Population population() const override;
  Solution best() const override;

 protected:
  void do_initialize(const ResolvedParams& params) override;
  void do_step() override;

 private:
  void require_initialized() const;
  // Evaluates x and updates best_. Returns the fitness, never NaN.
  double evaluate(const std::vector<double>& x);
  void place_bee(std::size_t bee, std::size_t source, const std::vector<double>& x, double fitness);
  // Moves a source to a new point with trials 0.
  void place_source(std::size_t source, const std::vector<double>& x, double fitness);
  std::vector<double> source_point(std::size_t source) const;
  // The record of a move: where it starts, without a partner; the partner; how it ended.
  void record_start(std::size_t bee, const std::vector<double>& from, double fitness);
  void record_partner(std::size_t bee, std::size_t partner, const std::vector<double>& point, std::size_t dimension);
  void record_end(std::size_t bee, bool kept, std::size_t trials);
  std::vector<double> random_point();
  void try_move(std::size_t bee, std::size_t source);

  std::size_t sources_ = 0;
  std::size_t dims_ = 0;
  std::size_t limit_ = 0;
  std::vector<double> food_positions_;  // sources * dims
  std::vector<double> food_fitness_;    // sources
  std::vector<std::size_t> trials_;     // sources
  std::vector<double> onlooker_shares_;  // sources
  std::vector<double> positions_;       // 2 * sources * dims
  std::vector<double> fitness_;         // 2 * sources
  std::vector<std::uint8_t> roles_;     // 2 * sources
  std::vector<std::size_t> source_index_;  // 2 * sources
  // The move_* channels, 2 * sources rows each.
  std::vector<double> move_from_;
  std::vector<double> move_from_fitness_;
  std::vector<double> move_partner_;
  std::vector<double> move_partner_position_;
  std::vector<double> move_dimension_;
  std::vector<double> move_kept_;
  std::vector<double> move_trials_;
  Solution best_;
};

}  // namespace ethorithm

#endif  // ETHORITHM_ALGORITHMS_ABC_HPP
