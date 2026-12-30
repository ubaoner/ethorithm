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
// Before the first step nobody has moved yet: employed bee i and onlooker F+i both stand on source i, and trials are 0.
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
  Solution best_;
};

}  // namespace ethorithm

#endif  // ETHORITHM_ALGORITHMS_ABC_HPP
