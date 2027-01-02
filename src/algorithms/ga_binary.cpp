#include "ethorithm/algorithms/ga_binary.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace ethorithm {

namespace {

// Throws unless value is below end; the message starts with `field`.
void check_below(std::size_t value, std::size_t end, const std::string& field) {
  if (value < end) return;
  throw std::invalid_argument(field + " must be from 0 to " + std::to_string(end - 1) + ", not " +
                              std::to_string(value));
}

}  // namespace

ParamSchema GaBinary::schema() const {
  return {
      {"population_size", ParamType::Integer, 2, 1000, 40, "Number of individuals in the population."},
      {"crossover_rate", ParamType::Real, 0.0, 1.0, 0.9,
       "Chance that a child mixes the bits of two parents instead of copying the first."},
      {"mutation_rate", ParamType::Real, -1.0, 1.0, detail::BitBreeding::AUTOMATIC,
       "Chance that each choice of a child flips, from 0 to 1. -1: automatic, 1 / number of choices."},
      {"tournament_size", ParamType::Integer, 2, 10, 3,
       "Individuals drawn for each tournament; the best of them becomes a parent."},
      {"elitism", ParamType::Integer, 0, 10, 1,
       "Number of best individuals that survive unchanged. Must be less than population_size."},
  };
}

std::vector<std::string_view> GaBinary::phases() const {
  return {"selection", "crossover", "mutation", "evaluate", "replacement"};
}

void GaBinary::require_initialized() const {
  if (!initialized()) throw std::logic_error("GaBinary: not initialized");
}

Population GaBinary::population() const {
  require_initialized();
  Population pop;
  pop.dimensions = problem().size();
  // The chromosomes lie one after the other.
  const std::uint8_t* genes = breeding_.chromosome(0);
  pop.positions.assign(genes, genes + breeding_.count() * pop.dimensions);
  breeding_.add_to(pop);
  return pop;
}

Solution GaBinary::best() const {
  require_initialized();
  return best_;
}

double GaBinary::evaluate(const std::uint8_t* chromosome, BinaryProblem::Choices& x) {
  x.assign(chromosome, chromosome + problem().size());
  double fitness = problem().evaluate(x);
  // NaN compares false with everything, so it would break the sort for elites and could win tournaments.
  if (std::isnan(fitness)) fitness = std::numeric_limits<double>::infinity();
  // The first individual counts even at infinity, so best() is always a full set of choices.
  if (best_.position.empty() || fitness < best_.fitness) {
    best_ = Solution{std::vector<double>(x.begin(), x.end()), fitness};
  }
  return fitness;
}

void GaBinary::do_initialize(const ResolvedParams& params) {
  breeding_.initialize(params, problem().size(), 1.0, rng());
  best_ = Solution{};
  BinaryProblem::Choices x;
  for (std::size_t i = 0; i < breeding_.count(); ++i) {
    breeding_.set_fitness(i, evaluate(breeding_.chromosome(i), x));
  }
  count_evaluations(breeding_.count());
}

void GaBinary::do_step() {
  announce("selection");
  breeding_.select(rng());

  announce("crossover");
  breeding_.cross(rng());

  announce("mutation");
  breeding_.mutate(rng());

  evaluate_and_replace();
}

void GaBinary::evaluate_and_replace() {
  announce("evaluate");
  std::vector<double> next_fitness(breeding_.count());
  std::size_t evaluated = 0;
  BinaryProblem::Choices x;
  for (std::size_t i = 0; i < breeding_.count(); ++i) {
    if (breeding_.is_elite_now(i)) {
      next_fitness[i] = breeding_.fitness()[breeding_.first_parent(i)];
    } else {
      next_fitness[i] = evaluate(breeding_.child(i), x);
      ++evaluated;
    }
  }
  count_evaluations(evaluated);

  announce("replacement");
  breeding_.replace(std::move(next_fitness));
}

void GaBinary::breed_from(const std::vector<std::size_t>& picks, bool keep_picks,
                          const std::vector<HandMadeChild>& children) {
  require_initialized();
  const std::size_t count = breeding_.count();
  std::vector<std::size_t> chosen;  // the picks without repeats
  std::vector<bool> seen(count, false);
  for (const std::size_t pick : picks) {
    check_below(pick, count, "picks: each");
    if (!seen[pick]) chosen.push_back(pick);
    seen[pick] = true;
  }
  if (chosen.size() < 2) throw std::invalid_argument("picks: must name at least two different individuals");
  const std::size_t kept = keep_picks ? chosen.size() : 0;
  if (kept >= count) {
    throw std::invalid_argument("keep_picks: " + std::to_string(kept) + " kept picks leave no place for a child");
  }
  if (children.size() > count - kept) {
    throw std::invalid_argument("children: only " + std::to_string(count - kept) + " places for " +
                                std::to_string(children.size()) + " children");
  }
  std::vector<std::size_t> parents, cuts;  // of the hand-made children
  for (std::size_t i = 0; i < children.size(); ++i) {
    const std::string field = "children: number " + std::to_string(i) + ", ";
    check_below(children[i].parent_a, count, field + "parent_a");
    check_below(children[i].parent_b, count, field + "parent_b");
    check_below(children[i].cut, problem().size(), field + "cut");
    parents.push_back(children[i].parent_a);
    parents.push_back(children[i].parent_b);
    cuts.push_back(children[i].cut);
  }

  const Changing changing(*this);
  detail::BitBreeding breeding_before = breeding_;
  Solution best_before = best_;
  const Rng rng_before = rng();
  const std::size_t evaluations_before = evaluations();
  try {
    announce("selection");
    breeding_.select_from(chosen, kept, parents, rng());

    announce("crossover");
    breeding_.cross_from(kept, cuts, rng());

    announce("mutation");
    breeding_.mutate(rng(), kept + children.size());

    evaluate_and_replace();
  } catch (...) {
    // Moves and plain copies: nothing here can throw again.
    breeding_ = std::move(breeding_before);
    best_ = std::move(best_before);
    rng() = rng_before;
    restore_evaluations(evaluations_before);
    throw;
  }
  // Outside the try: an observer that hears the iteration has ended must be able to rely on it.
  end_iteration();
}

BinaryProblem::Choices GaBinary::child_of(std::size_t parent_a, std::size_t parent_b, std::size_t cut) const {
  require_initialized();
  check_below(parent_a, breeding_.count(), "parent_a:");
  check_below(parent_b, breeding_.count(), "parent_b:");
  check_below(cut, problem().size(), "cut:");
  BinaryProblem::Choices child(problem().size());
  breeding_.splice(parent_a, parent_b, cut, child.data());
  return child;
}

}  // namespace ethorithm
