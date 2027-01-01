#include "ethorithm/heuristics/tsp_heuristics.hpp"

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "detail/neighbour_search.hpp"
#include "detail/tour_search.hpp"
#include "ethorithm/detail/checkpoint.hpp"

namespace ethorithm {
namespace heuristics {

namespace {

void require_symmetric(const GraphProblem& p) {
  if (!p.is_symmetric()) throw std::invalid_argument("tour heuristics need symmetric costs");
}

void prepare(const GraphProblem& p, Tour& tour) {
  require_symmetric(p);
  detail::check_permutation(p.size(), tour);
  detail::rotate_to(tour, 0);
}

void add_stats(LocalSearchStats* stats, std::size_t two_opt, std::size_t or_opt) {
  if (!stats) return;
  stats->two_opt_moves += two_opt;
  stats->or_opt_moves += or_opt;
}

// Random start, then a uniform pick among the (up to) 3 closest unvisited stops (ties: lower index first).
Tour randomised_nearest_neighbour(detail::Costs m, Rng& rng) {
  const std::size_t n = m.n;
  std::vector<bool> used(n, false);
  Tour t;
  t.reserve(n);
  const std::size_t start = rng.uniform_index(n);
  t.push_back(start);
  used[start] = true;
  std::vector<std::size_t> closest;
  while (t.size() < n) {
    const std::size_t from = t.back();
    closest.clear();
    for (std::size_t j = 0; j < n; ++j) {
      if (used[j]) continue;
      // Keep the 3 closest in order (stable for ties).
      auto pos = closest.begin();
      while (pos != closest.end() && m(from, *pos) <= m(from, j)) ++pos;
      closest.insert(pos, j);
      if (closest.size() > 3) closest.pop_back();
    }
    const std::size_t next = closest[rng.uniform_index(closest.size())];
    used[next] = true;
    t.push_back(next);
  }
  return t;
}

}  // namespace

Tour nearest_neighbour(const GraphProblem& p, std::size_t start) {
  require_symmetric(p);
  if (start >= p.size()) throw std::out_of_range("nearest_neighbour: start out of range");
  return detail::nearest_neighbour(detail::costs_of(p), start);
}

void two_opt(const GraphProblem& p, Tour& tour, LocalSearchStats* stats) {
  prepare(p, tour);
  std::size_t cursor = 0;
  std::size_t moves = 0;
  while (detail::two_opt_move(detail::costs_of(p), tour, cursor)) ++moves;
  add_stats(stats, moves, 0);
}

void or_opt(const GraphProblem& p, Tour& tour, LocalSearchStats* stats) {
  prepare(p, tour);
  std::size_t moves = 0;
  while (detail::or_opt_move(detail::costs_of(p), tour)) ++moves;
  add_stats(stats, 0, moves);
}

void local_search(const GraphProblem& p, Tour& tour, LocalSearchStats* stats) {
  prepare(p, tour);
  std::size_t two = 0;
  std::size_t orr = 0;
  detail::local_search(detail::costs_of(p), tour, &two, &orr);
  add_stats(stats, two, orr);
}

NeighbourLists::NeighbourLists(const GraphProblem& p, std::size_t k) : n_(p.size()), k_(std::min(k, n_ - 1)) {
  if (k == 0) throw std::invalid_argument("k: a neighbour list needs at least 1 stop");
  require_symmetric(p);
  const detail::Costs m = detail::costs_of(p);
  flat_.reserve(n_ * k_);
  std::vector<std::size_t> others;
  for (std::size_t i = 0; i < n_; ++i) {
    detail::checkpoint();
    others.clear();
    for (std::size_t j = 0; j < n_; ++j) {
      if (j != i) others.push_back(j);
    }
    const auto end = others.begin() + static_cast<std::ptrdiff_t>(k_);
    std::partial_sort(others.begin(), end, others.end(), [&](std::size_t a, std::size_t b) {
      return m(i, a) != m(i, b) ? m(i, a) < m(i, b) : a < b;
    });
    flat_.insert(flat_.end(), others.begin(), end);
  }
}

const std::size_t* NeighbourLists::of(std::size_t stop) const {
  if (stop >= n_) throw std::out_of_range("NeighbourLists: stop out of range");
  return flat_.data() + stop * k_;
}

void local_search(const GraphProblem& p, const NeighbourLists& near, Tour& tour, LocalSearchStats* stats) {
  if (near.stops() != p.size())
    throw std::invalid_argument("near: the lists were built for a different number of stops");
  prepare(p, tour);
  std::size_t two = 0;
  std::size_t orr = 0;
  detail::local_search(detail::costs_of(p), near, tour, &two, &orr);
  add_stats(stats, two, orr);
}

MultiStart::MultiStart(const GraphProblem& p, Seed seed)
    : problem_(p), rng_(seed), best_length_(std::numeric_limits<double>::infinity()) {
  require_symmetric(problem_);
}

void MultiStart::run(std::size_t restarts) {
  const detail::Costs m = detail::costs_of(problem_);
  const std::size_t n = problem_.size();
  for (std::size_t k = 0; k < restarts; ++k) {
    const std::size_t index = restarts_++;
    Tour t;
    if (index == 0) {
      t = detail::nearest_neighbour(m, 0);
    } else if (index % 2 == 1) {
      t = randomised_nearest_neighbour(m, rng_);
    } else {
      t.resize(n);
      std::iota(t.begin(), t.end(), std::size_t{0});
      for (std::size_t i = n - 1; i > 0; --i) std::swap(t[i], t[rng_.uniform_index(i + 1)]);
    }
    detail::rotate_to(t, 0);
    detail::local_search(m, t);
    const double length = detail::tour_length(m, t);
    // The first tour counts even when its length overflows to infinity, so there is always a best one.
    if (best_.empty() || length < best_length_) {
      best_length_ = length;
      best_ = std::move(t);
    }
  }
}

const Tour& MultiStart::best_tour() const {
  if (restarts_ == 0) throw std::logic_error("MultiStart: run at least one restart first");
  return best_;
}

double MultiStart::best_length() const { return best_length_; }

}  // namespace heuristics
}  // namespace ethorithm
