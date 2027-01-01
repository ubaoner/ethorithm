#include "ethorithm/exact/branch_and_bound.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "detail/tour_search.hpp"

namespace ethorithm {
namespace exact {

namespace {
constexpr std::size_t ROOT_ITERATIONS = 1000;
constexpr std::size_t NODE_ITERATIONS = 50;
constexpr const char* WHO = "branch-and-bound";
constexpr double PRUNE_TOLERANCE = 1e-9;  // relative: a tour must beat the best by more than this

struct DisjointSets {
  std::vector<std::size_t> parent;
  std::vector<std::size_t> size;
  explicit DisjointSets(std::size_t n) : parent(n), size(n, 1) { std::iota(parent.begin(), parent.end(), 0); }
  std::size_t find(std::size_t x) {
    while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  }
};
}  // namespace

BranchAndBound::BranchAndBound(const GraphProblem& p, Tour upper_bound_tour)
    : n_(p.size()), cost_(p.costs()), best_(std::move(upper_bound_tour)),
      root_bound_(-std::numeric_limits<double>::infinity()) {
  if (!p.is_symmetric()) throw std::invalid_argument("branch-and-bound needs symmetric costs");
  detail::check_permutation(n_, best_);
  std::vector<double> capped = detail::cap_costs({n_, cost_.data()});
  if (!capped.empty()) {
    real_cost_ = std::move(cost_);
    cost_ = std::move(capped);
  }
  detail::check_tree_cost({n_, cost_.data()}, WHO);
  cheapest_leg_ = detail::cheapest_leg({n_, cost_.data()});
  detail::rotate_to(best_, 0);
  best_length_ = length(best_);
  base_.assign(n_ * n_, 0);
  for (std::size_t i = 0; i < n_; ++i) base_[i * n_ + i] = -1;
}

double BranchAndBound::length(const Tour& t) const {
  return detail::tour_length({n_, real_cost_.empty() ? cost_.data() : real_cost_.data()}, t);
}

double BranchAndBound::lower_bound() const {
  if (done_) return best_length_;
  if (!started_) return 0.0;  // the stack is still empty, which would read as "nothing left to search"
  double lb = std::min(best_length_, detail::MAX_TREE_COST);  // above that, nothing was searched for
  for (const Node& node : stack_) lb = std::min(lb, node.bound);
  return std::max(root_bound_, std::min(lb, best_length_));
}

void BranchAndBound::offer(Tour t) {
  detail::rotate_to(t, 0);
  const double offered = length(t);
  if (offered < best_length_) {
    best_length_ = offered;
    best_ = std::move(t);
  }
}

bool BranchAndBound::apply(const std::vector<Fix>& fixes, std::vector<signed char>& fix) const {
  const std::size_t n = n_;
  auto set = [&](std::size_t a, std::size_t b, signed char s) {
    fix[a * n + b] = s;
    fix[b * n + a] = s;
  };
  for (const Fix& f : fixes) {
    const signed char cur = fix[f.a * n + f.b];
    if (cur != 0 && cur != f.state) return false;  // forced and excluded at once
    set(f.a, f.b, f.state);
  }
  std::vector<int> forced(n);
  for (bool changed = true; changed;) {
    changed = false;
    // Degree rules: at most 2 forced legs, at least 2 allowed ones; saturate when the count is reached.
    for (std::size_t i = 0; i < n; ++i) {
      int f = 0;
      int open = 0;
      for (std::size_t j = 0; j < n; ++j) {
        const signed char s = fix[i * n + j];
        f += s > 0;
        open += s >= 0;
      }
      if (f > 2 || open < 2) return false;
      if (f == 2 && open > 2) {
        for (std::size_t j = 0; j < n; ++j)
          if (fix[i * n + j] == 0) set(i, j, -1);
        changed = true;
      } else if (open == 2 && f < 2) {
        for (std::size_t j = 0; j < n; ++j)
          if (fix[i * n + j] == 0) set(i, j, 1);
        changed = true;
      }
    }
    if (changed) continue;
    // Forced legs form paths: a cycle shorter than the tour is infeasible, and the leg that would close a
    // path early is excluded.
    DisjointSets sets(n);
    std::size_t forced_edges = 0;
    std::fill(forced.begin(), forced.end(), 0);
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = i + 1; j < n; ++j) {
        if (fix[i * n + j] <= 0) continue;
        ++forced_edges;
        ++forced[i];
        ++forced[j];
        const std::size_t a = sets.find(i);
        const std::size_t b = sets.find(j);
        if (a == b) {
          if (sets.size[a] < n) return false;
          continue;
        }
        if (sets.size[a] < sets.size[b]) {
          sets.parent[a] = b;
          sets.size[b] += sets.size[a];
        } else {
          sets.parent[b] = a;
          sets.size[a] += sets.size[b];
        }
      }
    }
    if (forced_edges == 0) break;
    // Endpoints of each path (forced degree 1), grouped by component.
    std::vector<std::size_t> end_a(n, n);
    std::vector<std::size_t> end_b(n, n);
    for (std::size_t i = 0; i < n; ++i) {
      if (forced[i] != 1) continue;
      const std::size_t r = sets.find(i);
      if (end_a[r] == n) end_a[r] = i;
      else end_b[r] = i;
    }
    for (std::size_t r = 0; r < n; ++r) {
      // Two stops joined by one forced leg: closing them would reuse that leg, so nothing to exclude.
      if (end_a[r] == n || end_b[r] == n || sets.size[r] >= n || sets.size[r] == 2) continue;
      if (fix[end_a[r] * n + end_b[r]] == 0) {
        set(end_a[r], end_b[r], -1);
        changed = true;
      } else if (fix[end_a[r] * n + end_b[r]] > 0) {
        return false;
      }
    }
  }
  return true;
}

void BranchAndBound::root() {
  Node node{{}, std::vector<double>(n_, 0.0), -std::numeric_limits<double>::infinity()};
  expand(std::move(node));
}

void BranchAndBound::expand(Node node) {
  ++nodes_;
  const std::size_t n = n_;
  const detail::Costs m{n, cost_.data()};
  const bool is_root = nodes_ == 1;
  std::vector<signed char> fix = base_;
  if (!apply(node.fixes, fix)) return;
  detail::AscentResult r = detail::ascend(m, node.pi, &fix, best_length_, is_root ? ROOT_ITERATIONS : NODE_ITERATIONS,
                                          is_root ? 2.0 : 1.0, cheapest_leg_);
  if (!std::isfinite(r.bound)) return;  // the fixings allow no tour
  const double lb = std::max(node.bound, r.bound);
  if (is_root) root_bound_ = r.bound;
  if (r.tour) {
    offer(detail::tour_from_tree(n, r.tree));
    return;
  }
  const double prune_at = best_length_ - PRUNE_TOLERANCE * best_length_;
  if (lb >= prune_at) return;

  auto weight = [&](std::size_t i, std::size_t j) { return m(i, j) + node.pi[i] + node.pi[j]; };

  if (is_root) {
    // Reduced costs: a leg whose cheapest 1-tree already exceeds the best tour can never be in a better tour.
    const double limit = best_length_ + PRUNE_TOLERANCE * best_length_;
    std::vector<std::vector<std::size_t>> adj(n);
    std::vector<char> in_tree(n * n, 0);
    for (std::size_t k = 0; k + 2 < r.tree.edges.size(); ++k) {
      const auto [a, b] = r.tree.edges[k];
      adj[a].push_back(b);
      adj[b].push_back(a);
      in_tree[a * n + b] = in_tree[b * n + a] = 1;
    }
    std::vector<double> path_max(n);
    std::vector<std::size_t> stack;
    std::vector<std::size_t> from(n);
    for (std::size_t s = 1; s < n; ++s) {
      std::fill(path_max.begin(), path_max.end(), -std::numeric_limits<double>::infinity());
      std::fill(from.begin(), from.end(), n);
      stack.assign(1, s);
      from[s] = s;
      while (!stack.empty()) {
        const std::size_t u = stack.back();
        stack.pop_back();
        for (std::size_t v : adj[u]) {
          if (from[v] != n) continue;
          from[v] = u;
          path_max[v] = std::max(u == s ? -std::numeric_limits<double>::infinity() : path_max[u], weight(u, v));
          stack.push_back(v);
        }
      }
      for (std::size_t t = s + 1; t < n; ++t) {
        if (in_tree[s * n + t] || base_[s * n + t] != 0) continue;
        if (r.bound + weight(s, t) - path_max[t] > limit) base_[s * n + t] = base_[t * n + s] = -1;
      }
    }
    const auto [z1, a1] = r.tree.edges[n - 2];
    const auto [z2, a2] = r.tree.edges[n - 1];
    (void)z1;
    (void)z2;
    const double second = std::max(weight(0, a1), weight(0, a2));
    for (std::size_t j = 1; j < n; ++j) {
      if (j == a1 || j == a2 || base_[j] != 0) continue;
      if (r.bound + weight(0, j) - second > limit) base_[j] = base_[j * n] = -1;
    }
  }

  // Branch at the stop of highest degree (lowest index on ties).
  std::size_t v = n;
  int degree = 2;
  for (std::size_t i = 0; i < n; ++i) {
    if (r.tree.degree[i] > degree) {
      degree = r.tree.degree[i];
      v = i;
    }
  }
  if (v == n) return;
  std::vector<std::size_t> free_legs;
  int forced_at_v = 0;
  for (const auto& [a, b] : r.tree.edges) {
    if (a != v && b != v) continue;
    const std::size_t o = a == v ? b : a;
    if (fix[v * n + o] == 0) free_legs.push_back(o);
  }
  for (std::size_t j = 0; j < n; ++j) forced_at_v += fix[v * n + j] > 0;
  // The dearest legs first: dropping them is most likely to raise the bound.
  std::stable_sort(free_legs.begin(), free_legs.end(),
                   [&](std::size_t x, std::size_t y) { return weight(v, x) > weight(v, y); });
  if (free_legs.empty()) return;

  auto child = [&](std::initializer_list<Fix> extra) {
    Node c{node.fixes, node.pi, lb};
    c.fixes.insert(c.fixes.end(), extra.begin(), extra.end());
    return c;
  };
  const std::size_t e1 = free_legs[0];
  std::vector<Node> children;
  if (forced_at_v == 0 && free_legs.size() >= 2) {
    const std::size_t e2 = free_legs[1];
    children.push_back(child({{v, e1, -1}}));
    children.push_back(child({{v, e1, 1}, {v, e2, -1}}));
    children.push_back(child({{v, e1, 1}, {v, e2, 1}}));
  } else {
    children.push_back(child({{v, e1, -1}}));
    children.push_back(child({{v, e1, 1}}));
  }
  // Depth-first: the first child is explored first.
  for (auto it = children.rbegin(); it != children.rend(); ++it) stack_.push_back(std::move(*it));
}

void BranchAndBound::run(std::size_t max_nodes) {
  if (done_ || max_nodes == 0) return;
  std::size_t budget = max_nodes;
  if (!started_) {
    started_ = true;
    root();
    --budget;
  }
  while (budget > 0 && !stack_.empty()) {
    Node node = std::move(stack_.back());
    stack_.pop_back();
    if (node.bound >= best_length_ - PRUNE_TOLERANCE * best_length_) continue;  // a better tour appeared
    expand(std::move(node));
    --budget;
  }
  if (!stack_.empty()) return;
  // No tour is shorter with capped costs. That proves this one only if it has no capped leg.
  if (best_length_ > detail::MAX_TREE_COST) detail::refuse_tree_cost(WHO);
  done_ = true;
}

}  // namespace exact
}  // namespace ethorithm
