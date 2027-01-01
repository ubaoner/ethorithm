#include "detail/tour_search.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "ethorithm/detail/checkpoint.hpp"

namespace ethorithm {
namespace detail {

double tour_length(Costs m, const Tour& t) {
  double total = 0.0;
  const std::size_t n = t.size();
  for (std::size_t k = 0; k < n; ++k) total += m(t[k], t[(k + 1) % n]);
  return total;
}

void check_permutation(std::size_t n, const Tour& t) {
  if (t.size() != n) throw std::invalid_argument("tour: must visit every stop exactly once");
  std::vector<bool> seen(n, false);
  for (std::size_t c : t) {
    if (c >= n || seen[c]) throw std::invalid_argument("tour: not a permutation of the stops");
    seen[c] = true;
  }
}

void rotate_to(Tour& t, std::size_t first) {
  const auto it = std::find(t.begin(), t.end(), first);
  if (it != t.end()) std::rotate(t.begin(), it, t.end());
}

Tour nearest_neighbour(Costs m, std::size_t start) {
  const std::size_t n = m.n;
  std::vector<bool> used(n, false);
  Tour t;
  t.reserve(n);
  t.push_back(start);
  used[start] = true;
  while (t.size() < n) {
    const std::size_t from = t.back();
    std::size_t best = n;
    double best_cost = std::numeric_limits<double>::infinity();
    for (std::size_t j = 0; j < n; ++j) {
      if (used[j]) continue;
      if (best == n || m(from, j) < best_cost) {
        best = j;
        best_cost = m(from, j);
      }
    }
    used[best] = true;
    t.push_back(best);
  }
  return t;
}

bool two_opt_move(Costs m, Tour& t, std::size_t& cursor) {
  const std::size_t n = t.size();
  if (n < 4) return false;
  const double eps = 1e-9 * tour_length(m, t);
  const std::size_t rows = n - 1;  // i in [0, n-2]
  for (std::size_t step = 0; step < rows; ++step) {
    const std::size_t i = (cursor + step) % rows;
    const std::size_t a = t[i];
    const std::size_t b = t[i + 1];
    const double ab = m(a, b);
    for (std::size_t j = i + 2; j < n; ++j) {
      if (i == 0 && j == n - 1) continue;  // the two legs share stop t[0]
      const std::size_t c = t[j];
      const std::size_t d = t[(j + 1) % n];
      const double gain = ab + m(c, d) - m(a, c) - m(b, d);
      if (gain > eps) {
        std::reverse(t.begin() + static_cast<std::ptrdiff_t>(i) + 1, t.begin() + static_cast<std::ptrdiff_t>(j) + 1);
        cursor = i;
        return true;
      }
    }
  }
  return false;
}

bool or_opt_move(Costs m, Tour& t) {
  const std::size_t n = t.size();
  const double eps = 1e-9 * tour_length(m, t);
  for (std::size_t len = 1; len <= 3; ++len) {
    if (n < len + 3) break;
    const std::size_t r = n - len;  // stops outside the segment
    for (std::size_t i = 0; i < n; ++i) {
      const std::size_t s0 = t[i];
      const std::size_t sl = t[(i + len - 1) % n];
      const std::size_t p = t[(i + n - 1) % n];
      const std::size_t q = t[(i + len) % n];
      const double removed = m(p, s0) + m(sl, q) - m(p, q);
      // rest[k] = t[(i + len + k) % n], k in [0, r): rest[0] = q, rest[r-1] = p; the leg p -> q is excluded.
      for (std::size_t k = 0; k + 1 < r; ++k) {
        const std::size_t u = t[(i + len + k) % n];
        const std::size_t v = t[(i + len + k + 1) % n];
        const double uv = m(u, v);
        for (int rev = 0; rev < (len == 1 ? 1 : 2); ++rev) {
          const std::size_t f = rev ? sl : s0;
          const std::size_t l = rev ? s0 : sl;
          const double added = m(u, f) + m(l, v) - uv;
          if (removed - added > eps) {
            const std::size_t lead = t[0];
            Tour out;
            out.reserve(n);
            for (std::size_t x = 0; x <= k; ++x) out.push_back(t[(i + len + x) % n]);
            if (rev) {
              for (std::size_t x = len; x-- > 0;) out.push_back(t[(i + x) % n]);
            } else {
              for (std::size_t x = 0; x < len; ++x) out.push_back(t[(i + x) % n]);
            }
            for (std::size_t x = k + 1; x < r; ++x) out.push_back(t[(i + len + x) % n]);
            rotate_to(out, lead);
            t.swap(out);
            return true;
          }
        }
      }
    }
  }
  return false;
}

Move improve_once(Costs m, Tour& t, std::size_t& cursor) {
  if (two_opt_move(m, t, cursor)) return Move::TwoOpt;
  if (or_opt_move(m, t)) return Move::OrOpt;
  return Move::None;
}

std::size_t local_search(Costs m, Tour& t, std::size_t* two_opt_moves, std::size_t* or_opt_moves) {
  std::size_t cursor = 0;
  std::size_t moves = 0;
  for (;;) {
    const Move move = improve_once(m, t, cursor);
    if (move == Move::None) break;
    checkpoint();
    ++moves;
    if (move == Move::TwoOpt && two_opt_moves) ++*two_opt_moves;
    if (move == Move::OrOpt && or_opt_moves) ++*or_opt_moves;
  }
  return moves;
}

// ---- 1-trees ----

namespace {
// Selection key: any forced edge beats any unforced one, whatever the weights; then the smaller weight wins.
struct Key {
  bool forced;
  double w;
};
bool operator<(const Key& a, const Key& b) { return a.forced != b.forced ? a.forced : a.w < b.w; }
}  // namespace

OneTree one_tree(Costs m, const std::vector<double>& pi, const Fixings* fix) {
  const std::size_t n = m.n;
  // Forced edges come first in the selection key, so every minimum tree holds all of them (they form a
  // forest); the cost adds up the real weights.
  constexpr Key NONE{false, std::numeric_limits<double>::infinity()};
  auto state = [&](std::size_t i, std::size_t j) -> signed char { return fix ? (*fix)[i * n + j] : 0; };
  auto weight = [&](std::size_t i, std::size_t j) { return m(i, j) + pi[i] + pi[j]; };

  OneTree tree;
  tree.degree.assign(n, 0);
  tree.edges.reserve(n);
  double cost = 0.0;
  std::vector<Key> key(n, NONE);
  std::vector<double> real(n, 0.0);
  std::vector<std::size_t> parent(n, 0);
  std::vector<char> in(n, 0);
  key[1] = {false, 0.0};
  for (std::size_t it = 1; it < n; ++it) {
    std::size_t u = 0;
    Key best = NONE;
    for (std::size_t v = 1; v < n; ++v) {
      if (!in[v] && key[v] < best) {
        best = key[v];
        u = v;
      }
    }
    if (u == 0) return OneTree{};  // disconnected by exclusions
    in[u] = 1;
    if (it > 1) {
      cost += real[u];
      tree.edges.emplace_back(parent[u], u);
      ++tree.degree[u];
      ++tree.degree[parent[u]];
    }
    for (std::size_t v = 1; v < n; ++v) {
      if (in[v]) continue;
      const signed char s = state(u, v);
      if (s < 0) continue;
      const double w = weight(u, v);
      const Key k{s > 0, w};
      if (k < key[v]) {
        key[v] = k;
        real[v] = w;
        parent[v] = u;
      }
    }
  }
  // Node 0: its two cheapest allowed edges, forced ones first.
  std::size_t first = 0;
  std::size_t second = 0;
  Key k1 = NONE;
  Key k2 = NONE;
  for (std::size_t j = 1; j < n; ++j) {
    const signed char s = state(0, j);
    if (s < 0) continue;
    const Key k{s > 0, weight(0, j)};
    if (k < k1) {
      second = first;
      k2 = k1;
      first = j;
      k1 = k;
    } else if (k < k2) {
      second = j;
      k2 = k;
    }
  }
  if (first == 0 || second == 0) return OneTree{};
  for (std::size_t j : {first, second}) {
    cost += weight(0, j);
    tree.edges.emplace_back(0, j);
    ++tree.degree[0];
    ++tree.degree[j];
  }
  for (double p : pi) cost -= 2.0 * p;
  tree.cost = cost;
  return tree;
}

double cheapest_leg(Costs m) {
  double cheapest = std::numeric_limits<double>::infinity();
  for (std::size_t i = 0; i < m.n; ++i) {
    for (std::size_t j = 0; j < m.n; ++j) {
      if (i != j && m(i, j) > 0.0) cheapest = std::min(cheapest, m(i, j));
    }
  }
  return std::isfinite(cheapest) ? cheapest : 0.0;
}

std::vector<double> cap_costs(Costs m) {
  const double* end = m.c + m.n * m.n;
  if (std::none_of(m.c, end, [](double c) { return c > MAX_TREE_COST; })) return {};
  std::vector<double> capped(m.c, end);
  for (double& c : capped) c = std::min(c, MAX_TREE_COST);
  return capped;
}

void refuse_tree_cost(const std::string& who) {
  throw std::invalid_argument(who + ": the costs are too large, every tour is longer than 1e300");
}

void check_tree_cost(Costs m, const std::string& who) {
  // A 1-tree has n legs. Nearly always, even n of the dearest are cheap enough, and no tree is needed.
  const double most = MAX_TREE_COST / static_cast<double>(m.n);
  if (std::all_of(m.c, m.c + m.n * m.n, [most](double c) { return c <= most; })) return;
  // Every tour holds a 1-tree, so it is at least as long as the cheapest one.
  if (!(one_tree(m, std::vector<double>(m.n, 0.0), nullptr).cost <= MAX_TREE_COST)) refuse_tree_cost(who);
}

namespace {

// The penalties cancel out in a 1-tree's cost, but their rounding errors do not. Whether those errors stay below about
// 1e-9 of `scale`.
bool negligible_rounding(const std::vector<double>& pi, double scale) {
  const double limit = scale * (1e-9 / (8.0 * static_cast<double>(pi.size()) * std::numeric_limits<double>::epsilon()));
  // Written so that NaN is refused too.
  return std::all_of(pi.begin(), pi.end(), [limit](double p) { return std::fabs(p) <= limit; });
}

void move_penalties(std::vector<double>& pi, const OneTree& tree, double step) {
  for (std::size_t i = 0; i < pi.size(); ++i) pi[i] += step * static_cast<double>(tree.degree[i] - 2);
}

double degree_norm(const OneTree& tree) {
  double norm = 0.0;
  for (const int degree : tree.degree) norm += static_cast<double>((degree - 2) * (degree - 2));
  return norm;
}

}  // namespace

AscentResult ascend(Costs m, std::vector<double>& pi, const Fixings* fix, double upper, std::size_t iterations,
                    double initial_step, double cheapest) {
  AscentResult result;
  // A tour costs nothing or at least as much as the cheapest leg, so what is far below that is a rounding error.
  const auto settle = [&result, cheapest] {
    if (result.bound > 0.0 && result.bound < 1e-9 * cheapest) result.bound = 0.0;
  };
  std::vector<double> best_pi = pi;
  double lambda = initial_step;
  double aim = upper;
  std::size_t since = 0;
  const std::size_t patience = std::max<std::size_t>(5, std::min<std::size_t>(20, iterations / 4));
  const double stop_at = std::isfinite(upper) ? upper - 1e-9 * std::fabs(upper) : upper;
  for (std::size_t k = 0; k < iterations; ++k) {
    checkpoint();
    OneTree t = one_tree(m, pi, fix);
    ++result.iterations;
    if (!std::isfinite(t.cost)) {
      result.bound = std::numeric_limits<double>::infinity();
      pi = best_pi;
      return result;
    }
    const double norm = degree_norm(t);
    if (norm == 0.0) {
      // A tour: its 1-tree cost is its real length, optimal under the fixings.
      result.bound = std::max(result.bound, t.cost);
      result.tour = true;
      result.tree = std::move(t);
      settle();
      return result;  // pi stays at the penalties that produced the tour
    }
    if (t.cost > result.bound) {
      result.bound = t.cost;
      best_pi = pi;
      result.tree = t;
      since = 0;
    } else if (++since >= patience) {
      lambda *= 0.5;
      since = 0;
    }
    if (result.bound >= stop_at || lambda < 1e-7) break;
    const double target = std::isfinite(aim) ? aim : result.bound + 0.05 * std::fabs(result.bound) + 1.0;
    const double step = lambda * (target - t.cost) / norm;
    move_penalties(pi, t, step);
    // A length no tour of the map is much below.
    const double scale = std::min(result.bound > 0.0 ? result.bound : cheapest, MAX_TREE_COST);
    if (!negligible_rounding(pi, scale)) {
      // The aim is far beyond any good tour, such as the length of one over a leg that is priced to be avoided. Go on
      // from the best penalties with an aim closer to the bound.
      aim = result.bound + scale;
      pi = best_pi;
      move_penalties(pi, result.tree, lambda * (aim - result.bound) / degree_norm(result.tree));
      if (!negligible_rounding(pi, scale)) break;
    }
  }
  pi = best_pi;
  settle();
  return result;
}

Tour tour_from_tree(std::size_t n, const OneTree& tree) {
  std::vector<std::vector<std::size_t>> adj(n);
  for (const auto& [a, b] : tree.edges) {
    adj[a].push_back(b);
    adj[b].push_back(a);
  }
  Tour t;
  t.reserve(n);
  std::size_t prev = n;
  std::size_t cur = 0;
  for (std::size_t k = 0; k < n; ++k) {
    t.push_back(cur);
    const std::size_t next = adj[cur][0] != prev ? adj[cur][0] : adj[cur][1];
    prev = cur;
    cur = next;
  }
  return t;
}

}  // namespace detail
}  // namespace ethorithm
