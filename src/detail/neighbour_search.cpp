#include "detail/neighbour_search.hpp"

#include <algorithm>
#include <array>
#include <utility>
#include <vector>

#include "ethorithm/detail/checkpoint.hpp"

namespace ethorithm {
namespace detail {

namespace {

class NeighbourSearch {
 public:
  NeighbourSearch(Costs m, const heuristics::NeighbourLists& near, Tour& t)
      : m_(m), near_(near), t_(t), n_(t.size()), pos_(n_), queue_(t), queued_(n_, 1) {
    for (std::size_t i = 0; i < n_; ++i) pos_[t_[i]] = i;
    measure();
  }

  // Looks around each queued stop until the queue is empty. A stop leaves the queue when no move improves the
  // tour from there (its "don't-look bit"), and rejoins it when a move changes one of its legs.
  void run() {
    std::size_t head = 0;
    while (waiting_ > 0) {
      const std::size_t a = queue_[head];
      head = next(head);
      --waiting_;
      queued_[a] = 0;
      while (two_opt_from(a) || or_opt_from(a)) measure();
    }
  }

  std::size_t two_opt_moves() const { return two_opt_moves_; }
  std::size_t or_opt_moves() const { return or_opt_moves_; }

 private:
  // "Symmetric" allows tiny differences between the two directions of a leg. Always reading the same one makes
  // every accepted move shorten the same total, so the search cannot go round in circles.
  double cost(std::size_t a, std::size_t b) const { return a < b ? m_(a, b) : m_(b, a); }

  std::size_t next(std::size_t i) const { return i + 1 == n_ ? 0 : i + 1; }
  std::size_t previous(std::size_t i) const { return i == 0 ? n_ - 1 : i - 1; }
  std::size_t succ(std::size_t stop) const { return t_[next(pos_[stop])]; }
  std::size_t pred(std::size_t stop) const { return t_[previous(pos_[stop])]; }
  // Steps forward along the tour from position i to position j.
  std::size_t steps(std::size_t i, std::size_t j) const { return j >= i ? j - i : j + n_ - i; }

  // Whether a gain is worth a move. When sums of huge costs overflow, gain can be NaN: `gain > eps_` is then
  // false, while a test for `gain <= eps_` to skip the move would let it through, over and over. A tour whose
  // length overflows has an infinite eps_, so no move is taken at all.
  bool worthwhile(double gain) const { return gain > eps_; }

  // Sets the smallest gain worth a move. Measured afresh after each move: a running total would drift, and once it
  // drifted to 0 or below, rounding noise could pass for a gain.
  void measure() {
    checkpoint();
    double length = 0.0;
    for (std::size_t i = 0; i < n_; ++i) length += cost(t_[i], t_[next(i)]);
    eps_ = 1e-9 * length;
  }

  void put(std::size_t i, std::size_t stop) {
    t_[i] = stop;
    pos_[stop] = i;
  }

  void wake(std::size_t stop) {
    if (queued_[stop]) return;
    queued_[stop] = 1;
    queue_[tail_] = stop;  // never full: each stop waits at most once
    tail_ = next(tail_);
    ++waiting_;
  }

  // Reverses the stretch from stop `first` forward to stop `last`, or the rest of the tour when that is shorter:
  // both give the same closed tour, read in opposite directions.
  void reverse(std::size_t first, std::size_t last) {
    std::size_t i = pos_[first];
    std::size_t j = pos_[last];
    std::size_t count = steps(i, j) + 1;
    if (2 * count > n_) {
      const std::size_t before = previous(i);
      i = next(j);
      j = before;
      count = n_ - count;
    }
    for (std::size_t swaps = count / 2; swaps > 0; --swaps) {
      const std::size_t x = t_[i];
      put(i, t_[j]);
      put(j, x);
      i = next(i);
      j = previous(j);
    }
  }

  // 2-opt: swaps the legs a-b and c-d for a-c and b-d, where b and d follow a and c, or both precede them.
  bool two_opt_from(std::size_t a) {
    const std::size_t* list = near_.of(a);
    for (const bool forward : {true, false}) {
      const std::size_t b = forward ? succ(a) : pred(a);
      const double ab = cost(a, b);
      for (std::size_t r = 0; r < near_.k(); ++r) {
        const std::size_t c = list[r];
        const double ac = cost(a, c);
        // An improving swap makes a-c shorter than a-b or b-d shorter than c-d; d finds the second kind.
        if (ac >= ab) break;
        const std::size_t d = forward ? succ(c) : pred(c);
        if (!worthwhile(ab + cost(c, d) - ac - cost(b, d))) continue;
        if (forward) {
          reverse(b, c);
        } else {
          reverse(a, d);
        }
        for (const std::size_t stop : {a, b, c, d}) wake(stop);
        ++two_opt_moves_;
        return true;
      }
    }
    return false;
  }

  // Or-opt: moves a run of 1 to 3 stops with a at one end so that a lands beside a stop from its list.
  bool or_opt_from(std::size_t a) {
    for (std::size_t len = 1; len <= 3; ++len) {
      if (n_ < len + 3) break;
      for (const bool forward : {true, false}) {
        if (len == 1 && !forward) break;  // the same run
        // The run goes from a to e, forward or backward along the tour; first and last follow the tour.
        const std::size_t e = t_[(pos_[a] + (forward ? len - 1 : n_ - (len - 1))) % n_];
        const std::size_t first = forward ? a : e;
        const std::size_t last = forward ? e : a;
        if (move_run(a, e, first, last, len)) return true;
      }
    }
    return false;
  }

  bool move_run(std::size_t a, std::size_t e, std::size_t first, std::size_t last, std::size_t len) {
    const std::size_t p = pred(first);
    const std::size_t q = succ(last);
    const double removed = cost(p, first) + cost(last, q) - cost(p, q);
    const std::size_t start = pos_[first];
    const std::size_t* list = near_.of(a);
    for (std::size_t r = 0; r < near_.k(); ++r) {
      const std::size_t c = list[r];
      if (steps(start, pos_[c]) < len) continue;  // c is in the run
      const double ac = cost(a, c);
      for (const bool after : {true, false}) {
        const std::size_t x = after ? succ(c) : pred(c);
        if (steps(start, pos_[x]) < len) continue;  // the run already sits beside c on this side
        if (!worthwhile(removed - (ac + cost(e, x) - cost(c, x)))) continue;
        // Between u and its successor, the end that joins u comes first.
        const std::size_t u = after ? c : x;
        shift_run(first, len, u, (u == c) == (a == first));
        for (const std::size_t stop : {p, q, a, e, c, x}) wake(stop);
        ++or_opt_moves_;
        return true;
      }
    }
    return false;
  }

  // Moves the run of len stops starting at `first` to just after stop u, turned round unless `keep`. Only the
  // stops on the shorter way between the two places shift.
  void shift_run(std::size_t first, std::size_t len, std::size_t u, bool keep) {
    std::array<std::size_t, 3> run{};
    std::size_t i = pos_[first];
    for (std::size_t k = 0, from = i; k < len; ++k, from = next(from)) run[keep ? k : len - 1 - k] = t_[from];
    const std::size_t ahead = steps(i, pos_[u]) + 1 - len;  // stops from the run's end to u
    const std::size_t behind = n_ - len - ahead;            // the other stops, from u's successor to the run
    if (ahead <= behind) {
      std::size_t from = (i + len) % n_;
      for (std::size_t k = 0; k < ahead; ++k, i = next(i), from = next(from)) put(i, t_[from]);
      for (std::size_t k = 0; k < len; ++k, i = next(i)) put(i, run[k]);
    } else {
      std::size_t to = (i + len - 1) % n_;
      std::size_t from = previous(i);
      for (std::size_t k = 0; k < behind; ++k, to = previous(to), from = previous(from)) put(to, t_[from]);
      for (std::size_t k = len; k-- > 0; to = previous(to)) put(to, run[k]);
    }
  }

  Costs m_;
  const heuristics::NeighbourLists& near_;
  Tour& t_;
  std::size_t n_;
  std::vector<std::size_t> pos_;    // position of each stop in t_
  std::vector<std::size_t> queue_;  // ring of the stops to look at, at first in tour order
  std::vector<char> queued_;        // per stop: waiting in queue_
  std::size_t tail_ = 0;
  std::size_t waiting_ = n_;
  double eps_ = 0.0;
  std::size_t two_opt_moves_ = 0;
  std::size_t or_opt_moves_ = 0;
};

}  // namespace

std::size_t local_search(Costs m, const heuristics::NeighbourLists& near, Tour& t, std::size_t* two_opt_moves,
                         std::size_t* or_opt_moves) {
  if (t.size() < 4) return 0;  // all tours of 3 stops are the same
  const std::size_t lead = t[0];
  NeighbourSearch search(m, near, t);
  search.run();
  rotate_to(t, lead);
  if (two_opt_moves) *two_opt_moves += search.two_opt_moves();
  if (or_opt_moves) *or_opt_moves += search.or_opt_moves();
  return search.two_opt_moves() + search.or_opt_moves();
}

}  // namespace detail
}  // namespace ethorithm
