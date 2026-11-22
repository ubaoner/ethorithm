# Changelog

## 0.3.0

- Add `ethorithm::exact::solve_tsp`: an exact Held-Karp tour solver for problems of 3 to `MAX_EXACT_STOPS` (18) stops. It returns the optimal closed tour starting at node 0 and its length, reads `cost(i, j)` as given (asymmetric costs work), and throws `std::invalid_argument` outside the supported size. `exact::estimate(n)` gives the textbook upper bound on steps and memory (n^2 * 2^n steps, n * 2^n doubles) for explanations. Existing behaviour is unchanged.
- Add `RoadNetwork`: a street graph (nodes plus weighted edges) whose `tour_problem(name, stops)` builds a `GraphProblem` from Dijkstra shortest-path distances between chosen stops, and `route(a, b)` returns the node path between two stops. Unreachable stops are reported by name. Existing behaviour is unchanged.

## 0.2.0

- Add opt-in explain recording: `OptimizerBase::set_explain(bool)` and `explain()`. With it on, `population()` carries `explain_*` channels (PSO: `explain_momentum`, `explain_cognitive`, `explain_social`, `explain_clamped`; ACO: `explain_choices`, `explain_deposit`). Off by default; results and random sequence are unchanged.

## 0.1.0

- Initial release with PSO and ACO.
