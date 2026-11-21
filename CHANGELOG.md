# Changelog

## 0.3.0

- Add `RoadNetwork`: a street graph (nodes plus weighted edges) whose `tour_problem(name, stops)` builds a `GraphProblem` from Dijkstra shortest-path distances between chosen stops, and `route(a, b)` returns the node path between two stops. Unreachable stops are reported by name. Existing behaviour is unchanged.

## 0.2.0

- Add opt-in explain recording: `OptimizerBase::set_explain(bool)` and `explain()`. With it on, `population()` carries `explain_*` channels (PSO: `explain_momentum`, `explain_cognitive`, `explain_social`, `explain_clamped`; ACO: `explain_choices`, `explain_deposit`). Off by default; results and random sequence are unchanged.

## 0.1.0

- Initial release with PSO and ACO.
