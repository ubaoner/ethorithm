# Changelog

## 0.2.0

- Add opt-in explain recording: `OptimizerBase::set_explain(bool)` and `explain()`. With it on, `population()` carries `explain_*` channels (PSO: `explain_momentum`, `explain_cognitive`, `explain_social`, `explain_clamped`; ACO: `explain_choices`, `explain_deposit`). Off by default; results and random sequence are unchanged.

## 0.1.0

- Initial release with PSO and ACO.
