#ifndef ETHORITHM_PARAMS_HPP
#define ETHORITHM_PARAMS_HPP

#include <cstddef>
#include <map>
#include <string>
#include <vector>

namespace ethorithm {

enum class ParamType { Real, Integer };

struct ParamSpec {
  std::string name;
  ParamType type;
  double min;
  double max;
  double default_value;
  std::string description;
};

using ParamSchema = std::vector<ParamSpec>;

// Caller-supplied overrides (not yet validated).
class Params {
 public:
  Params& set(std::string name, double value);
  const std::map<std::string, double>& values() const { return values_; }

 private:
  std::map<std::string, double> values_;
};

// Validated values; every schema entry is present.
class ResolvedParams {
 public:
  double real(const std::string& name) const;
  std::size_t integer(const std::string& name) const;  // invalid_argument for a negative or too large value

 private:
  friend ResolvedParams resolve(const ParamSchema& schema, const Params& params);
  std::map<std::string, double> values_;
};

// Throws std::invalid_argument naming the offending parameter on unknown name,
// NaN/infinite, out-of-range, or non-integral value for an Integer parameter.
ResolvedParams resolve(const ParamSchema& schema, const Params& params);

// Throws std::invalid_argument if the schema itself is malformed.
void validate_schema(const ParamSchema& schema);

}  // namespace ethorithm

#endif  // ETHORITHM_PARAMS_HPP
