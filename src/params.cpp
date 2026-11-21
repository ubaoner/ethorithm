#include "ethorithm/params.hpp"

#include <cmath>
#include <set>
#include <sstream>
#include <utility>
#include <stdexcept>

namespace ethorithm {

namespace {

bool is_integral(double v) { return std::isfinite(v) && std::floor(v) == v; }

}  // namespace

Params& Params::set(std::string name, double value) {
  values_[std::move(name)] = value;
  return *this;
}

double ResolvedParams::real(const std::string& name) const {
  auto it = values_.find(name);
  if (it == values_.end()) {
    throw std::invalid_argument("unknown parameter '" + name + "'");
  }
  return it->second;
}

std::size_t ResolvedParams::integer(const std::string& name) const {
  return static_cast<std::size_t>(real(name));
}

void validate_schema(const ParamSchema& schema) {
  std::set<std::string> seen;
  for (const ParamSpec& s : schema) {
    if (s.name.empty()) {
      throw std::invalid_argument("parameter name must not be empty");
    }
    if (!seen.insert(s.name).second) {
      throw std::invalid_argument("duplicate parameter name '" + s.name + "'");
    }
    if (!std::isfinite(s.min) || !std::isfinite(s.max) || !std::isfinite(s.default_value)) {
      throw std::invalid_argument("parameter '" + s.name + "' has a non-finite min, max or default");
    }
    if (s.min > s.max) {
      throw std::invalid_argument("parameter '" + s.name + "' has min greater than max");
    }
    if (s.default_value < s.min || s.default_value > s.max) {
      throw std::invalid_argument("parameter '" + s.name + "' default is outside [min, max]");
    }
    if (s.description.empty()) {
      throw std::invalid_argument("parameter '" + s.name + "' has an empty description");
    }
    if (s.type == ParamType::Integer &&
        !(is_integral(s.min) && is_integral(s.max) && is_integral(s.default_value))) {
      throw std::invalid_argument("integer parameter '" + s.name +
                                  "' has a non-integral min, max or default");
    }
  }
}

ResolvedParams resolve(const ParamSchema& schema, const Params& params) {
  std::map<std::string, const ParamSpec*> by_name;
  for (const ParamSpec& s : schema) {
    by_name[s.name] = &s;
  }
  for (const auto& kv : params.values()) {
    if (by_name.find(kv.first) == by_name.end()) {
      throw std::invalid_argument("unknown parameter '" + kv.first + "'");
    }
  }

  ResolvedParams out;
  for (const ParamSpec& s : schema) {
    double v = s.default_value;
    auto it = params.values().find(s.name);
    if (it != params.values().end()) {
      v = it->second;
      if (!std::isfinite(v)) {
        throw std::invalid_argument("parameter '" + s.name + "' must be a finite number");
      }
      if (v < s.min || v > s.max) {
        std::ostringstream msg;
        msg << "parameter '" << s.name << "' is out of range [" << s.min << ", " << s.max << "]";
        throw std::invalid_argument(msg.str());
      }
      if (s.type == ParamType::Integer && !is_integral(v)) {
        throw std::invalid_argument("parameter '" + s.name + "' must be an integer");
      }
    }
    out.values_[s.name] = v;
  }
  return out;
}

}  // namespace ethorithm
