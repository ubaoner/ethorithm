#include <gtest/gtest.h>

#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>

#include "ethorithm/params.hpp"

namespace {

using ethorithm::ParamSchema;
using ethorithm::ParamSpec;
using ethorithm::ParamType;
using ethorithm::Params;
using ethorithm::resolve;
using ethorithm::validate_schema;

ParamSchema make_schema() {
  return {{"particle_count", ParamType::Integer, 2, 100, 10, "count"},
          {"inertia_weight", ParamType::Real, 0.0, 1.0, 0.5, "weight"}};
}

void expect_invalid_argument_mentioning(const std::function<void()>& fn, const std::string& name) {
  try {
    fn();
    FAIL() << "expected std::invalid_argument mentioning '" << name << "'";
  } catch (const std::invalid_argument& e) {
    EXPECT_NE(std::string(e.what()).find(name), std::string::npos) << e.what();
  }
}

TEST(Params, MissingValuesUseDefaults) {
  auto r = resolve(make_schema(), {});
  EXPECT_EQ(r.integer("particle_count"), 10u);
  EXPECT_DOUBLE_EQ(r.real("inertia_weight"), 0.5);
}

TEST(Params, OverridesApply) {
  auto r = resolve(make_schema(), Params().set("inertia_weight", 0.9));
  EXPECT_DOUBLE_EQ(r.real("inertia_weight"), 0.9);
  EXPECT_EQ(r.integer("particle_count"), 10u);
}

TEST(Params, BoundsAreInclusive) {
  EXPECT_NO_THROW(resolve(make_schema(), Params().set("inertia_weight", 0.0).set("particle_count", 100)));
  EXPECT_NO_THROW(resolve(make_schema(), Params().set("inertia_weight", 1.0).set("particle_count", 2)));
}

TEST(Params, OutOfRangeThrowsNamingParam) {
  expect_invalid_argument_mentioning([] { resolve(make_schema(), Params().set("inertia_weight", 1.5)); }, "inertia_weight");
  expect_invalid_argument_mentioning([] { resolve(make_schema(), Params().set("particle_count", 1)); }, "particle_count");
}

TEST(Params, OutOfRangeMessageUsesCompactNumbers) {
  expect_invalid_argument_mentioning([] { resolve(make_schema(), Params().set("particle_count", 1)); },
                                     "[2, 100]");
}

TEST(Params, UnknownNameThrows) {
  expect_invalid_argument_mentioning([] { resolve(make_schema(), Params().set("bogus", 1)); },
                                     "bogus");
}

TEST(Params, NaNThrows) {
  expect_invalid_argument_mentioning(
      [] { resolve(make_schema(), Params().set("inertia_weight", std::nan(""))); }, "inertia_weight");
}

TEST(Params, InfinityThrows) {
  const double inf = std::numeric_limits<double>::infinity();
  expect_invalid_argument_mentioning([&] { resolve(make_schema(), Params().set("inertia_weight", inf)); }, "inertia_weight");
  expect_invalid_argument_mentioning([&] { resolve(make_schema(), Params().set("inertia_weight", -inf)); },
                                     "inertia_weight");
}

TEST(Params, NonIntegerForIntegerThrows) {
  expect_invalid_argument_mentioning([] { resolve(make_schema(), Params().set("particle_count", 3.5)); }, "particle_count");
}

TEST(Params, UnknownResolvedNameThrows) {
  auto r = resolve(make_schema(), {});
  EXPECT_THROW(r.real("nope"), std::invalid_argument);
  EXPECT_THROW(r.integer("nope"), std::invalid_argument);
}

TEST(Params, ValidateSchemaAcceptsGoodSchema) { EXPECT_NO_THROW(validate_schema(make_schema())); }

TEST(Params, ValidateSchemaRejects) {
  auto bad = [](ParamSchema s) { return [s] { validate_schema(s); }; };
  expect_invalid_argument_mentioning(
      bad({{"dup_param", ParamType::Real, 0, 1, 0.5, "d"}, {"dup_param", ParamType::Real, 0, 1, 0.5, "d"}}), "dup_param");
  expect_invalid_argument_mentioning(bad({{"bad_minmax", ParamType::Real, 2, 1, 1.5, "d"}}), "bad_minmax");
  expect_invalid_argument_mentioning(bad({{"bad_default", ParamType::Real, 0, 1, 2, "d"}}), "bad_default");
  expect_invalid_argument_mentioning(bad({{"bad_desc", ParamType::Real, 0, 1, 0.5, ""}}), "bad_desc");
  expect_invalid_argument_mentioning(bad({{"int_min", ParamType::Integer, 0.5, 5, 2, "d"}}), "int_min");
  expect_invalid_argument_mentioning(bad({{"int_max", ParamType::Integer, 0, 5.5, 2, "d"}}), "int_max");
  expect_invalid_argument_mentioning(bad({{"int_default", ParamType::Integer, 0, 5, 2.5, "d"}}), "int_default");
  expect_invalid_argument_mentioning(bad({{"", ParamType::Real, 0, 1, 0.5, "d"}}), "name");
  expect_invalid_argument_mentioning(
      bad({{"nan_default", ParamType::Real, 0, 1, std::nan(""), "d"}}), "nan_default");
}

// A negative number has no std::size_t: converting it is undefined.
TEST(Params, IntegerRefusesWhatIsNoCount) {
  const ParamSchema schema = {{"offset", ParamType::Integer, -10, 1e300, 0, "d"}};
  expect_invalid_argument_mentioning([&] { resolve(schema, Params().set("offset", -5)).integer("offset"); }, "offset");
  expect_invalid_argument_mentioning([&] { resolve(schema, Params().set("offset", 1e300)).integer("offset"); },
                                     "offset");
  EXPECT_EQ(resolve(schema, Params().set("offset", 7)).integer("offset"), 7u);
  EXPECT_EQ(resolve(schema, Params().set("offset", -5)).real("offset"), -5.0);
}

}  // namespace
