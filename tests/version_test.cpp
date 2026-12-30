#include <gtest/gtest.h>

#include "ethorithm/version.hpp"

TEST(Version, MatchesRelease)
{
  EXPECT_STREQ(ethorithm::VERSION, "0.10.0");
}
