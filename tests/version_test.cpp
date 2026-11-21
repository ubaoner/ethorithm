#include <gtest/gtest.h>

#include "ethorithm/version.hpp"

TEST(Version, MatchesProjectVersion)
{
  EXPECT_STREQ(ethorithm::VERSION, "0.1.0");
}
