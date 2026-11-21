#include <gtest/gtest.h>

#include "ethorithm/version.hpp"

TEST(Version, Is030)
{
  EXPECT_STREQ(ethorithm::VERSION, "0.3.0");
}
