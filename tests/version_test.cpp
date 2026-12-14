#include <gtest/gtest.h>

#include "ethorithm/version.hpp"

TEST(Version, Is040)
{
  EXPECT_STREQ(ethorithm::VERSION, "0.4.0");
}
