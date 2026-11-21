#include <gtest/gtest.h>

#include "ethorithm/version.hpp"

TEST(Version, Is020)
{
  EXPECT_STREQ(ethorithm::VERSION, "0.2.0");
}
