include(FetchContent)
FetchContent_Declare(googletest
  URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

file(GLOB ETHORITHM_TEST_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/*_test.cpp)

add_executable(ethorithm_tests ${ETHORITHM_TEST_SOURCES} support/failing_allocation.cpp)
target_link_libraries(ethorithm_tests PRIVATE ethorithm::ethorithm GTest::gtest_main)
target_include_directories(ethorithm_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
# The 1-tree is internal (src/detail); held_karp_bound_test checks it directly.
target_include_directories(ethorithm_tests PRIVATE ${PROJECT_SOURCE_DIR}/src)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(ethorithm_tests PRIVATE -Wall -Wextra -Wpedantic)
  if(ETHORITHM_WERROR)
    target_compile_options(ethorithm_tests PRIVATE -Werror)
  endif()
elseif(MSVC)
  target_compile_options(ethorithm_tests PRIVATE /W4)
endif()

include(GoogleTest)
# A search that never ends should fail its own test, not stall the whole run.
gtest_discover_tests(ethorithm_tests PROPERTIES TIMEOUT 120)
# Fixtures: walking-distance matrices of real Berlin stop sets; see data/README.md.
target_compile_definitions(ethorithm_tests PRIVATE ETHORITHM_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
