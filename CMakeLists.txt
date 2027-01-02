cmake_minimum_required(VERSION 3.21)
project(ethorithm VERSION 0.11.0 LANGUAGES CXX)

option(ETHORITHM_BUILD_TESTS "Build ethorithm unit tests" ${PROJECT_IS_TOP_LEVEL})
option(ETHORITHM_BUILD_EXAMPLES "Build ethorithm examples" ${PROJECT_IS_TOP_LEVEL})
option(ETHORITHM_BUILD_BENCH "Build the ethorithm benchmarks" OFF)
option(ETHORITHM_WERROR "Treat compiler warnings as errors" OFF)
option(ETHORITHM_BUILD_FUZZ "Build the libFuzzer targets in fuzz/ (LLVM Clang only)" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

configure_file(
  include/ethorithm/version.hpp.in
  ${CMAKE_CURRENT_BINARY_DIR}/include/ethorithm/version.hpp
  @ONLY)

# Sources are listed explicitly; each task appends its own .cpp files.
add_library(ethorithm
  src/version.cpp
  src/rng.cpp
  src/params.cpp
  src/problems/continuous_problem.cpp
  src/problems/benchmarks.cpp
  src/problems/graph_problem.cpp
  src/problems/binary_problem.cpp
  src/problems/knapsack.cpp
  src/problems/placement.cpp
  src/problems/signal_search.cpp
  src/problems/tsp.cpp
  src/problems/tsplib.cpp
  src/problems/road_network.cpp
  src/exact/tsp_exact.cpp
  src/exact/branch_and_bound.cpp
  src/exact/knapsack_exact.cpp
  src/detail/checkpoint.cpp
  src/detail/tour_search.cpp
  src/detail/ant_walk.cpp
  src/detail/ant_colony.cpp
  src/detail/neighbour_search.cpp
  src/detail/bit_breeding.cpp
  src/heuristics/tsp_heuristics.cpp
  src/heuristics/placement_heuristics.cpp
  src/heuristics/search_heuristics.cpp
  src/bounds/held_karp_bound.cpp
  src/optimizer.cpp
  src/algorithms/pso.cpp
  src/algorithms/aco.cpp
  src/algorithms/nearest_untangle.cpp
  src/algorithms/mmas.cpp
  src/algorithms/ga.cpp
  src/algorithms/ga_binary.cpp
  src/algorithms/abc.cpp
  src/registry.cpp
)
add_library(ethorithm::ethorithm ALIAS ethorithm)

# Internal headers (src/detail) are private to the library.
target_include_directories(ethorithm PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_include_directories(ethorithm PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>
  $<INSTALL_INTERFACE:include>)

target_compile_features(ethorithm PUBLIC cxx_std_17)
# Static builds must be linkable into consumers' SHARED libraries.
set_target_properties(ethorithm PROPERTIES POSITION_INDEPENDENT_CODE ON)

# Emscripten aborts on throw by default; validation errors must be catchable.
if(EMSCRIPTEN)
  target_compile_options(ethorithm PUBLIC -fexceptions)
  target_link_options(ethorithm PUBLIC -fexceptions)
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(ethorithm PRIVATE -Wall -Wextra -Wpedantic)
  if(ETHORITHM_WERROR)
    target_compile_options(ethorithm PRIVATE -Werror)
  endif()
elseif(MSVC)
  target_compile_options(ethorithm PRIVATE /W4)
endif()

# Before the targets that link the library, which must all get the same instrumentation.
if(ETHORITHM_BUILD_FUZZ)
  if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    message(FATAL_ERROR "ETHORITHM_BUILD_FUZZ needs LLVM Clang, for libFuzzer")
  endif()
  target_compile_options(ethorithm PUBLIC -fsanitize=fuzzer-no-link,address,undefined -fno-sanitize-recover=undefined)
  target_link_options(ethorithm PUBLIC -fsanitize=address,undefined)
  add_subdirectory(fuzz)
endif()

if(PROJECT_IS_TOP_LEVEL)
  include(GNUInstallDirs)
  include(CMakePackageConfigHelpers)

  install(TARGETS ethorithm EXPORT ethorithmTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
  install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    FILES_MATCHING PATTERN "*.hpp")
  # version.hpp is generated into the build tree.
  install(FILES ${CMAKE_CURRENT_BINARY_DIR}/include/ethorithm/version.hpp
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/ethorithm)
  install(EXPORT ethorithmTargets
    NAMESPACE ethorithm::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/ethorithm)

  configure_package_config_file(
    cmake/ethorithmConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/ethorithmConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/ethorithm)
  write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/ethorithmConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMinorVersion)
  install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/ethorithmConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/ethorithmConfigVersion.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/ethorithm)
endif()

if(ETHORITHM_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

# After enable_testing(), so the examples' CTest entries register when tests are on.
if(ETHORITHM_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()

if(ETHORITHM_BUILD_BENCH)
  add_subdirectory(bench)
endif()
