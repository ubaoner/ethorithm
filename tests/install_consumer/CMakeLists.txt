cmake_minimum_required(VERSION 3.21)
project(ethorithm_install_consumer LANGUAGES CXX)

find_package(ethorithm 0.11 REQUIRED)

add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE ethorithm::ethorithm)

# Regression guard: a static ethorithm must be linkable into a SHARED library.
add_library(consumer_plugin SHARED plugin.cpp)
target_link_libraries(consumer_plugin PRIVATE ethorithm::ethorithm)
