cmake_minimum_required(VERSION 3.21)
project(ethorithm_wasm_smoke LANGUAGES CXX)

# Build with: emcmake cmake -S tests/wasm_smoke -B build-smoke
set(ETHORITHM_BUILD_TESTS OFF CACHE BOOL "" FORCE)
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../.. ethorithm)

add_executable(wasm_smoke main.cpp)
target_link_libraries(wasm_smoke PRIVATE ethorithm::ethorithm)
