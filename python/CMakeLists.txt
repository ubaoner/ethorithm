# Builds the Python extension module. Run by scikit-build-core (see pyproject.toml), never by the C++ library's build.
cmake_minimum_required(VERSION 3.21)
project(ethorithm_python LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# The library goes into the module, with none of its symbols visible to other modules.
set(BUILD_SHARED_LIBS OFF)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

# In the repository the library is the parent folder; a source package carries a copy in cpp/.
set(ethorithm_source "${CMAKE_CURRENT_SOURCE_DIR}/cpp")
if(NOT EXISTS "${ethorithm_source}/CMakeLists.txt")
  set(ethorithm_source "${CMAKE_CURRENT_SOURCE_DIR}/..")
endif()
add_subdirectory("${ethorithm_source}" "${CMAKE_CURRENT_BINARY_DIR}/ethorithm" EXCLUDE_FROM_ALL)

find_package(pybind11 CONFIG REQUIRED)
pybind11_add_module(_core MODULE src/bindings.cpp)
target_link_libraries(_core PRIVATE ethorithm::ethorithm)
install(TARGETS _core DESTINATION ethorithm)
