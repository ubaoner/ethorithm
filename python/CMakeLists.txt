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
# On Windows the C++ runtime goes in as well. Otherwise the wheel would have to bring Microsoft's msvcp140.dll.
set(CMAKE_MSVC_RUNTIME_LIBRARY MultiThreaded)

# In the repository the library is the parent folder; a source package carries a copy in cpp/.
set(ethorithm_source "${CMAKE_CURRENT_SOURCE_DIR}/cpp")
if(NOT EXISTS "${ethorithm_source}/CMakeLists.txt")
  set(ethorithm_source "${CMAKE_CURRENT_SOURCE_DIR}/..")
endif()
add_subdirectory("${ethorithm_source}" "${CMAKE_CURRENT_BINARY_DIR}/ethorithm" EXCLUDE_FROM_ALL)

find_package(pybind11 CONFIG REQUIRED)

# The package ships pybind11's licence, which must be the one of the version compiled in. Only an installed Python
# package of pybind11 has it at this place; a copy from elsewhere goes unchecked.
file(GLOB pybind11_licence "${pybind11_DIR}/../../../../pybind11-${pybind11_VERSION}.dist-info/licenses/LICENSE")
if(pybind11_licence)
  file(STRINGS "${pybind11_licence}" expected)  # by line, as git may change the line endings
  file(STRINGS LICENSE-pybind11.txt shipped)
  if(NOT shipped STREQUAL expected)
    message(FATAL_ERROR "python/LICENSE-pybind11.txt differs from ${pybind11_licence}: copy that file over it.")
  endif()
endif()

pybind11_add_module(_core MODULE src/bindings.cpp)
target_link_libraries(_core PRIVATE ethorithm::ethorithm)
install(TARGETS _core DESTINATION ethorithm)
