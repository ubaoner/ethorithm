# Built only with ETHORITHM_BUILD_FUZZ; see CONTRIBUTING.md. It runs until stopped, so it is not a CTest entry.
add_executable(tsplib_fuzz tsplib_fuzz.cpp)
target_link_libraries(tsplib_fuzz PRIVATE ethorithm::ethorithm)
target_compile_options(tsplib_fuzz PRIVATE -Wall -Wextra -Wpedantic)
if(ETHORITHM_WERROR)
  target_compile_options(tsplib_fuzz PRIVATE -Werror)
endif()
target_link_options(tsplib_fuzz PRIVATE -fsanitize=fuzzer)
