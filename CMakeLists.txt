cmake_minimum_required(VERSION 3.20)

project(brnperm VERSION 0.1.0 LANGUAGES CXX)

option(BRNPERM_BUILD_PYTHON "Build Python extension module" ON)
option(BRNPERM_BUILD_TESTS "Build C++ tests" ON)
option(BRNPERM_ENABLE_OPENMP "Enable OpenMP if available" ON)
option(BRNPERM_BUILD_BENCH "Build benchmarks" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

add_library(brnperm_core
  src/brnperm/version.cpp
  src/brnperm/deterministic_rng.cpp
  src/brnperm/correlation.cpp
  src/brnperm/permutation_test.cpp
  src/brnperm/multiple_testing.cpp
  src/brnperm/bayesian_grouped.cpp
)

target_include_directories(brnperm_core
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

target_compile_features(brnperm_core PUBLIC cxx_std_20)

if(MSVC)
  target_compile_options(brnperm_core PRIVATE /W4)
else()
  target_compile_options(brnperm_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(BRNPERM_ENABLE_OPENMP)
  find_package(OpenMP)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(brnperm_core PUBLIC OpenMP::OpenMP_CXX)
    target_compile_definitions(brnperm_core PUBLIC BRNPERM_HAS_OPENMP=1)
  endif()
endif()

add_executable(brnperm_cli src/brnperm_cli/main.cpp)
target_link_libraries(brnperm_cli PRIVATE brnperm_core)

if(BRNPERM_BUILD_TESTS)
  include(CTest)
  enable_testing()

  include(FetchContent)
  FetchContent_Declare(
    Catch2
    GIT_REPOSITORY https://github.com/catchorg/Catch2.git
    GIT_TAG v3.5.4
  )
  FetchContent_MakeAvailable(Catch2)

  add_executable(brnperm_tests
    tests/cpp/test_correlation.cpp
    tests/cpp/test_deterministic_rng.cpp
    tests/cpp/test_permutation_test.cpp
    tests/cpp/test_pooled_null.cpp
    tests/cpp/test_performance_kernels.cpp
    tests/cpp/test_bayesian_grouped.cpp
    tests/cpp/test_bayesian_permutation_test.cpp
  )
  target_link_libraries(brnperm_tests PRIVATE brnperm_core Catch2::Catch2WithMain)
  add_test(NAME brnperm_tests COMMAND brnperm_tests)
endif()

if(BRNPERM_BUILD_BENCH)
  add_executable(brnperm_bench bench/bench_main.cpp)
  target_link_libraries(brnperm_bench PRIVATE brnperm_core)
endif()

if(BRNPERM_BUILD_PYTHON)
  include(FetchContent)
  FetchContent_Declare(
    pybind11
    GIT_REPOSITORY https://github.com/pybind/pybind11.git
    GIT_TAG v2.13.1
  )
  FetchContent_MakeAvailable(pybind11)

  pybind11_add_module(_brnperm_ext
    bindings/python/module.cpp
  )
  target_link_libraries(_brnperm_ext PRIVATE brnperm_core)
  target_compile_definitions(_brnperm_ext PRIVATE BRNPERM_VERSION=\"${PROJECT_VERSION}\")
endif()

include(GNUInstallDirs)

install(TARGETS brnperm_core
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

if(BRNPERM_BUILD_PYTHON)
  install(TARGETS _brnperm_ext
    LIBRARY DESTINATION brnperm
    RUNTIME DESTINATION brnperm
  )
endif()
