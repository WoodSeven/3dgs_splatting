if(NOT TARGET depends::eigen)
  if(NOT TARGET options::modern-cpp)
    message(FATAL_ERROR "depends::eigen expects options::modern-cpp")
  endif()
  if(EXISTS "${CMAKE_SOURCE_DIR}/eigen-3.4.0.tar.gz")
    FetchContent_Declare(
      depends-eigen
      URL "${CMAKE_SOURCE_DIR}/eigen-3.4.0.tar.gz"
    )
  else()
    FetchContent_Declare(
      depends-eigen
      GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
      GIT_TAG        3.4.0
    )
  endif()
  FetchContent_GetProperties(depends-eigen)
  if(NOT depends-eigen_POPULATED)
    message(STATUS "Fetching Eigen3 sources")
    # Header-only dependency: avoid Eigen's unrelated compiler/tests/Fortran probes.
    FetchContent_Populate(depends-eigen)
    message(STATUS "Fetching Eigen3 sources - done")
  endif()
  add_library(depends::eigen INTERFACE IMPORTED GLOBAL)
  target_link_libraries(depends::eigen INTERFACE options::modern-cpp)
  target_include_directories(depends::eigen INTERFACE ${depends-eigen_SOURCE_DIR})
  add_library(Eigen3::Eigen ALIAS depends::eigen)
  set(depends-eigen-source-dir ${depends-eigen_SOURCE_DIR} CACHE INTERNAL "" FORCE)
  mark_as_advanced(depends-eigen-source-dir)
endif()
