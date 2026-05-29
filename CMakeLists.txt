# Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

cmake_minimum_required(VERSION 3.20)

# ---------------------------------------------------------------------------
# Export the json file for autocomplete
set(CMAKE_EXPORT_COMPILE_COMMANDS "ON")

# ---------------------------------------------------------------------------
# Project title and version
# This is a C++ project, a V-SLAM library implemented at MERL
# by P. Miraldo and V. Piedade.
project(visual_place_localization
    VERSION 1.0
    LANGUAGES CXX)

# ---------------------------------------------------------------------------
# Add the cmake directory to the path
# and include the modules
list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake)
include(Options)
include(ThirdParty)
include(ExecuteLink)

# ---------------------------------------------------------------------------
# manage RPATH (this is important to make sure the instalation libraries
# are set correctly). These are standard CMake variables that are used
# to control the behavior of the RPATH settings.
set(CMAKE_SKIP_BUILD_RPATH FALSE)
set(CMAKE_BUILD_WITH_INSTALL_RPATH FALSE)
get_target_property(FAISS_LIB faiss IMPORTED_LOCATION_RELEASE)
if(NOT FAISS_LIB)
  get_target_property(FAISS_LIB faiss IMPORTED_LOCATION)
endif()
get_filename_component(FAISS_LIB_DIR "${FAISS_LIB}" DIRECTORY)
set(CMAKE_INSTALL_RPATH
  "${CMAKE_INSTALL_PREFIX}/lib"
  "${FAISS_LIB_DIR}"
  "${ONNXRUNTIME_ROOTDIR}/lib"
)

# ---------------------------------------------------------------------------
# Compile options
add_compile_options(-O3 -fopenmp -mtune=native -march=x86-64-v2)

# Add the c++ standard information
add_compile_options(--std=c++23)
# force colors compilation
add_compile_options(-fdiagnostics-color=always)
# wall for all warnings
add_compile_options(-Wall)
# add the debug information
add_compile_options(-lpthread)
# make sure we use the correct c++
set(CMAKE_CXX_COMPILER g++-14)

# for debug
add_compile_options($<$<CONFIG:Debug>:-DDEBUG=ON>)

# ---------------------------------------------------------------------------
# Add the subdirectories
add_subdirectory(visual_place_localization)  # main library

# ---------------------------------------------------------------------------
# Executable
# ---------------------------------------------------------------------------

add_executable(test_database test_database.cpp)
target_link_libraries(test_database
PRIVATE
  visual_place_recognition
  faiss
)

# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------
if(BUILD_TESTS)
  add_subdirectory(tests)
endif()

# ---------------------------------------------------------------------------
# Install the libraries
# ---------------------------------------------------------------------------

# First creates the install target
install(
  TARGETS
    visual_place_recognition
  EXPORT VisualPlaceLocalizationTargets
    DESTINATION ${CMAKE_INSTALL_PREFIX}/lib
  )

# Then install the targets in the typical installation directory.
# We use the namespace prefix vpl:: to avoid conflicts with other libraries.
install(EXPORT VisualPlaceLocalizationTargets
    DESTINATION ${CMAKE_INSTALL_PREFIX}/lib/cmake/VisualPlaceLocalization
    NAMESPACE vpl:: )

export(EXPORT VisualPlaceLocalizationTargets
    FILE ${CMAKE_SOURCE_DIR}/build/VisualPlaceLocalizationTargets.cmake)

include(CMakePackageConfigHelpers)

configure_package_config_file(
    ${CMAKE_SOURCE_DIR}/VisualPlaceLocalizationConfig.cmake.in
    ${CMAKE_SOURCE_DIR}/build/VisualPlaceLocalizationConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_PREFIX}/lib/cmake/VisualPlaceLocalization
)

install(FILES ${CMAKE_CURRENT_BINARY_DIR}/VisualPlaceLocalizationConfig.cmake
    DESTINATION ${CMAKE_INSTALL_PREFIX}/lib/cmake/VisualPlaceLocalization)
