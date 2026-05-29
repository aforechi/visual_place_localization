# Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

## to generate a compile_commands.json file
add_definitions(-DCMAKE_EXPORT_COMPILE_COMMANDS)

# This is a very important option, that allows the user
# to run the clang-format to the source code, to make sure
# that the code is well formatted according to what was defined
# by the authors of this framework.
# set(CLANG_RUN ON CACHE STRING "Option to run the clang-format")
# if(CLANG_RUN)
#   message("OPTIONS: To run the clang-format on all the hpp and cpp files")
#   message("WARNING: CLANG_RUN option is still not working....")
# endif()

# Not showing all the warning related to the
# deprecated functionalities
set(HIDE_WARNINGS ON CACHE BOOL "Ignoring all the deprecated warnings")
if(HIDE_WARNINGS)
  message("OPTIONS: Hiding all the deprecated warnings")
  add_compile_options(-Wno-deprecated)
else()
  add_compile_options(-Wall)
endif()

# Define the version of the CUDA to be used
# Tested CUDA_VERSION: 12.1, 12.2, 12.3, 12.4, 12.5. We suggest using
# environment module to have different versions of CUDA and C++ if needed.
if(DEFINED ENV{CUDA_VERSION})
  set(CUDA_VERSION $ENV{CUDA_VERSION} CACHE STRING "CUDA version to be used")
else()
  set(CUDA_VERSION 12.8 CACHE STRING "CUDA version to be used")
endif()

# To speed up the compilation, and avoid to libraries for cuda
# architectures that will not be used, check and set what is the
# Cuda architecture that is used by your GPU, and set the following
# variable: (set default to 86, which is the architecture of latest gpus)
if(DEFINED ENV{CUDA_ARCH})
  set(CUDA_ARCH $ENV{CUDA_ARCH} CACHE STRING "CUDA architecture to be used")
else()
  set(CUDA_ARCH 86 CACHE STRING "CUDA architecture to be used")
endif()

# Option to run unit tests. Unit tests are important to make sure
# that the code is working as expected after any modification.
# By default, unit tests are disabled.
set(BUILD_TESTS OFF CACHE BOOL "Build unit tests")
if(BUILD_TESTS)
  message("Building unit tests")
  add_definitions(-DBUILD_TESTS)
endif()

# Option to control library linkage type.
# ON  -> build shared library (.so)
# OFF -> build static library (.a)
set(BUILD_SHARED ON CACHE BOOL "Build shared library")

set(USE_GPU_DATABASE ON CACHE BOOL "Use GPU database")
if(USE_GPU_DATABASE)
  add_definitions(-DUSE_GPU_DATABASE)
endif()
