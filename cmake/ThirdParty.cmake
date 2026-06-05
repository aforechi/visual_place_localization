# Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

# ---------------------------------------------------------------------------
# Third-party dependencies
# ---------------------------------------------------------------------------
message("-- Configuring third-party dependencies")

### -------------------------------------------------------------------------
### SYSTEM INSTALLATIONS ----------------------------------------------------

# CUDA Toolkit
if(USE_GPU_DATABASE)
  if(NOT CUDAToolkit_ROOT)
    if(DEFINED ENV{CUDA_HOME})
      set(CUDAToolkit_ROOT "$ENV{CUDA_HOME}" CACHE PATH "CUDA Toolkit root")
    else()
      set(CUDAToolkit_ROOT
          "/usr/local/cuda-${CUDA_VERSION}"
          CACHE PATH "CUDA Toolkit root")
    endif()
  endif()

  find_package(CUDAToolkit REQUIRED)
  message("   ==> CUDA Toolkit configured (${CUDAToolkit_VERSION})")
endif()

# OpenCV
find_package(OpenCV QUIET)
set(WITH_BOW OFF)
if(OpenCV_FOUND)
  set(WITH_BOW ON)
  message("   ==> OpenCV configured (BoW enabled)")
else()
  message("   ==> OpenCV not found (BoW disabled)")
endif()

### -------------------------------------------------------------------------
### LOCAL INSTALLATIONS -----------------------------------------------------

# Faiss
find_package(Faiss
  REQUIRED
  PATHS
    ${CMAKE_SOURCE_DIR}/thirdparty/faiss/build/install
    NO_DEFAULT_PATH)
message("   ==> Faiss configured")

# ONNX Runtime
set(ONNXRUNTIME_ROOTDIR "${CMAKE_SOURCE_DIR}/thirdparty/onnxruntime-linux-x64-gpu-1.18.1")
include_directories("${ONNXRUNTIME_ROOTDIR}/include")
link_directories("${ONNXRUNTIME_ROOTDIR}/lib")
