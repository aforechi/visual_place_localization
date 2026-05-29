# Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

include(FetchContent)

FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)

FetchContent_MakeAvailable(googletest)

enable_testing()

add_executable(bow_tests
  tests/bow_test.cpp
)

target_link_libraries(bow_tests
PRIVATE
  visual_place_recognition
  GTest::gtest_main
)

include(GoogleTest)
gtest_discover_tests(bow_tests TEST_PREFIX "bow_tests.")
