/// Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL)
/// SPDX-License-Identifier: AGPL-3.0-or-later
///
/// @file bow_test.cpp
/// @brief Defines unit tests for visual place recognition object lifecycle.
/// @details Exercises construction and destruction paths for the public factory
/// API under GoogleTest. The test confirms that a configured backend can be
/// instantiated without throwing exceptions. It serves as a regression guard
/// for basic VPR object allocation behavior.
/// @author Valter Piedade
/// @author Pedro Miraldo

#include <gtest/gtest.h>

#include <visual_place_localization.hpp>
#include "visual_place_recognition.hpp"

/// @brief Verifies that a VPR backend can be allocated and released safely.
TEST(AllocateAndDeallocate, PointMap) {
  using vpl::visual_place_recognition::VisualPlaceRecognition;
  using vpl::visual_place_recognition::VisualPlaceRecognitionMethod;

  bool ok =
      false;  ///< Indicates whether backend creation finished successfully.
  EXPECT_NO_THROW({
    VisualPlaceRecognition::Config config;  ///< Runtime backend configuration.
    config._method = VisualPlaceRecognitionMethod::MEGALOC;

    /// Shared handle to the newly created visual place recognition backend.
    VisualPlaceRecognition::shared_ptr visualRecognition =
        VisualPlaceRecognition::create(config);

    ok = true;
  });
  EXPECT_TRUE(ok);
}
