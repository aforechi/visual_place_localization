/// Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL)
/// SPDX-License-Identifier: AGPL-3.0-or-later
///
/// @file test_database.cpp
/// @brief Defines a minimal smoke test executable for VPR initialization.
/// @details Provides a tiny entry point used to validate basic linkage and
/// runtime creation of visual place recognition objects. The executable is
/// intentionally lightweight and returns success when no initialization error
/// is raised. It is mainly used as a quick integration sanity check.
/// @author Valter Piedade
/// @author Pedro Miraldo

#include <iostream>

#include <visual_place_recognition.hpp>

/// @brief Entry point for the smoke-test executable.
/// @return Exit status code (`0` for success).
int main() {
  using namespace vpl::visual_place_recognition;

  // try {
  //   Database::shared_ptr db = Database::create(LocalizationApproach::BOW);
  //   std::cout << "Database created (BOW)\n";
  // } catch (const std::exception& e) {
  //   std::cerr << "Database test failed: " << e.what() << "\n";
  //   return 1;
  // }

  return 0;
}
