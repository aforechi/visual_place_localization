/// Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL)
/// SPDX-License-Identifier: AGPL-3.0-or-later
///
/// @file visual_place_recognition.cpp
/// @brief Implements the visual place recognition backend factory.
/// @details Resolves runtime configuration to concrete backend instances for
/// BoW and MegaLoc implementations. It centralizes assets-path resolution for
/// model/vocabulary loading. The factory also guards unsupported build/runtime
/// combinations by throwing informative exceptions.
/// @author Valter Piedade
/// @author Pedro Miraldo

#include <bow.hpp>
#include <megaloc.hpp>
#include <stdexcept>
#include <visual_place_recognition.hpp>

namespace vpl {
namespace visual_place_recognition {

/// @brief Creates a concrete visual place recognition backend instance.
/// @param config_ Runtime configuration with backend selection and assets root.
/// @return Shared pointer to a concrete `VisualPlaceRecognition` backend.
/// @throw std::runtime_error If BoW is requested without OpenCV support.
/// @throw std::invalid_argument If the requested backend is unsupported.
VisualPlaceRecognition::shared_ptr VisualPlaceRecognition::create(
    const Config& config_) {

  const std::string assets_root = !config_._assets_dir.empty()
                                      ? config_._assets_dir
#ifdef VPL_ASSETS_DIR
                                      : std::string(VPL_ASSETS_DIR)
#else
                                      : std::string("assets")
#endif
      ;

  // Create database according to the selected visual place recognition method
  // Currently supported:
  // BoW -> Bag-of-words database
  // MegaLoc -> MegaLoc network database

  if (config_._method == VisualPlaceRecognitionMethod::BOW) {
#if WITH_BOW
    return BowVisualPlaceRecognition::make_shared(
        assets_root + "/visual_place_recognition/vocabulary",
        config_._cudaDeviceId);
#else
    throw std::runtime_error(
        "[vpl::visual_place_recognition] BoW method requires OpenCV support. "
        "Rebuild with OpenCV found/enabled.");
#endif
  }

  else if (config_._method == VisualPlaceRecognitionMethod::MEGALOC)
    return MegaLocVisualPlaceRecognition::make_shared(
        assets_root +
            "/visual_place_recognition/megaloc_onnx_model/megaloc.onnx",
        config_._cudaDeviceId);

  // If the requested visual place recognition method is not implemented,
  // throw error
  else
    throw std::invalid_argument("Invalid VisualPlaceRecognitionMethod");
}

}  // namespace visual_place_recognition
}  // namespace vpl
