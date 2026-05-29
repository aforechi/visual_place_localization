/// Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL)
/// SPDX-License-Identifier: AGPL-3.0-or-later
///
/// @file inference_utils.hpp
/// @brief Declares tensor preprocessing and descriptor postprocessing helpers.
/// @details Provides image-to-tensor conversion utilities used before ONNX
/// model execution and descriptor normalization helpers used after inference.
/// The routines enforce expected channel layouts and tensor dimensions.
/// They are shared by VPR model wrappers to keep preprocessing consistent.
/// @author Valter Piedade
/// @author Pedro Miraldo

#ifndef INFERENCE_UTILS_HPP
#define INFERENCE_UTILS_HPP

#include <array>
#include <vector>
#include <visual_place_recognition.hpp>

namespace Ort {
class Value;
}

namespace vpl {
namespace inference {
namespace utils {

/// @brief Converts a BGR uint8 image in HWC layout into normalized
/// RGB tensor in CHW layout.
/// The output tensor has shape [3, outputSize, outputSize], with bilinear
/// resize and per-channel normalization applied.
/// @param image_ Input image in BGR HWC layout
/// @param outputSize_ Desired output width/height
/// @param normalizeMean_ Per-channel normalization mean for RGB
/// @param normalizeStdDev_ Per-channel normalization std-dev for RGB
/// @return std::vector<float> tensor in CHW order
std::vector<float> preprocess_brg_to_tensor(
    const visual_place_recognition::Image& image_,
    const int outputSize_,
    const std::array<double, 3>& normalizeMean_,
    const std::array<double, 3>& normalizeStdDev_);

/// @brief Converts an RGB uint8 image in HWC layout into normalized
/// RGB tensor in CHW layout.
/// The output tensor has shape [3, outputSize, outputSize], with bilinear
/// resize and per-channel normalization applied.
/// @param image_ Input image in RGB HWC layout.
/// @param outputSize_ Desired output width/height.
/// @param normalizeMean_ Per-channel normalization mean for RGB.
/// @param normalizeStdDev_ Per-channel normalization std-dev for RGB.
/// @return std::vector<float> Tensor in CHW order.
std::vector<float> preprocess_rgb_to_tensor(
    const visual_place_recognition::Image& image_,
    const int outputSize_,
    const std::array<double, 3>& normalizeMean_,
    const std::array<double, 3>& normalizeStdDev_);

/// @brief Validates an ONNX output tensor and returns a L2-normalized
/// descriptor.
/// Expected output shape is [1, descriptorSize_].
/// @param outputTensor_ ONNX output tensor containing descriptor values.
/// @param descriptorSize_ Expected descriptor size.
/// @return Normalized descriptor vector.
std::vector<float> extract_normalized_descriptor(
    const Ort::Value& outputTensor_,
    const int descriptorSize_);

}  // namespace utils
}  // namespace inference
}  // namespace vpl

#endif  // INFERENCE_UTILS_HPP
