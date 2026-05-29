/// Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL)
/// SPDX-License-Identifier: AGPL-3.0-or-later
///
/// @file inference_utils.cpp
/// @brief Implements image preprocessing and descriptor normalization helpers.
/// @details Converts image buffers to normalized CHW tensors expected by ONNX
/// models, including bounds checks and bilinear resize logic. It also validates
/// output tensor dimensions and normalizes descriptor vectors to unit norm.
/// These routines are shared by model wrappers to keep inference behavior
/// consistent across backends.
/// @author Valter Piedade
/// @author Pedro Miraldo

#include <onnxruntime_cxx_api.h>
#include <algorithm>
#include <cmath>
#include <inference_utils.hpp>
#include <numeric>
#include <stdexcept>

namespace vpl {
namespace inference {
namespace utils {

/// @brief Converts a BGR image to a normalized RGB tensor in CHW layout.
/// @param image_ Input image in BGR HWC uint8 format.
/// @param outputSize_ Output tensor spatial size (square).
/// @param normalizeMean_ RGB mean values used for normalization.
/// @param normalizeStdDev_ RGB standard deviations used for normalization.
/// @return Flattened CHW tensor with shape `[3, outputSize_, outputSize_]`.
/// @throw std::invalid_argument If image metadata or payload is invalid.
std::vector<float> preprocess_brg_to_tensor(
    const visual_place_recognition::Image& image_,
    const int outputSize_,
    const std::array<double, 3>& normalizeMean_,
    const std::array<double, 3>& normalizeStdDev_) {

  if (image_.empty())
    throw std::invalid_argument(
        "[vpl::inference::utils::preprocess_to_rgb_chw] "
        "Input image is empty.");

  if (image_._channels != 3)
    throw std::invalid_argument(
        "[vpl::inference::utils::preprocess_to_rgb_chw] "
        "Input image must have 3 channels (BGR).");

  if (image_._width <= 0 || image_._height <= 0)
    throw std::invalid_argument(
        "[vpl::inference::utils::preprocess_to_rgb_chw] "
        "Invalid image dimensions.");

  const std::size_t expectedSize = static_cast<std::size_t>(image_._width) *
                                   static_cast<std::size_t>(image_._height) *
                                   static_cast<std::size_t>(image_._channels);
  if (image_._data.size() != expectedSize)
    throw std::invalid_argument(
        "[vpl::inference::utils::preprocess_to_rgb_chw] "
        "Invalid image data size.");

  const int srcHeight = image_._height;
  const int srcWidth = image_._width;
  const std::size_t outputHeight = static_cast<std::size_t>(outputSize_);
  const std::size_t outputWidth = static_cast<std::size_t>(outputSize_);
  const std::size_t channelStride = outputHeight * outputWidth;

  std::vector<float> chw(3 * channelStride);

  auto read_bgr = [&](const int y_, const int x_, const int channel_) -> float {
    const std::size_t idx =
        (static_cast<std::size_t>(y_) * static_cast<std::size_t>(srcWidth) +
         static_cast<std::size_t>(x_)) *
            static_cast<std::size_t>(image_._channels) +
        static_cast<std::size_t>(channel_);
    return static_cast<float>(image_._data[idx]) / 255.0F;
  };

  for (int y = 0; y < outputSize_; ++y) {
    const float srcY = ((static_cast<float>(y) + 0.5F) * srcHeight /
                        static_cast<float>(outputSize_)) -
                       0.5F;
    const int y0 =
        std::clamp(static_cast<int>(std::floor(srcY)), 0, srcHeight - 1);
    const int y1 = std::clamp(y0 + 1, 0, srcHeight - 1);
    const float wy = std::clamp(srcY - static_cast<float>(y0), 0.0F, 1.0F);

    for (int x = 0; x < outputSize_; ++x) {
      const float srcX = ((static_cast<float>(x) + 0.5F) * srcWidth /
                          static_cast<float>(outputSize_)) -
                         0.5F;
      const int x0 =
          std::clamp(static_cast<int>(std::floor(srcX)), 0, srcWidth - 1);
      const int x1 = std::clamp(x0 + 1, 0, srcWidth - 1);
      const float wx = std::clamp(srcX - static_cast<float>(x0), 0.0F, 1.0F);

      for (int rgbChannel = 0; rgbChannel < 3; ++rgbChannel) {
        // Input is BGR, output must be RGB.
        const int bgrChannel = 2 - rgbChannel;

        const float topLeft = read_bgr(y0, x0, bgrChannel);
        const float topRight = read_bgr(y0, x1, bgrChannel);
        const float bottomLeft = read_bgr(y1, x0, bgrChannel);
        const float bottomRight = read_bgr(y1, x1, bgrChannel);

        const float top = ((1.0F - wx) * topLeft) + (wx * topRight);
        const float bottom = ((1.0F - wx) * bottomLeft) + (wx * bottomRight);
        float value = ((1.0F - wy) * top) + (wy * bottom);

        value = static_cast<float>(
            (value - static_cast<float>(normalizeMean_[rgbChannel])) /
            static_cast<float>(normalizeStdDev_[rgbChannel]));

        const std::size_t idx =
            static_cast<std::size_t>(rgbChannel) * channelStride +
            static_cast<std::size_t>(y) * outputWidth +
            static_cast<std::size_t>(x);
        chw[idx] = value;
      }
    }
  }

  return chw;
}

/// @brief Converts an RGB image to a normalized RGB tensor in CHW layout.
/// @param image_ Input image in RGB HWC uint8 format.
/// @param outputSize_ Output tensor spatial size (square).
/// @param normalizeMean_ RGB mean values used for normalization.
/// @param normalizeStdDev_ RGB standard deviations used for normalization.
/// @return Flattened CHW tensor with shape `[3, outputSize_, outputSize_]`.
/// @throw std::invalid_argument If image metadata or payload is invalid.
std::vector<float> preprocess_rgb_to_tensor(
    const visual_place_recognition::Image& image_,
    const int outputSize_,
    const std::array<double, 3>& normalizeMean_,
    const std::array<double, 3>& normalizeStdDev_) {

  if (image_.empty())
    throw std::invalid_argument(
        "[vpl::inference::utils::preprocess_to_rgb_chw] "
        "Input image is empty.");

  if (image_._channels != 3)
    throw std::invalid_argument(
        "[vpl::inference::utils::preprocess_to_rgb_chw] "
        "Input image must have 3 channels (RGB).");

  if (image_._width <= 0 || image_._height <= 0)
    throw std::invalid_argument(
        "[vpl::inference::utils::preprocess_to_rgb_chw] "
        "Invalid image dimensions.");

  const std::size_t expectedSize = static_cast<std::size_t>(image_._width) *
                                   static_cast<std::size_t>(image_._height) *
                                   static_cast<std::size_t>(image_._channels);
  if (image_._data.size() != expectedSize)
    throw std::invalid_argument(
        "[vpl::inference::utils::preprocess_to_rgb_chw] "
        "Invalid image data size.");

  const int srcHeight = image_._height;
  const int srcWidth = image_._width;
  const std::size_t outputHeight = static_cast<std::size_t>(outputSize_);
  const std::size_t outputWidth = static_cast<std::size_t>(outputSize_);
  const std::size_t channelStride = outputHeight * outputWidth;

  std::vector<float> chw(3 * channelStride);

  auto read_rgb = [&](const int y_, const int x_, const int channel_) -> float {
    const std::size_t idx =
        (static_cast<std::size_t>(y_) * static_cast<std::size_t>(srcWidth) +
         static_cast<std::size_t>(x_)) *
            static_cast<std::size_t>(image_._channels) +
        static_cast<std::size_t>(channel_);
    return static_cast<float>(image_._data[idx]) / 255.0F;
  };

  for (int y = 0; y < outputSize_; ++y) {
    const float srcY = ((static_cast<float>(y) + 0.5F) * srcHeight /
                        static_cast<float>(outputSize_)) -
                       0.5F;
    const int y0 =
        std::clamp(static_cast<int>(std::floor(srcY)), 0, srcHeight - 1);
    const int y1 = std::clamp(y0 + 1, 0, srcHeight - 1);
    const float wy = std::clamp(srcY - static_cast<float>(y0), 0.0F, 1.0F);

    for (int x = 0; x < outputSize_; ++x) {
      const float srcX = ((static_cast<float>(x) + 0.5F) * srcWidth /
                          static_cast<float>(outputSize_)) -
                         0.5F;
      const int x0 =
          std::clamp(static_cast<int>(std::floor(srcX)), 0, srcWidth - 1);
      const int x1 = std::clamp(x0 + 1, 0, srcWidth - 1);
      const float wx = std::clamp(srcX - static_cast<float>(x0), 0.0F, 1.0F);

      for (int rgbChannel = 0; rgbChannel < 3; ++rgbChannel) {
        const float topLeft = read_rgb(y0, x0, rgbChannel);
        const float topRight = read_rgb(y0, x1, rgbChannel);
        const float bottomLeft = read_rgb(y1, x0, rgbChannel);
        const float bottomRight = read_rgb(y1, x1, rgbChannel);

        const float top = ((1.0F - wx) * topLeft) + (wx * topRight);
        const float bottom = ((1.0F - wx) * bottomLeft) + (wx * bottomRight);
        float value = ((1.0F - wy) * top) + (wy * bottom);

        value = static_cast<float>(
            (value - static_cast<float>(normalizeMean_[rgbChannel])) /
            static_cast<float>(normalizeStdDev_[rgbChannel]));

        const std::size_t idx =
            static_cast<std::size_t>(rgbChannel) * channelStride +
            static_cast<std::size_t>(y) * outputWidth +
            static_cast<std::size_t>(x);
        chw[idx] = value;
      }
    }
  }

  return chw;
}

/// @brief Validates output tensor shape and returns a normalized descriptor.
/// @param outputTensor_ ONNX output tensor expected to store one descriptor.
/// @param descriptorSize_ Expected descriptor length.
/// @return Descriptor vector normalized to L2 norm when possible.
/// @throw std::invalid_argument If `descriptorSize_` is not positive.
/// @throw std::runtime_error If output tensor shape does not match expectations.
std::vector<float> extract_normalized_descriptor(
    const Ort::Value& outputTensor_,
    const int descriptorSize_) {

  if (descriptorSize_ <= 0)
    throw std::invalid_argument(
        "[vpl::inference::utils::extract_normalized_descriptor] "
        "Descriptor size must be > 0.");

  // Save output descriptor
  const float* outputData = outputTensor_.GetTensorData<float>();

  // Get dimensions of the output data. Expected [1, descriptorSize_].
  const std::vector<int64_t> dimensions =
      outputTensor_.GetTensorTypeAndShapeInfo().GetShape();
  if (dimensions.size() != 2 || dimensions[0] != 1 ||
      dimensions[1] != descriptorSize_)
    throw std::runtime_error(
        "[vpl::inference::utils::extract_normalized_descriptor] "
        "Invalid output tensor shape for descriptor.");

  std::vector<float> normalizedDescriptor(
      outputData,
      outputData + static_cast<std::size_t>(descriptorSize_));

  const float squaredNorm = std::inner_product(
      normalizedDescriptor.begin(),
      normalizedDescriptor.end(),
      normalizedDescriptor.begin(),
      0.0F);
  if (squaredNorm > 0.0F) {
    const float invNorm = 1.0F / std::sqrt(squaredNorm);
    std::transform(
        normalizedDescriptor.begin(),
        normalizedDescriptor.end(),
        normalizedDescriptor.begin(),
        [invNorm](const float value) { return value * invNorm; });
  }

  return normalizedDescriptor;
}

}  // namespace utils
}  // namespace inference
}  // namespace vpl
