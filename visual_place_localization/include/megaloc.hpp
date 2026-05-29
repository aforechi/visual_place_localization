/// Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL)
/// SPDX-License-Identifier: AGPL-3.0-or-later
///
/// @file megaloc.hpp
/// @brief Declares the MegaLoc visual place recognition backend.
/// @details Defines the MegaLoc ONNX inference wrapper and the FAISS-backed
/// descriptor database used for retrieval with cosine-like similarity. The
/// interfaces in this file handle model inference, descriptor insertion, and
/// nearest-neighbor query operations for MegaLoc descriptors.
/// @author Valter Piedade
/// @author Pedro Miraldo

#ifndef MEGALOC_HPP
#define MEGALOC_HPP

// Standard includes
#include <array>
#include <cstdint>
#include <memory>
#include <vector>

// Project includes
#include "inference.hpp"
#include "visual_place_recognition.hpp"

// Third-party includes
#ifdef USE_GPU_DATABASE
#include <faiss/gpu/GpuIndexFlat.h>
#include <faiss/gpu/StandardGpuResources.h>
#else
#include <faiss/IndexFlat.h>
#endif

namespace vpl {
namespace visual_place_recognition {
namespace megaloc {

/// @brief Class for running inference using the MegaLoc ONNX model.
class MegaLoc : public inference::InferenceSession {
public:
  /// Typedef to a std::unique_ptr of type MegaLoc
  using unique_ptr = std::unique_ptr<MegaLoc>;
  /// Typedef to a std::shared_ptr of type MegaLoc
  using shared_ptr = std::shared_ptr<MegaLoc>;
  /// Typedef to a std::weak_ptr of type MegaLoc
  using weak_ptr = std::weak_ptr<MegaLoc>;

  /// Size of the descriptors from MegaLoc.
  static constexpr int _descriptorSize = 8448;

  /// @brief Constructs a MegaLoc::unique_ptr object.
  /// @param pathToModel_ Path to the ONNX model to load.
  /// @param warmUpGpu_ Flag to set the usage of CUDA and warm up the GPU
  /// (default: True).
  /// @param cudaDeviceId_ CUDA device identifier.
  /// @return Unique pointer to a newly created `MegaLoc`.
  static MegaLoc::unique_ptr make_unique(
      const std::string& pathToModel_,
      const bool warmUpGpu_ = true,
      const int cudaDeviceId_ = 0) {
    return std::make_unique<MegaLoc>(pathToModel_, warmUpGpu_, cudaDeviceId_);
  }

  /// @brief Constructs a MegaLoc::shared_ptr object.
  /// @param pathToModel_ Path to the ONNX model to load.
  /// @param warmUpGpu_ Flag to set the usage of CUDA and warm up the GPU
  /// (default: True).
  /// @param cudaDeviceId_ CUDA device identifier.
  /// @return Shared pointer to a newly created `MegaLoc`.
  static MegaLoc::shared_ptr make_shared(
      const std::string& pathToModel_,
      const bool warmUpGpu_ = true,
      const int cudaDeviceId_ = 0) {
    return std::make_shared<MegaLoc>(pathToModel_, warmUpGpu_, cudaDeviceId_);
  }

  /// @brief Construct a new MegaLoc object.
  /// This function creates a ONNX environment and session, including loading
  /// a ONNX model to run inference on.
  /// @param pathToModel_ Path to the ONNX model to load.
  /// @param warmUpGpu_ Flag to set the usage of CUDA and warm up the GPU
  /// (default: True)
  /// @param cudaDeviceId_ CUDA device identifier.
  MegaLoc(
      const std::string& pathToModel_,
      const bool warmUpGpu_ = true,
      const int cudaDeviceId_ = 0);

  /// @brief Runs inference on MegaLoc to obtain an image descriptor.
  /// @param inputImage_ Image to run inference on.
  /// @return Global normalized image descriptor produced by MegaLoc.
  std::vector<float> run_inference(const Image& inputImage_);

private:
  /// @brief Runs Megaloc inference with a dummy image.
  /// This improves efficiency of later inference tasks since this will load
  /// the ONNX model and weights and warm up the GPU.
  void __warm_up_gpu();

  /// @brief Required size for the longer edge of the model input image.
  static constexpr int _inputLongEdge = 322;
  /// @brief Mean value applied to each RGB channel during normalization.
  static constexpr std::array<double, 3> _normalizeMean = {0.485, 0.456, 0.406};
  /// @brief Standard deviation applied to each RGB channel normalization.
  static constexpr std::array<double, 3> _normalizeStdDev = {
      0.229,
      0.224,
      0.225};
};

/// @brief Runs Megaloc inference from an image.
/// This function is used to create an image descriptor from an image using
/// the MegaLoc model. The descriptor is returned by reference.
/// @param megaloc_ shared pointer to the MegaLoc inference session to use for
/// inference.
/// @param image_ Image to run inference on.
/// @param descriptor_ Output parameter to return the image descriptor obtained
/// from running inference on the input image.
void run_inference(
    const MegaLoc::shared_ptr megaloc_,
    const Image& image_,
    std::vector<float>& descriptor_);

}  // namespace megaloc

/// @brief MegaLocDatabase is a visual place recognition object that creates
/// image descriptors using MegaLoc and keeps them in a database
/// for search.
class MegaLocVisualPlaceRecognition : public VisualPlaceRecognition {
public:
  /// Typedef to a shared_ptr of type MegaLocVisualPlaceRecognition.
  using shared_ptr = std::shared_ptr<MegaLocVisualPlaceRecognition>;
  /// Typedef to a weak_ptr of type MegaLocVisualPlaceRecognition.
  using weak_ptr = std::weak_ptr<MegaLocVisualPlaceRecognition>;

  /// @brief Constructs a new MegaLocVisualPlaceRecognition object.
  /// @param onnxModelPath Path to the ONNX model to load for inference.
  /// @param cudaDeviceId_ CUDA device identifier.
  /// @return Shared pointer to a newly created `MegaLocVisualPlaceRecognition`.
  static MegaLocVisualPlaceRecognition::shared_ptr make_shared(
      const std::string& onnxModelPath_,
      const int cudaDeviceId_ = 0) {
    return std::make_shared<MegaLocVisualPlaceRecognition>(
        onnxModelPath_,
        cudaDeviceId_);
  }

  /// @brief Constructs a new MegaLocVisualPlaceRecognition object.
  /// @param onnxModelPath_ Path to the ONNX model to load for inference.
  /// @param cudaDeviceId_ CUDA device identifier.
  MegaLocVisualPlaceRecognition(
      const std::string& onnxModelPath_,
      const int cudaDeviceId_ = 0);

  /// @brief Destroy the MegaLocVisualPlaceRecognition object.
  ~MegaLocVisualPlaceRecognition();

  /// @brief Explicitly releases resources in a safe order.
  void shutdown() noexcept override;

  /// @brief Creates and adds the image descriptor to the database.
  /// @param image_ image.
  /// @param descriptors_ list of all descriptors extracted from the image.
  /// @param descriptor_ output image descriptor.
  inline void add_to_database(
      const Image& image_,
      const std::vector<std::vector<float>>& descriptors_,
      std::vector<float>& descriptor_) override {
    (void)descriptors_;  // Unused parameter
    // Creates the image descriptor
    descriptor_ = this->compute_descriptor(image_);
    // Adds the descriptor to the database for later search
    __add_to_database(descriptor_);
    return;
  }

  /// @brief Computes the image descriptor from the image or its keypoint
  /// descriptors.
  /// @param image_ image.
  /// @param descriptors_ list of all descriptors extracted from the image.
  /// @return std::vector<float> image descriptor.
  inline std::vector<float> compute_descriptor(
      const Image& image_,
      const std::vector<std::vector<float>>& descriptors_ = {}) override {
    (void)descriptors_;  // Unused parameter
    // Creates the image descriptor using MegaLoc
    return _inferenceModel->run_inference(image_);
  }

  /// @brief Validates a similarity score. Checks if the score is better than
  /// a certain threshold score.
  /// With MegaLoc (cosine similarity score), higher scores are better.
  /// @param score_ similarity score.
  /// @param threshold_ similarity score threshold.
  /// @return true if the score if better than the threshold,
  /// false otherwise.
  inline bool valid_similarity_score(
      const double score_,
      const double threshold_) override {
    return (score_ > threshold_);
  }

  /// @brief Queries the database for similar N image descriptors.
  /// @param keyframeId_ id of the query keyframe.
  /// @param descriptor_ Query image descriptor.
  /// @param topNearestNeighbors_ Maximum number of keyframes to get.
  /// @return query_results Map with the N most similar keyframes IDs and
  /// the respective scores.
  query_results query_database(
      const uint32_t keyframeId_,
      const std::vector<float>& descriptor_,
      const int topNearestNeighbors_ = 10) override;

  /// @brief Computes a similarity score between two image descriptors.
  /// @param descriptor1_ Descriptor 1.
  /// @param descriptor2_ Descriptor 2.
  /// @return double Similarity score.
  double compute_similarity_score(
      const std::vector<float>& descriptor1_,
      const std::vector<float>& descriptor2_) override;

  /// @brief Computes a similarity score between an image descriptor and
  /// a list of several image descriptors.
  /// @param descriptor_ image descriptor.
  /// @param descriptors_ list of image descriptors.
  /// @param factor_ factor to be applied to the score (default: 1.0).
  /// @return double Similarity score.
  double compute_similarity_score(
      const std::vector<float>& descriptor_,
      const std::vector<std::vector<float>>& descriptors_,
      const double factor_ = 1.0) override;

private:
  /// @brief Adds the image descriptor to the database.
  /// @param descriptor_ image descriptor
  inline void __add_to_database(const std::vector<float>& descriptor_) {
    // Adds the descriptor to the database for later search
    this->_database->add(1, descriptor_.data());
    return;
  }

  /// Unique pointer to the MegaLoc inference session to use for inference.
  megaloc::MegaLoc::unique_ptr _inferenceModel;
  /// Flag to indicate if the visual place recognition object has been shutdown.
  bool _is_shutdown = false;

#ifdef USE_GPU_DATABASE
  /// Database search method (IndexFlatIP for inner product) using GPU resources
  std::shared_ptr<faiss::gpu::GpuIndexFlatIP> _database;
  /// GPU resources for the database search method
  std::shared_ptr<faiss::gpu::StandardGpuResources> _gpu_resources;
#else
  /// Database search method (IndexFlatIP for inner product) using CPU resources
  std::shared_ptr<faiss::IndexFlatIP> _database;
#endif
};

}  // namespace visual_place_recognition
}  // namespace vpl

#endif  // MEGALOC_HPP
