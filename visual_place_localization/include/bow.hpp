/// Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL)
/// SPDX-License-Identifier: AGPL-3.0-or-later
///
/// @file bow.hpp
/// @brief Declares the Bag-of-Words visual place recognition backend.
/// @details Defines the OpenCV-based BoW descriptor extractor and the FAISS
/// search wrapper used for BoW place retrieval. The classes in this file cover
/// descriptor computation, descriptor insertion into the search index, and
/// nearest-neighbor queries with similarity scoring.
/// @author Valter Piedade
/// @author Pedro Miraldo

#ifndef BOW_HPP
#define BOW_HPP

#if WITH_BOW

// Standard C++ libraries
#include <memory>
#include <string>
#include <vector>

// Project includes
#include "visual_place_recognition.hpp"

// Third-party includes
#include <opencv2/opencv.hpp>
#ifdef USE_GPU_DATABASE
#include <faiss/gpu/GpuIndexFlat.h>
#include <faiss/gpu/StandardGpuResources.h>
#else
#include <faiss/IndexFlat.h>
#endif

namespace vpl {
namespace visual_place_recognition {
namespace bow {

/// @brief Implementation of Bag-Of-Words using OpenCV.
class BagOfWords {
public:
  /// Typedef for a std::unique_ptr of type BagOfWords.
  using unique_ptr = std::unique_ptr<BagOfWords>;
  /// Typedef for a std::shared_ptr of type BagOfWords.
  using shared_ptr = std::shared_ptr<BagOfWords>;
  /// Typedef for a std::weak_ptr of type BagOfWords.
  using weak_ptr = std::weak_ptr<BagOfWords>;

  /// @brief Fixed descriptor size produced by the BoW vocabulary.
  static constexpr int _descriptorSize = 1000;

  /// @brief Create a new BagOfWords::unique_ptr object.
  /// @param vocabularyPath_ Path to the BoW vocabulary file.
  /// @return Unique pointer to a newly created `BagOfWords`.
  static BagOfWords::unique_ptr make_unique(
      const std::string& vocabularyPath_) {
    return std::make_unique<BagOfWords>(vocabularyPath_);
  }

  /// @brief Create a new BagOfWords::shared_ptr object.
  /// @param vocabularyPath_ Path to the BoW vocabulary file.
  /// @return Shared pointer to a newly created `BagOfWords`.
  static BagOfWords::shared_ptr make_shared(
      const std::string& vocabularyPath_) {
    return std::make_shared<BagOfWords>(vocabularyPath_);
  }

  /// @brief BagOfWords class constructor.
  /// @param vocabularyPath_ Path to the BoW vocabulary file.
  BagOfWords(const std::string& vocabularyPath_);

  /// @brief Computes a BoW descriptor from local keypoint descriptors.
  /// @param descriptors_ Local feature descriptors extracted for one image.
  /// @return BoW descriptor vector used for database indexing/search.
  std::vector<float> compute_bow(
      const std::vector<std::vector<float>>& descriptors_);

private:
  /// @brief OpenCV BoW extractor configured with the loaded vocabulary.
  std::unique_ptr<cv::BOWImgDescriptorExtractor> _bowExtractor;
};

}  // namespace bow

/// @brief BowDatabase is a visual place recognition object that creates
/// image descriptors using Bag-Of-Words and keeps them in a database
/// for search.
class BowVisualPlaceRecognition : public VisualPlaceRecognition {
public:
  /// Typedef for a std::shared_ptr of type BowVisualPlaceRecognition.
  using shared_ptr = std::shared_ptr<BowVisualPlaceRecognition>;
  /// Typedef for a std::weak_ptr of type BowVisualPlaceRecognition.
  using weak_ptr = std::weak_ptr<BowVisualPlaceRecognition>;

  /// @brief Constructs a new BowVisualPlaceRecognition object.
  /// @param vocabularyPath_ Path to the BoW vocabulary file.
  /// @param cudaDeviceId_ CUDA device identifier for the FAISS database.
  /// @return Shared pointer to a newly created `BowVisualPlaceRecognition`.
  static BowVisualPlaceRecognition::shared_ptr make_shared(
      const std::string& vocabularyPath_,
      const int cudaDeviceId_ = 0) {
    return std::make_shared<BowVisualPlaceRecognition>(
        vocabularyPath_,
        cudaDeviceId_);
  }

  /// @brief Constructs a new BowVisualPlaceRecognition object.
  /// @param vocabularyPath_ Path to the BoW vocabulary file.
  /// @param cudaDeviceId_ CUDA device identifier for the FAISS database.
  BowVisualPlaceRecognition(
      const std::string& vocabularyPath_,
      const int cudaDeviceId_ = 0);

  /// @brief Destroys the BowVisualPlaceRecognition object.
  ~BowVisualPlaceRecognition();

  /// @brief Explicitly releases resources in a safe order.
  void shutdown() noexcept override;

  /// @brief Creates and adds the image descriptor to the database.
  /// @param image_ keyframe image.
  /// @param descriptors_ list of all descriptors extracted from the keyframe.
  /// @param descriptor_ output image descriptor.
  inline void add_to_database(
      const Image& image_,
      const std::vector<std::vector<float>>& descriptors_,
      std::vector<float>& descriptor_) override {
    // Creates the image descriptor
    descriptor_ = this->compute_descriptor(image_, descriptors_);
    // Adds the descriptor to the database for later search
    __add_to_database(descriptor_);
    return;
  }

  /// @brief Computes the image descriptor from the image or its keypoint
  /// descriptors.
  /// @param image_ image (unused parameter for BoW).
  /// @param descriptors_ list of all descriptors extracted from the image.
  /// @return std::vector<float> image descriptor.
  inline std::vector<float> compute_descriptor(
      const Image& image_,
      const std::vector<std::vector<float>>& descriptors_) override {
    (void)image_;  // Unused parameter
    // Creates the image descriptor
    return _bow->compute_bow(descriptors_);
  }

  /// @brief Validates a similarity score. Checks if the score is better than
  /// a certain threshold score.
  /// With BoW (L2 similarity score), lower scores are better.
  /// @param score similarity score.
  /// @param threshold similarity score threshold.
  /// @return true if the score if better than the threshold,
  /// false otherwise.
  inline bool valid_similarity_score(
      const double score_,
      const double threshold_) override {
    return (score_ < threshold_);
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
  /// @param descriptor_ image descriptor.
  inline void __add_to_database(const std::vector<float>& descriptor_) {
    // Adds the descriptor to the database for later search
    _database->add(1, descriptor_.data());
    return;
  }

  /// Unique pointer to the Bag-of-Words object.
  bow::BagOfWords::unique_ptr _bow;
  /// Flag to indicate if the visual place recognition object has been shutdown.
  bool _is_shutdown = false;

#ifdef USE_GPU_DATABASE
  /// Database search method (IndexFlatL2 for L2 distance) using GPU resources
  std::shared_ptr<faiss::gpu::GpuIndexFlatL2> _database;
  /// GPU resources for the database search method
  std::shared_ptr<faiss::gpu::StandardGpuResources> _gpu_resources;
#else
  /// Database search method (IndexFlatL2 for L2 distance) using CPU resources
  std::shared_ptr<faiss::IndexFlatL2> _database;
#endif
};

}  // namespace visual_place_recognition
}  // namespace vpl

#endif  // WITH_BOW

#endif  // BOW_HPP
