/// Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL)
/// SPDX-License-Identifier: AGPL-3.0-or-later
///
/// @file visual_place_recognition.hpp
/// @brief Declares core visual place recognition interfaces and data types.
/// @details Defines shared image/query types and the abstract database
/// interface used by all visual place recognition backends. The factory API
/// instantiates backend implementations from runtime configuration. These
/// interfaces are consumed by callers that add descriptors, query neighbors,
/// and validate similarity scores.
/// @author Valter Piedade
/// @author Pedro Miraldo

#ifndef VISUAL_PLACE_RECOGNITION_HPP
#define VISUAL_PLACE_RECOGNITION_HPP

// Standard C++ libraries
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace vpl {
namespace visual_place_recognition {

/// Type for the results of a query to the database.
using query_results = std::map<uint32_t, double>;

/// Types of visual place recognition approaches.
enum VisualPlaceRecognitionMethod {
  /// Bag-of-Words based visual place recognition.
  BOW,
  /// MegaLoc visual place recognition.
  MEGALOC
};

/// @brief Raw image container in interleaved HWC layout.
/// Data type is 8-bit unsigned integer, with channels in BGR order.
struct Image {
  /// Image width in pixels.
  int _width = 0;
  /// Image height in pixels.
  int _height = 0;
  /// Number of channels in the image (should be 3 for BGR).
  int _channels = 0;
  /// Image data in interleaved HWC layout (BGR order).
  std::vector<std::uint8_t> _data;

  /// @brief Default constructor for an empty image.
  Image() = default;

  /// @brief Constructs an Image with the given dimensions and _data.
  /// @param imageWidth_ Width of the image in pixels.
  /// @param imageHeight_ Height of the image in pixels.
  /// @param imageChannels_ Number of channels in the image (should be 3 for BGR).
  /// @param imageData_ Image data in interleaved HWC layout (BGR order).
  Image(
      const int imageWidth_,
      const int imageHeight_,
      const int imageChannels_,
      std::vector<std::uint8_t> imageData_)
      : _width(imageWidth_),
        _height(imageHeight_),
        _channels(imageChannels_),
        _data(std::move(imageData_)) {
    const std::size_t expectedSize = static_cast<std::size_t>(_width) *
                                     static_cast<std::size_t>(_height) *
                                     static_cast<std::size_t>(_channels);
    if (_width <= 0 || _height <= 0 || _channels <= 0)
      throw std::invalid_argument("Image dimensions/channels must be > 0");
    if (_data.size() != expectedSize)
      throw std::invalid_argument(
          "Image data size does not match _width*_height*channels");
  }

  /// @brief Checks if the image is empty (i.e., has no data).
  /// @return true if the image is empty, false otherwise.
  bool empty() const { return _data.empty(); }
};

/// @brief Abstract class for visual place recognition.
/// This class defines the interface for visual place recognition databases.
/// It provides methods for adding images to the database, querying the
/// database for similar images, and computing similarity scores between
/// image descriptors.
class VisualPlaceRecognition {
public:
  /// @brief Configuration options used by the factory method.
  struct Config {
    /// @brief Visual place recognition backend to instantiate.
    VisualPlaceRecognitionMethod _method;
    /// @brief Optional assets root directory used to locate model/vocabulary files.
    /// When empty, the library uses its compiled-in or default assets path.
    std::string _assets_dir;
    /// @brief CUDA device identifier used by GPU inference/database backends.
    int _cudaDeviceId = 0;
  };

  /// shared_ptr pointer of type VisualPlaceRecognition
  using shared_ptr = std::shared_ptr<VisualPlaceRecognition>;
  /// weak_ptr pointer of type VisualPlaceRecognition
  using weak_ptr = std::weak_ptr<VisualPlaceRecognition>;

  /// @brief Creates a new instantiation of VisualPlaceRecognition.
  /// @param config_ configuration for the database construction
  /// @return VisualPlaceRecognition::shared_ptr pointer to the database
  /// Note: Factory method
  static VisualPlaceRecognition::shared_ptr create(const Config& config_);

  /// @brief Construct a new VisualPlaceRecognition object
  VisualPlaceRecognition() = default;

  /// @brief Destroys the visual place recognition interface.
  virtual ~VisualPlaceRecognition() = default;

  /// @brief Creates and adds the image descriptor to the database.
  /// Image is required for MegaLoc, while descriptors are for BoW.
  /// @param image_ keyframe image.
  /// @param descriptors_ list of all descriptors extracted from the keyframe.
  /// @param descriptor_ image descriptor.
  /// Note: fully virtual method.
  virtual void add_to_database(
      const Image& image_,
      const std::vector<std::vector<float>>& descriptors_,
      std::vector<float>& descriptor_) = 0;

  /// @brief Computes the image descriptor from the image or its keypoint
  /// descriptors.
  /// @param image_ image.
  /// @param descriptors_ list of all descriptors extracted from the image.
  /// @return std::vector<float> image descriptor.
  /// Note: fully virtual method.
  virtual std::vector<float> compute_descriptor(
      const Image& image_,
      const std::vector<std::vector<float>>& descriptors_) = 0;

  /// @brief Queries the database for similar N image descriptors.
  /// @param keyframeId_ id of the query keyframe.
  /// @param descriptor_ Query image descriptor.
  /// @param topNearestNeighbors_ Maximum number of keyframes to get
  /// @return query_results Map with the N most similar keyframes IDs and
  /// the respective scores.
  /// Note: fully virtual method.
  virtual query_results query_database(
      const uint32_t keyframeId_,
      const std::vector<float>& descriptor_,
      const int topNearestNeighbors_ = 10) = 0;

  /// @brief Computes a similarity score between two image descriptors.
  /// @param descriptor1_ Descriptor 1.
  /// @param descriptor2_ Descriptor 2.
  /// @return double Similarity score.
  /// Note: fully virtual method.
  virtual double compute_similarity_score(
      const std::vector<float>& descriptor1_,
      const std::vector<float>& descriptor2_) = 0;

  /// @brief Computes a similarity score between an image descriptor and
  /// a list of several image descriptors.
  /// @param descriptor_ image descriptor.
  /// @param descriptors_ list of image descriptors.
  /// @param factor_ factor to be applied to the score (default: 1.0).
  /// @return double Similarity score.
  /// Note: fully virtual method.
  virtual double compute_similarity_score(
      const std::vector<float>& descriptor_,
      const std::vector<std::vector<float>>& descriptors_,
      const double factor_ = 1.0) = 0;

  /// @brief Validates a similarity score. Checks if the score is better than
  /// a certain threshold score.
  /// @param score_ similarity score.
  /// @param threshold_ similarity score threshold.
  /// @return true if the score is better than the threshold,
  /// false otherwise.
  /// Note: fully virtual method.
  virtual bool valid_similarity_score(
      const double score_,
      const double threshold_) = 0;

  /// @brief Explicitly releases resources in a safe order.
  /// Note: fully virtual method.
  virtual void shutdown() noexcept = 0;
};

}  // namespace visual_place_recognition
}  // namespace vpl

#endif  // VISUAL_PLACE_RECOGNITION_HPP
