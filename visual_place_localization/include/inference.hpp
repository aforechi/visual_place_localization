/// Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL)
/// SPDX-License-Identifier: AGPL-3.0-or-later
///
/// @file inference.hpp
/// @brief Declares the ONNX Runtime session wrapper used by VPR inference.
/// @details Provides a reusable base class that owns ONNX Runtime environment,
/// session options, and an execution session for model inference. It also
/// exposes helper routines for tensor shape bookkeeping and model execution.
/// Derived classes specialize tensor dimensions and output interpretation for
/// specific visual place recognition models.
/// @author Valter Piedade
/// @author Pedro Miraldo

#ifndef INFERENCE_HPP
#define INFERENCE_HPP

// Standard C++ libraries
#include <functional>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

// Third-party includes
#include <onnxruntime_cxx_api.h>

namespace vpl {
namespace inference {

/// @brief Class for running inference using the ONNX Runtime C++ API.
/// This class creates an ONNX Runtime environment and session, and
/// provides a method to run inference on the loaded model.
class InferenceSession {
public:
  /// shared_ptr pointer of type InferenceSession.
  using shared_ptr = std::shared_ptr<InferenceSession>;

  /// @brief InferenceSession object destructor.
  virtual ~InferenceSession() noexcept;

  /// @brief Explicitly releases resources in a safe order.
  void shutdown() noexcept;

protected:
  /// @brief Construct a new InferenceSession object.
  /// This function creates a ONNX environment and session, and loads
  /// the ONNX model to run inference on.
  /// @param pathToModel_ Path to the ONNX model to load.
  /// @param environmentName_ Name for the ONNX environment.
  /// @param useCuda_ Flag to set the usage of CUDA (default: True).
  /// @param cudaDeviceId_ CUDA device identifier.
  InferenceSession(
      const std::string pathToModel_,
      const std::string environmentName_,
      const bool useCuda_ = true,
      const int cudaDeviceId_ = 0);

  /// @brief Runs inference on the loaded ONNX model.
  /// @param inputs_ Inputs in tensor format (use
  /// vpl::inference::utils::preprocess_to_rgb_chw to create it).
  /// @return std::vector<Ort::Value> Vector of Ort::Value for each output of
  /// the ONNX model.
  std::vector<Ort::Value> __run_model(
      const std::vector<std::vector<float>>& inputs_) const;

  /// @brief Computes the product of all elements in a vector.
  /// @param vector_ Input vector of type int64_t.
  /// @return int64_t product of all vector elements.
  inline int64_t __vector_product(const std::vector<int64_t>& vector_) const {
    return std::accumulate(
        vector_.begin(),
        vector_.end(),
        1,
        std::multiplies<int64_t>());
  }

  /// @brief ONNX Runtime environment shared by inference objects.
  std::unique_ptr<Ort::Env> _ortEnvironment;
  /// @brief ONNX Runtime session options (providers, graph optimization, threads).
  std::unique_ptr<Ort::SessionOptions> _sessionOptions;
  /// @brief ONNX Runtime inference session bound to a model file.
  std::unique_ptr<Ort::Session> _ortSession;

  /// @brief Number of input tensors expected by the loaded ONNX model.
  size_t _numberInputTensors;
  /// @brief Number of output tensors produced by the loaded ONNX model.
  size_t _numberOutputTensors;
  /// @brief Names of model input tensors in ONNX Runtime order.
  std::vector<std::string> _inputTensorsNames;
  /// @brief Names of model output tensors in ONNX Runtime order.
  std::vector<std::string> _outputTensorsNames;
  /// @brief Shape of each input tensor used to allocate ONNX Runtime buffers.
  /// This is populated by derived classes.
  std::vector<std::vector<int64_t>> _inputTensorsDimensions;
  /// @brief Shape of each output tensor used to allocate ONNX Runtime buffers.
  /// This is populated by derived classes.
  std::vector<std::vector<int64_t>> _outputTensorsDimensions;

  /// @brief CUDA device index used when the CUDA execution provider is enabled.
  int _cudaDeviceId = 0;

private:
  /// @brief Saves names and counts of ONNX model input/output tensors.
  void __save_model_settings();
};

}  // namespace inference
}  // namespace vpl

#endif  // INFERENCE_HPP
