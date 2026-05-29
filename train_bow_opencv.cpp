/// Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL)
/// SPDX-License-Identifier: AGPL-3.0-or-later
///
/// @file train_bow_opencv.cpp
/// @brief Trains an OpenCV Bag-of-Words vocabulary from image descriptors.
/// @details Loads image files, extracts SIFT descriptors, applies RootSIFT
/// normalization, and clusters descriptors with OpenCV k-means. The resulting
/// visual vocabulary is serialized for later BoW descriptor extraction.
/// This executable is used as an offline asset-preparation step.
/// @author Valter Piedade
/// @author Pedro Miraldo

#include <chrono>
#include <cstdlib>
#include <opencv2/opencv.hpp>
#ifdef WITH_CUDA
#include <cudaImage.h>
#include <cudaSift.h>
#endif  //WITH_CUDA

#include <print>

/// @brief Applies RootSIFT normalization in place.
/// @param descriptors_ Descriptor matrix where each row is a local feature.
void computeRootSIFTDescriptors(cv::Mat& descriptors_) {
  cv::Mat rootSiftDesc =
      descriptors_.clone();  ///< Copy for intermediate normalization.
  // Normalize each descriptor (each row is a different descriptor)
  for (int i = 0; i < rootSiftDesc.rows; i++)
    rootSiftDesc.row(i) /=
        (cv::norm(rootSiftDesc.row(i), cv::NORM_L1));  // L1 normalization
  // Perform sqrt on the whole descriptor matrix
  cv::sqrt(rootSiftDesc, descriptors_);
}

/// @brief Entry point for BoW vocabulary training.
/// @param argc_ Number of command-line arguments.
/// @param argv_ Command-line arguments:
/// `argv_[1]` dataset name and `argv_[2]` image-folder path.
/// @return Exit status code (`0` for success, failure otherwise).
int main(int argc_, char** argv_) {
  using std::println;

  if (argc_ != 3) {
    println("Invalid command!");
    println(
        "Example: ./create_vocabulary <dataset_name> <path_to_images_folder>");
    exit(EXIT_FAILURE);
  }

  /// @brief Input and training settings.

  std::string imgFile =
      std::string(argv_[2]) + "/*.png";  ///< Glob pattern for source images.
  const int numberOfFeatures =
      3000;  ///< Number of SIFT features extracted per image.
  const int maxIterations = 100;  ///< Maximum k-means iterations.
  const double accuracy = 0.001;  ///< K-means convergence epsilon.
  const int dictionarySize =
      1000;               ///< Number of visual words in the vocabulary.
  const int retries = 1;  ///< Number of k-means restarts.
  std::string outputFileName =
      "voc_opencv_" + std::string(argv_[1]);  ///< Output vocabulary filename.

  /// @brief Local feature extraction stage.

  std::vector<cv::String> imgName;  ///< List of image file paths.
  cv::glob(imgFile, imgName, false);
  std::vector<cv::Mat> features;  ///< Per-image descriptor matrices.

  // Run through images and compute features
  for (int i = 0; i < imgName.size(); i++) {

    println("Processing image {}/{}", i, imgName.size() - 1);

    std::vector<cv::KeyPoint>
        keypoints;       ///< Keypoints extracted from current image.
    cv::Mat descriptor;  ///< Descriptor matrix for current image.

    // #ifdef WITH_CUDA
    //         cv::Mat input = cv::imread(imgName[i]);
    //         cv::Mat imgFloat;
    //         input.convertTo(imgFloat, CV_32FC1);

    //         // Reserve memory space for a whole bunch of SIFT features.
    //         SiftData siftData;
    //         int maxKeypoints = numberOfFeatures;
    //         InitSiftData(siftData, maxKeypoints, true, true);

    //         // Memory on host side already allocated by OpenCV is reused.
    //         CudaImage img;
    //         img.Allocate(imgFloat.size().width, imgFloat.size().height, iAlignUp(imgFloat.size().width, 128), false, NULL, (float*)imgFloat.data);
    //         // Download image from host to device
    //         img.Download();

    //         // Extract SIFT features
    //         int numOctaves = 3;     // Number of octaves in Gaussian pyramid
    //         float initBlur = 1.5f;  // Amount of initial Gaussian blurring in standard deviations
    //         float thresh = 1.0f;    // Threshold on difference of Gaussians for feature pruning
    //         float minScale = 1.0f;  // Minimum acceptable scale to remove fine-scale features
    //         bool upScale = false;   // Whether to upscale image before extraction
    //         ExtractSift(siftData, img, numOctaves, initBlur, thresh, minScale, upScale);

    //         // Convert SiftData to Keypoints
    //         keypoints.resize(siftData.numPts);
    //         cv::parallel_for_(cv::Range(0, siftData.numPts), [&](const cv::Range& range) {
    //             for (int r = range.start; r < range.end; r++)
    //             {
    //                 keypoints[r] = cv::KeyPoint(cv::Point2f(siftData.h_data[r].xpos, siftData.h_data[r].ypos),
    //                                             siftData.h_data[r].scale,
    //                                             siftData.h_data[r].orientation,
    //                                             siftData.h_data[r].score,
    //                                             siftData.h_data[r].subsampling,
    //                                             siftData.h_data[r].match);
    //             }
    //         });

    //         // Convert SiftData to Mat Descriptor
    //         std::vector<float> data;
    //         for (int i = 0; i < siftData.numPts; i++) {
    //             data.insert(data.end(), siftData.h_data[i].data, siftData.h_data[i].data + 128);
    //         }
    //         cv::Mat tempDescriptor(siftData.numPts, 128, CV_32FC1, &data[0]);
    //         tempDescriptor.copyTo(descriptor); // Inefficient!

    //         // Normalization similar to OpenCV descriptors
    //         int len = 128;
    //         for (size_t i = 0; i < siftData.numPts; i++) {
    //             float nrm2 = 0;
    //             for(size_t k = 0; k < len; k++) {
    //                 nrm2 += descriptor.at<float>(i,k)*descriptor.at<float>(i,k);
    //             }
    //             float thr = std::sqrt(nrm2)*0.2f;
    //             for(size_t j = 0, nrm2 = 0; j < len; j++ ) {
    //                 float val = std::min(descriptor.at<float>(i,j), thr);
    //                 descriptor.at<float>(i,j) = val;
    //                 nrm2 += val*val;
    //             }
    //             nrm2 = 512.f/std::max(std::sqrt(nrm2), FLT_EPSILON);
    //             for(size_t k = 0; k < len; k++ ) {
    //                 descriptor.at<float>(i,k) = cv::saturate_cast<uchar>(descriptor.at<float>(i,k)*nrm2);
    //             }
    //         }
    //         computeRootSIFTDescriptors(descriptor);         // compute rootSIFT descriptors
    //         features.push_back(descriptor);                 //store descriptor in a matrix
    //         // Free space allocated from SIFT features
    //         FreeSiftData(siftData);
    // #else //WITH_CUDA
    cv::Mat input = cv::imread(
        imgName[i],
        cv::IMREAD_GRAYSCALE);  ///< Current grayscale image.
    cv::Ptr<cv::Feature2D> feat =
        cv::SIFT::create(numberOfFeatures);  ///< SIFT feature extractor.
    feat->detect(input, keypoints);          // detect keypoints
    feat->compute(
        input,
        keypoints,
        descriptor);  // compute descriptors from keypoints
    computeRootSIFTDescriptors(descriptor);  // compute rootSIFT descriptors
    features.push_back(descriptor);          // store descriptor in a matrix
                                             // #endif //WITH_CUDA

    // Visualize features
    cv::Mat output;  ///< Visualization image with drawn keypoints.
    cv::drawKeypoints(input, keypoints, output, cv::Scalar::all(-1));
    cv::imshow("Image window", output);
    cv::waitKey(1);
  }
  cv::destroyAllWindows();

  /// @brief Vocabulary clustering and serialization stage.

  // Create trainer object
  cv::TermCriteria terminationCriteria(
      cv::TermCriteria::MAX_ITER | cv::TermCriteria::EPS,
      maxIterations,
      accuracy);
  cv::BOWKMeansTrainer bowTrainer(
      dictionarySize,
      terminationCriteria,
      retries,
      cv::KMEANS_PP_CENTERS);

  // Add the saved descriptors to the trainer
  for (cv::Mat descriptors : features) {
    cv::Mat
        c32f;  ///< Float-converted descriptors required by OpenCV BoW trainer.
    descriptors.convertTo(c32f, CV_32F);
    bowTrainer.add(c32f);
  }

  // trained the vocabulary (kmeans-based)
  println("Clustering ...");
  std::chrono::steady_clock::time_point
      start =  ///< Clustering start timestamp.
      std::chrono::steady_clock::now();
  cv::Mat dictionary =
      bowTrainer.cluster();  ///< Trained BoW vocabulary matrix.
  std::chrono::steady_clock::time_point end =  ///< Clustering end timestamp.
      std::chrono::steady_clock::now();
  println(" done");

  // save the vocabulary
  cv::FileStorage fs(
      outputFileName,
      cv::FileStorage::WRITE);  ///< Vocabulary output stream.
  fs << "vocabulary" << dictionary;
  fs.release();

  const double timeTracking =  ///< Total clustering duration in seconds.
      std::chrono::duration_cast<std::chrono::duration<double>>(end - start)
          .count();
  println("Finished! Clustering took {} sec", timeTracking);

  return EXIT_SUCCESS;
}
