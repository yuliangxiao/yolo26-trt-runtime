#pragma once

#include "yolo26_trt/detection.hpp"

#include <cstddef>
#include <vector>

#include <opencv2/core.hpp>

namespace yolo26_trt {

struct LetterboxMeta {
    float scale = 1.0f;
    float pad_x = 0.0f;
    float pad_y = 0.0f;
    int target_width = 0;
    int target_height = 0;
};

std::vector<float> bgr_letterbox_to_chw_rgb_float(
    const cv::Mat& image_bgr,
    int target_width,
    int target_height,
    LetterboxMeta* meta);

std::vector<Detection> parse_yolo26_output(
    const float* output,
    std::size_t row_count,
    float confidence_threshold,
    const LetterboxMeta& meta,
    int original_width,
    int original_height);

}  // namespace yolo26_trt
