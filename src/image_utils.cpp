#include "image_utils.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

namespace yolo26_trt {
namespace {

cv::Mat letterbox(const cv::Mat& image_bgr, int target_width, int target_height, LetterboxMeta* meta)
{
    if (image_bgr.empty()) {
        throw std::invalid_argument("input image is empty");
    }
    if (target_width <= 0 || target_height <= 0) {
        throw std::invalid_argument("target input size must be positive");
    }

    const int original_width = image_bgr.cols;
    const int original_height = image_bgr.rows;
    const float scale = std::min(
        static_cast<float>(target_width) / static_cast<float>(original_width),
        static_cast<float>(target_height) / static_cast<float>(original_height));

    const int resized_width = std::max(1, static_cast<int>(std::round(original_width * scale)));
    const int resized_height = std::max(1, static_cast<int>(std::round(original_height * scale)));
    const int pad_left = (target_width - resized_width) / 2;
    const int pad_top = (target_height - resized_height) / 2;

    cv::Mat resized;
    cv::resize(image_bgr, resized, cv::Size(resized_width, resized_height), 0.0, 0.0, cv::INTER_LINEAR);

    cv::Mat canvas(target_height, target_width, image_bgr.type(), cv::Scalar(114, 114, 114));
    resized.copyTo(canvas(cv::Rect(pad_left, pad_top, resized_width, resized_height)));

    if (meta != nullptr) {
        meta->scale = scale;
        meta->pad_x = static_cast<float>(pad_left);
        meta->pad_y = static_cast<float>(pad_top);
        meta->target_width = target_width;
        meta->target_height = target_height;
    }

    return canvas;
}

}  // namespace

std::vector<float> bgr_letterbox_to_chw_rgb_float(
    const cv::Mat& image_bgr,
    int target_width,
    int target_height,
    LetterboxMeta* meta)
{
    cv::Mat padded = letterbox(image_bgr, target_width, target_height, meta);

    cv::Mat rgb;
    cv::cvtColor(padded, rgb, cv::COLOR_BGR2RGB);

    cv::Mat rgb_float;
    rgb.convertTo(rgb_float, CV_32FC3, 1.0 / 255.0);

    const int area = target_width * target_height;
    std::vector<float> chw(static_cast<std::size_t>(3 * area));

    for (int y = 0; y < target_height; ++y) {
        const auto* row = rgb_float.ptr<cv::Vec3f>(y);
        for (int x = 0; x < target_width; ++x) {
            const int index = y * target_width + x;
            const cv::Vec3f& pixel = row[x];
            chw[static_cast<std::size_t>(index)] = pixel[0];
            chw[static_cast<std::size_t>(area + index)] = pixel[1];
            chw[static_cast<std::size_t>(2 * area + index)] = pixel[2];
        }
    }

    return chw;
}

std::vector<Detection> parse_yolo26_output(
    const float* output,
    std::size_t row_count,
    float confidence_threshold,
    const LetterboxMeta& meta,
    int original_width,
    int original_height)
{
    if (output == nullptr) {
        throw std::invalid_argument("output pointer is null");
    }
    if (original_width <= 0 || original_height <= 0) {
        throw std::invalid_argument("original image size must be positive");
    }
    if (meta.scale <= 0.0f) {
        throw std::invalid_argument("letterbox scale must be positive");
    }

    std::vector<Detection> detections;
    detections.reserve(row_count);

    for (std::size_t i = 0; i < row_count; ++i) {
        const float* row = output + i * 6;
        const float confidence = row[4];
        if (confidence < confidence_threshold) {
            continue;
        }

        float x1 = (row[0] - meta.pad_x) / meta.scale;
        float y1 = (row[1] - meta.pad_y) / meta.scale;
        float x2 = (row[2] - meta.pad_x) / meta.scale;
        float y2 = (row[3] - meta.pad_y) / meta.scale;

        x1 = std::clamp(x1, 0.0f, static_cast<float>(original_width - 1));
        y1 = std::clamp(y1, 0.0f, static_cast<float>(original_height - 1));
        x2 = std::clamp(x2, 0.0f, static_cast<float>(original_width - 1));
        y2 = std::clamp(y2, 0.0f, static_cast<float>(original_height - 1));

        if (x2 <= x1 || y2 <= y1) {
            continue;
        }

        detections.push_back(Detection{
            cv::Rect2f(x1, y1, x2 - x1, y2 - y1),
            confidence,
            static_cast<int>(std::round(row[5])),
        });
    }

    return detections;
}

}  // namespace yolo26_trt
