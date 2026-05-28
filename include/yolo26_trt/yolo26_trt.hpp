#pragma once

#include "yolo26_trt/detection.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace yolo26_trt {

struct TensorInfo {
    std::string name;
    std::string mode;
    std::string dtype;
    std::vector<int64_t> shape;
};

class Yolo26TRT {
public:
    explicit Yolo26TRT(const std::string& engine_path);
    ~Yolo26TRT();

    Yolo26TRT(const Yolo26TRT&) = delete;
    Yolo26TRT& operator=(const Yolo26TRT&) = delete;
    Yolo26TRT(Yolo26TRT&&) noexcept;
    Yolo26TRT& operator=(Yolo26TRT&&) noexcept;

    const std::vector<TensorInfo>& tensors() const;
    const TensorInfo& input_tensor() const;
    const TensorInfo& output_tensor() const;

    std::vector<Detection> infer(const cv::Mat& image_bgr, float confidence_threshold = 0.25f);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace yolo26_trt
