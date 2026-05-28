#pragma once

#include <opencv2/core.hpp>

namespace yolo26_trt {

struct Detection {
    cv::Rect2f box;
    float confidence = 0.0f;
    int class_id = -1;
};

}  // namespace yolo26_trt
