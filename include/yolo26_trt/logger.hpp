#pragma once

#include <NvInferRuntime.h>

namespace yolo26_trt {

class Logger final : public nvinfer1::ILogger {
public:
    void log(Severity severity, char const* msg) noexcept override;
};

Logger& trt_logger();

}  // namespace yolo26_trt
