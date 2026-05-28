#include "yolo26_trt/logger.hpp"

#include <iostream>

namespace yolo26_trt {

void Logger::log(Severity severity, char const* msg) noexcept
{
    if (severity <= Severity::kWARNING) {
        std::cerr << "[TensorRT] " << msg << '\n';
    }
}

Logger& trt_logger()
{
    static Logger logger;
    return logger;
}

}  // namespace yolo26_trt
