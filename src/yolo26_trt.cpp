#include "yolo26_trt/yolo26_trt.hpp"

#include "image_utils.hpp"
#include "yolo26_trt/logger.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <NvInferRuntime.h>
#ifdef YOLO26_TRT_ENABLE_PLUGIN
#include <NvInferPlugin.h>
#endif
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace yolo26_trt {
namespace {

void check_cuda(cudaError_t status, const char* action)
{
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(action) + " failed: " + cudaGetErrorString(status));
    }
}

std::vector<char> read_binary_file(const std::string& path)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        throw std::runtime_error("failed to open engine file: " + path);
    }

    const std::streamsize size = file.tellg();
    if (size <= 0) {
        throw std::runtime_error("engine file is empty: " + path);
    }

    std::vector<char> data(static_cast<std::size_t>(size));
    file.seekg(0, std::ios::beg);
    if (!file.read(data.data(), size)) {
        throw std::runtime_error("failed to read engine file: " + path);
    }

    return data;
}

std::string data_type_name(nvinfer1::DataType dtype)
{
    switch (dtype) {
    case nvinfer1::DataType::kFLOAT:
        return "FP32";
    case nvinfer1::DataType::kHALF:
        return "FP16";
    case nvinfer1::DataType::kINT8:
        return "INT8";
    case nvinfer1::DataType::kINT32:
        return "INT32";
    case nvinfer1::DataType::kBOOL:
        return "BOOL";
    default:
        return "UNKNOWN";
    }
}

std::string io_mode_name(nvinfer1::TensorIOMode mode)
{
    switch (mode) {
    case nvinfer1::TensorIOMode::kINPUT:
        return "INPUT";
    case nvinfer1::TensorIOMode::kOUTPUT:
        return "OUTPUT";
    default:
        return "UNKNOWN";
    }
}

std::vector<int64_t> dims_to_vector(const nvinfer1::Dims& dims)
{
    std::vector<int64_t> shape;
    shape.reserve(static_cast<std::size_t>(dims.nbDims));
    for (int i = 0; i < dims.nbDims; ++i) {
        shape.push_back(static_cast<int64_t>(dims.d[i]));
    }
    return shape;
}

std::string shape_to_string(const std::vector<int64_t>& shape)
{
    std::ostringstream oss;
    oss << '[';
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i != 0) {
            oss << ", ";
        }
        oss << shape[i];
    }
    oss << ']';
    return oss.str();
}

std::size_t checked_volume(const std::vector<int64_t>& shape, const std::string& tensor_name)
{
    if (shape.empty()) {
        throw std::runtime_error("tensor has empty shape: " + tensor_name);
    }

    std::size_t volume = 1;
    for (int64_t dim : shape) {
        if (dim <= 0) {
            throw std::runtime_error(
                "dynamic or invalid tensor shape is not supported for " + tensor_name + ": " + shape_to_string(shape));
        }
        volume *= static_cast<std::size_t>(dim);
    }
    return volume;
}

std::size_t data_type_size(nvinfer1::DataType dtype)
{
    switch (dtype) {
    case nvinfer1::DataType::kFLOAT:
        return sizeof(float);
    case nvinfer1::DataType::kHALF:
        return sizeof(__half);
    case nvinfer1::DataType::kINT8:
        return sizeof(std::int8_t);
    case nvinfer1::DataType::kINT32:
        return sizeof(std::int32_t);
    case nvinfer1::DataType::kBOOL:
        return sizeof(bool);
    default:
        throw std::runtime_error("unsupported TensorRT data type: " + data_type_name(dtype));
    }
}

bool is_float_tensor(nvinfer1::DataType dtype)
{
    return dtype == nvinfer1::DataType::kFLOAT || dtype == nvinfer1::DataType::kHALF;
}

class DeviceBuffer {
public:
    DeviceBuffer() = default;
    ~DeviceBuffer()
    {
        if (ptr_ != nullptr) {
            cudaFree(ptr_);
        }
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    void allocate(std::size_t bytes)
    {
        if (bytes == 0) {
            throw std::runtime_error("cannot allocate zero byte CUDA buffer");
        }
        if (ptr_ != nullptr) {
            check_cuda(cudaFree(ptr_), "cudaFree");
            ptr_ = nullptr;
            bytes_ = 0;
        }
        check_cuda(cudaMalloc(&ptr_, bytes), "cudaMalloc");
        bytes_ = bytes;
    }

    void* data() const
    {
        return ptr_;
    }

    std::size_t bytes() const
    {
        return bytes_;
    }

private:
    void* ptr_ = nullptr;
    std::size_t bytes_ = 0;
};

class CudaStream {
public:
    CudaStream()
    {
        check_cuda(cudaStreamCreate(&stream_), "cudaStreamCreate");
    }

    ~CudaStream()
    {
        if (stream_ != nullptr) {
            cudaStreamDestroy(stream_);
        }
    }

    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;

    cudaStream_t get() const
    {
        return stream_;
    }

private:
    cudaStream_t stream_ = nullptr;
};

}  // namespace

class Yolo26TRT::Impl {
public:
    explicit Impl(const std::string& engine_path)
    {
#ifdef YOLO26_TRT_ENABLE_PLUGIN
        if (!initLibNvInferPlugins(&trt_logger(), "")) {
            throw std::runtime_error("failed to initialize TensorRT plugins");
        }
#endif

        std::vector<char> engine_data = read_binary_file(engine_path);

        runtime_.reset(nvinfer1::createInferRuntime(trt_logger()));
        if (!runtime_) {
            throw std::runtime_error("failed to create TensorRT runtime");
        }

        engine_.reset(runtime_->deserializeCudaEngine(engine_data.data(), engine_data.size()));
        if (!engine_) {
            throw std::runtime_error("failed to deserialize TensorRT engine");
        }

        context_.reset(engine_->createExecutionContext());
        if (!context_) {
            throw std::runtime_error("failed to create TensorRT execution context");
        }

        collect_tensors();
        prepare_io();
    }

    const std::vector<TensorInfo>& tensors() const
    {
        return tensors_;
    }

    const TensorInfo& input_tensor() const
    {
        return tensors_.at(static_cast<std::size_t>(input_index_));
    }

    const TensorInfo& output_tensor() const
    {
        return tensors_.at(static_cast<std::size_t>(output_index_));
    }

    std::vector<Detection> infer(const cv::Mat& image_bgr, float confidence_threshold)
    {
        if (confidence_threshold < 0.0f || confidence_threshold > 1.0f) {
            throw std::invalid_argument("confidence threshold must be in [0, 1]");
        }

        LetterboxMeta meta;
        std::vector<float> input_float = bgr_letterbox_to_chw_rgb_float(
            image_bgr, input_width_, input_height_, &meta);
        if (input_float.size() != input_elements_) {
            throw std::runtime_error("preprocessed input size does not match engine input shape");
        }

        copy_input_to_device(input_float);

        if (!context_->enqueueV3(stream_.get())) {
            throw std::runtime_error("TensorRT enqueueV3 failed");
        }

        std::vector<float> output_float = copy_output_to_host();
        return parse_yolo26_output(
            output_float.data(),
            output_rows_,
            confidence_threshold,
            meta,
            image_bgr.cols,
            image_bgr.rows);
    }

private:
    void collect_tensors()
    {
        const int count = engine_->getNbIOTensors();
        if (count <= 0) {
            throw std::runtime_error("engine does not expose input/output tensors");
        }

        tensors_.clear();
        tensors_.reserve(static_cast<std::size_t>(count));

        for (int i = 0; i < count; ++i) {
            const char* name = engine_->getIOTensorName(i);
            if (name == nullptr) {
                throw std::runtime_error("TensorRT returned a null tensor name");
            }

            const nvinfer1::TensorIOMode mode = engine_->getTensorIOMode(name);
            const nvinfer1::DataType dtype = engine_->getTensorDataType(name);
            const std::vector<int64_t> shape = dims_to_vector(engine_->getTensorShape(name));

            tensors_.push_back(TensorInfo{name, io_mode_name(mode), data_type_name(dtype), shape});

            if (mode == nvinfer1::TensorIOMode::kINPUT) {
                if (input_index_ >= 0) {
                    throw std::runtime_error("only one input tensor is supported");
                }
                input_index_ = static_cast<int>(tensors_.size() - 1);
                input_name_ = name;
                input_dtype_ = dtype;
                input_shape_ = shape;
            } else if (mode == nvinfer1::TensorIOMode::kOUTPUT) {
                if (output_index_ >= 0) {
                    throw std::runtime_error("only one output tensor is supported");
                }
                output_index_ = static_cast<int>(tensors_.size() - 1);
                output_name_ = name;
                output_dtype_ = dtype;
                output_shape_ = shape;
            }
        }

        if (input_index_ < 0) {
            throw std::runtime_error("engine does not contain an input tensor");
        }
        if (output_index_ < 0) {
            throw std::runtime_error("engine does not contain an output tensor");
        }
    }

    void prepare_io()
    {
        if (input_shape_.size() != 4 || input_shape_[0] != 1 || input_shape_[1] != 3) {
            throw std::runtime_error(
                "expected input shape [1, 3, H, W], got " + shape_to_string(input_shape_));
        }
        if (!is_float_tensor(input_dtype_)) {
            throw std::runtime_error("input tensor must be FP32 or FP16, got " + data_type_name(input_dtype_));
        }
        if (!is_float_tensor(output_dtype_)) {
            throw std::runtime_error("output tensor must be FP32 or FP16, got " + data_type_name(output_dtype_));
        }

        input_height_ = static_cast<int>(input_shape_[2]);
        input_width_ = static_cast<int>(input_shape_[3]);
        input_elements_ = checked_volume(input_shape_, input_name_);

        if (output_shape_.size() == 3 && output_shape_[0] == 1 && output_shape_[2] == 6) {
            output_rows_ = static_cast<std::size_t>(output_shape_[1]);
        } else if (output_shape_.size() == 2 && output_shape_[1] == 6) {
            output_rows_ = static_cast<std::size_t>(output_shape_[0]);
        } else {
            if (output_shape_.size() == 3 && output_shape_[0] == 1 && output_shape_[1] == 6) {
                throw std::runtime_error(
                    "engine output shape " + shape_to_string(output_shape_) +
                    " is traditional YOLO one-to-many output, not YOLO26 end-to-end output. "
                    "This runtime only supports YOLO26 Detect exported with end2end=True and nms=False.");
            }
            throw std::runtime_error(
                "expected output shape [1, 300, 6] or [300, 6], got " + shape_to_string(output_shape_));
        }

        if (output_rows_ != 300) {
            throw std::runtime_error(
                "expected YOLO26 end-to-end output to contain 300 rows, got " + std::to_string(output_rows_));
        }

        output_elements_ = checked_volume(output_shape_, output_name_);
        if (output_elements_ != output_rows_ * 6) {
            throw std::runtime_error("output tensor element count does not match row layout");
        }

        input_buffer_.allocate(input_elements_ * data_type_size(input_dtype_));
        output_buffer_.allocate(output_elements_ * data_type_size(output_dtype_));

        if (!context_->setTensorAddress(input_name_.c_str(), input_buffer_.data())) {
            throw std::runtime_error("failed to set input tensor address");
        }
        if (!context_->setTensorAddress(output_name_.c_str(), output_buffer_.data())) {
            throw std::runtime_error("failed to set output tensor address");
        }
    }

    void copy_input_to_device(const std::vector<float>& input_float)
    {
        if (input_dtype_ == nvinfer1::DataType::kFLOAT) {
            check_cuda(
                cudaMemcpyAsync(
                    input_buffer_.data(),
                    input_float.data(),
                    input_float.size() * sizeof(float),
                    cudaMemcpyHostToDevice,
                    stream_.get()),
                "cudaMemcpyAsync input");
            return;
        }

        input_half_buffer_.resize(input_float.size());
        for (std::size_t i = 0; i < input_float.size(); ++i) {
            input_half_buffer_[i] = __float2half(input_float[i]);
        }
        check_cuda(
            cudaMemcpyAsync(
                input_buffer_.data(),
                input_half_buffer_.data(),
                input_half_buffer_.size() * sizeof(__half),
                cudaMemcpyHostToDevice,
                stream_.get()),
            "cudaMemcpyAsync input");
    }

    std::vector<float> copy_output_to_host()
    {
        if (output_dtype_ == nvinfer1::DataType::kFLOAT) {
            std::vector<float> output(output_elements_);
            check_cuda(
                cudaMemcpyAsync(
                    output.data(),
                    output_buffer_.data(),
                    output.size() * sizeof(float),
                    cudaMemcpyDeviceToHost,
                    stream_.get()),
                "cudaMemcpyAsync output");
            check_cuda(cudaStreamSynchronize(stream_.get()), "cudaStreamSynchronize");
            return output;
        }

        std::vector<__half> output_half(output_elements_);
        check_cuda(
            cudaMemcpyAsync(
                output_half.data(),
                output_buffer_.data(),
                output_half.size() * sizeof(__half),
                cudaMemcpyDeviceToHost,
                stream_.get()),
            "cudaMemcpyAsync output");
        check_cuda(cudaStreamSynchronize(stream_.get()), "cudaStreamSynchronize");

        std::vector<float> output(output_elements_);
        for (std::size_t i = 0; i < output_half.size(); ++i) {
            output[i] = __half2float(output_half[i]);
        }
        return output;
    }

    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;
    CudaStream stream_;

    std::vector<TensorInfo> tensors_;
    int input_index_ = -1;
    int output_index_ = -1;
    std::string input_name_;
    std::string output_name_;
    nvinfer1::DataType input_dtype_ = nvinfer1::DataType::kFLOAT;
    nvinfer1::DataType output_dtype_ = nvinfer1::DataType::kFLOAT;
    std::vector<int64_t> input_shape_;
    std::vector<int64_t> output_shape_;
    int input_width_ = 0;
    int input_height_ = 0;
    std::size_t input_elements_ = 0;
    std::size_t output_elements_ = 0;
    std::size_t output_rows_ = 0;
    std::vector<__half> input_half_buffer_;
    DeviceBuffer input_buffer_;
    DeviceBuffer output_buffer_;
};

Yolo26TRT::Yolo26TRT(const std::string& engine_path)
    : impl_(std::make_unique<Impl>(engine_path))
{
}

Yolo26TRT::~Yolo26TRT() = default;

Yolo26TRT::Yolo26TRT(Yolo26TRT&&) noexcept = default;

Yolo26TRT& Yolo26TRT::operator=(Yolo26TRT&&) noexcept = default;

const std::vector<TensorInfo>& Yolo26TRT::tensors() const
{
    return impl_->tensors();
}

const TensorInfo& Yolo26TRT::input_tensor() const
{
    return impl_->input_tensor();
}

const TensorInfo& Yolo26TRT::output_tensor() const
{
    return impl_->output_tensor();
}

std::vector<Detection> Yolo26TRT::infer(const cv::Mat& image_bgr, float confidence_threshold)
{
    return impl_->infer(image_bgr, confidence_threshold);
}

}  // namespace yolo26_trt
