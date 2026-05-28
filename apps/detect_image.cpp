#include "yolo26_trt/yolo26_trt.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace {

struct Args {
    std::string engine;
    std::string image;
    std::string labels;
    std::string output;
    float confidence = 0.25f;
    bool inspect = false;
    bool help = false;
};

void print_usage()
{
    std::cout
        << "Usage:\n"
        << "  detect_image.exe --engine <model.engine> --inspect\n"
        << "  detect_image.exe --engine <model.engine> --image <input.jpg> --output <result.jpg> [--labels <labels.txt>] [--conf 0.25]\n";
}

std::string require_value(int argc, char** argv, int* index, const std::string& option)
{
    if (*index + 1 >= argc) {
        throw std::runtime_error("missing value for " + option);
    }
    ++(*index);
    return argv[*index];
}

Args parse_args(int argc, char** argv)
{
    Args args;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            args.help = true;
        } else if (arg == "--engine") {
            args.engine = require_value(argc, argv, &i, arg);
        } else if (arg == "--image") {
            args.image = require_value(argc, argv, &i, arg);
        } else if (arg == "--labels") {
            args.labels = require_value(argc, argv, &i, arg);
        } else if (arg == "--output") {
            args.output = require_value(argc, argv, &i, arg);
        } else if (arg == "--conf") {
            args.confidence = std::stof(require_value(argc, argv, &i, arg));
        } else if (arg == "--inspect") {
            args.inspect = true;
        } else {
            throw std::runtime_error("unknown argument: " + arg);
        }
    }

    return args;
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

void print_tensor(const yolo26_trt::TensorInfo& info)
{
    std::string mode = info.mode;
    std::transform(mode.begin(), mode.end(), mode.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });

    std::cout << mode << " tensor:\n"
              << "  name: " << info.name << '\n'
              << "  shape: " << shape_to_string(info.shape) << '\n'
              << "  dtype: " << info.dtype << '\n';
}

std::vector<std::string> load_labels(const std::string& path)
{
    std::vector<std::string> labels;
    if (path.empty()) {
        return labels;
    }

    std::ifstream file(path);
    if (!file) {
        throw std::runtime_error("failed to open labels file: " + path);
    }

    std::string line;
    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        labels.push_back(line);
    }
    return labels;
}

std::string class_text(int class_id, const std::vector<std::string>& labels)
{
    if (class_id >= 0 && static_cast<std::size_t>(class_id) < labels.size() && !labels[static_cast<std::size_t>(class_id)].empty()) {
        return labels[static_cast<std::size_t>(class_id)];
    }
    return "class_" + std::to_string(class_id);
}

cv::Scalar color_for_class(int class_id)
{
    const int safe_id = std::max(0, class_id);
    return cv::Scalar(
        80 + (safe_id * 47) % 160,
        60 + (safe_id * 83) % 180,
        40 + (safe_id * 131) % 200);
}

void draw_detection(cv::Mat& image, const yolo26_trt::Detection& detection, const std::vector<std::string>& labels)
{
    const int x1 = std::clamp(static_cast<int>(std::round(detection.box.x)), 0, image.cols - 1);
    const int y1 = std::clamp(static_cast<int>(std::round(detection.box.y)), 0, image.rows - 1);
    const int x2 = std::clamp(static_cast<int>(std::round(detection.box.x + detection.box.width)), 0, image.cols - 1);
    const int y2 = std::clamp(static_cast<int>(std::round(detection.box.y + detection.box.height)), 0, image.rows - 1);
    if (x2 <= x1 || y2 <= y1) {
        return;
    }

    const cv::Scalar color = color_for_class(detection.class_id);
    cv::rectangle(image, cv::Point(x1, y1), cv::Point(x2, y2), color, 2);

    std::ostringstream oss;
    oss << class_text(detection.class_id, labels) << ' ' << std::fixed << std::setprecision(2) << detection.confidence;
    const std::string text = oss.str();

    int baseline = 0;
    const cv::Size text_size = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
    const int text_y = std::max(text_size.height + 4, y1);
    cv::rectangle(
        image,
        cv::Point(x1, text_y - text_size.height - 4),
        cv::Point(std::min(image.cols - 1, x1 + text_size.width + 4), text_y + baseline),
        color,
        cv::FILLED);
    cv::putText(
        image,
        text,
        cv::Point(x1 + 2, text_y - 2),
        cv::FONT_HERSHEY_SIMPLEX,
        0.5,
        cv::Scalar(255, 255, 255),
        1,
        cv::LINE_AA);
}

void print_detection(std::size_t index, const yolo26_trt::Detection& detection, const std::vector<std::string>& labels)
{
    std::cout << "det " << index
              << ": class_id=" << detection.class_id
              << " label=" << class_text(detection.class_id, labels)
              << " confidence=" << std::fixed << std::setprecision(4) << detection.confidence
              << " box=["
              << detection.box.x << ", "
              << detection.box.y << ", "
              << detection.box.width << ", "
              << detection.box.height << "]\n";
}

}  // namespace

int main(int argc, char** argv)
{
    try {
        const Args args = parse_args(argc, argv);
        if (args.help) {
            print_usage();
            return 0;
        }
        if (args.engine.empty()) {
            throw std::runtime_error("--engine is required");
        }
        if (args.confidence < 0.0f || args.confidence > 1.0f) {
            throw std::runtime_error("--conf must be in [0, 1]");
        }

        yolo26_trt::Yolo26TRT detector(args.engine);

        if (args.inspect) {
            print_tensor(detector.input_tensor());
            print_tensor(detector.output_tensor());
            return 0;
        }

        if (args.image.empty()) {
            throw std::runtime_error("--image is required unless --inspect is used");
        }
        if (args.output.empty()) {
            throw std::runtime_error("--output is required for image inference");
        }

        cv::Mat image = cv::imread(args.image, cv::IMREAD_COLOR);
        if (image.empty()) {
            throw std::runtime_error("failed to read image: " + args.image);
        }

        const std::vector<std::string> labels = load_labels(args.labels);
        const std::vector<yolo26_trt::Detection> detections = detector.infer(image, args.confidence);

        std::cout << "detections: " << detections.size() << '\n';
        for (std::size_t i = 0; i < detections.size(); ++i) {
            print_detection(i, detections[i], labels);
            draw_detection(image, detections[i], labels);
        }

        if (!cv::imwrite(args.output, image)) {
            throw std::runtime_error("failed to write output image: " + args.output);
        }
        std::cout << "saved: " << args.output << '\n';
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << '\n';
        print_usage();
        return 1;
    }
}
