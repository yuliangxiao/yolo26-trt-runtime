cmake_minimum_required(VERSION 3.23)

project(yolo26_trt_runtime LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

option(YOLO26_TRT_ENABLE_PLUGIN "Link TensorRT plugin library if available" OFF)

find_package(CUDAToolkit REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)

set(TENSORRT_ROOT "" CACHE PATH "TensorRT root directory, e.g. D:/Program/TensorRT-10.15.1.29")

if (NOT TENSORRT_ROOT)
    message(FATAL_ERROR "Please set -DTENSORRT_ROOT=D:/Program/TensorRT-10.15.1.29")
endif()

find_path(TENSORRT_INCLUDE_DIR
    NAMES NvInfer.h
    HINTS "${TENSORRT_ROOT}/include"
    REQUIRED
)

find_library(TENSORRT_NVINFER_LIBRARY
    NAMES nvinfer_10 nvinfer
    HINTS "${TENSORRT_ROOT}/lib" "${TENSORRT_ROOT}/lib/x64"
    REQUIRED
)

if (YOLO26_TRT_ENABLE_PLUGIN)
    find_library(TENSORRT_PLUGIN_LIBRARY
        NAMES nvinfer_plugin_10 nvinfer_plugin
        HINTS "${TENSORRT_ROOT}/lib" "${TENSORRT_ROOT}/lib/x64"
    )
endif()

add_library(yolo26_trt STATIC
    src/yolo26_trt.cpp
    src/logger.cpp
    src/image_utils.cpp
)

target_include_directories(yolo26_trt
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${OpenCV_INCLUDE_DIRS}
    PRIVATE
        ${TENSORRT_INCLUDE_DIR}
)

target_link_libraries(yolo26_trt
    PUBLIC
        ${OpenCV_LIBS}
    PRIVATE
        CUDA::cudart
        ${TENSORRT_NVINFER_LIBRARY}
)

if (YOLO26_TRT_ENABLE_PLUGIN AND TENSORRT_PLUGIN_LIBRARY)
    target_link_libraries(yolo26_trt PRIVATE ${TENSORRT_PLUGIN_LIBRARY})
    target_compile_definitions(yolo26_trt PRIVATE YOLO26_TRT_ENABLE_PLUGIN=1)
endif()

add_executable(detect_image
    apps/detect_image.cpp
)

target_link_libraries(detect_image
    PRIVATE
        yolo26_trt
)

if (MSVC)
    target_compile_options(yolo26_trt PRIVATE /W4 /permissive-)
    target_compile_options(detect_image PRIVATE /W4 /permissive-)
endif()
