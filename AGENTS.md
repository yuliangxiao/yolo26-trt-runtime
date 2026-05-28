# AGENTS.md

## 项目目标

实现一个 Windows 11 原生 C++ TensorRT Runtime 推理封装，用于 YOLO26 Detect 模型的 `.engine` 推理。

核心路线：

- 在 Win11 上编译和运行。
- 使用 Visual Studio 2022 MSVC x64。
- 使用 CMake Visual Studio generator。
- 使用 CUDA Toolkit for Windows。
- 使用 TensorRT Windows zip 包。
- 使用 OpenCV Windows C++ 库。
- 使用 Ultralytics 在开发机 Python 环境导出 `.onnx`。
- 客户机使用 TensorRT `trtexec` 从 `.onnx` 生成 `.engine`。
- C++ 端只负责 Runtime 加载、预处理、推理、输出解析。
- 使用 TensorRT 10.x name-based tensor API。
- 使用 `getNbIOTensors()` / `getIOTensorName()` / `setTensorAddress()` / `enqueueV3()`。
- YOLO26 Detect 默认使用 end-to-end one-to-one 输出，解析 `(N, 300, 6)`。
- 不做 NMS。

## Windows 硬性要求

- 不使用 Linux/Ubuntu 构建命令。
- 不使用 `make -j`。
- 不使用 `apt`、`ldconfig`、`.so`、`/usr/local` 路径。
- 不默认使用 WSL2 编译。
- 不假设 Linux 导出的 `.engine` 可以在 Win11 原生程序中运行。
- CMake 构建命令必须使用 Visual Studio 2022 x64：
  `cmake -S . -B build -G "Visual Studio 17 2022" -A x64`
- 构建命令必须带：
  `cmake --build build --config Release --parallel`
- 运行前必须考虑 Windows DLL PATH：
  TensorRT `bin`
  CUDA `bin`
  OpenCV `bin`

## 非目标

不要实现以下内容，除非用户明确要求：

- 不手写 YOLO26 网络结构。
- 不基于 `.wts` 构建 engine。
- 不复刻 tensorrtx 的网络构建方式。
- 不在 C++ 中实现 ONNX parser 到 TensorRT engine 的构建流程。
- 不默认新增服务化、HTTP API、队列、多线程、多进程、日志系统、配置系统、监控、重试、缓存。
- 不默认实现 CUDA 预处理。
- 不默认支持 segmentation、pose、OBB、classification。
- 不默认新增复杂单元测试框架；可以提供最小 demo 验证命令。

## 技术边界

- C++17。
- CMake。
- MSVC x64。
- CUDA Runtime API。
- TensorRT 10.x Runtime API。
- OpenCV 4.x 用于图片读取、resize、letterbox、画框。
- 第一版只支持 batch=1。
- 第一版优先支持 static input shape，例如 640x640。
- 需要根据 engine 的实际 input/output tensor name、shape、dtype 自动识别。
- output dtype 不要硬编码为 FP16；YOLO26 end-to-end + half 导出时 output 可能仍是 FP32。

## 代码风格

- 代码保持简单，避免过度抽象。
- 只新增完成当前任务必要的文件。
- 不要引入不必要的第三方依赖。
- 所有 CUDA / TensorRT 调用必须检查返回值或错误。
- TensorRT 对象用 RAII 管理，避免裸指针生命周期混乱。
- 关键路径失败时返回清晰错误信息。
- Windows 路径在 CMake 中优先使用 `/`，例如 `D:/Program/TensorRT-10.15.1.29`。

## Done when

- 能在开发机 Python 环境通过 `tools/export_onnx.py` 导出 YOLO26 ONNX。
- 能在客户机通过 `scripts/build_engine_trtexec.ps1` 或 `trtexec` 从 ONNX 生成 TensorRT engine。
- 能在 Win11 上通过 CMake + Visual Studio 2022 编译 C++ demo。
- `detect_image.exe` 可以加载 `.engine` 和图片。
- 能完成 letterbox 预处理。
- 能调用 `enqueueV3` 完成推理。
- 能解析 `(1, 300, 6)` 输出。
- 能按置信度过滤检测框。
- 能将检测框还原到原图坐标。
- 能保存带检测框的结果图。
- README 包含 Win11 环境变量、构建、导出、运行命令。
