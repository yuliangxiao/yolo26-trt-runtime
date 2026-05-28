# YOLO26 Win11 C++ TensorRT Runtime

本项目是在 Windows 11 原生环境下运行 YOLO26 Detect TensorRT `.engine` 模型的 C++ Runtime 示例。

流程：

```text
YOLO26 .pt
  -> 开发机 Python + Ultralytics 导出 .onnx
  -> 客户机 TensorRT trtexec 生成 .engine
  -> C++ 加载 .engine
  -> OpenCV 读取图片并 letterbox 预处理
  -> TensorRT enqueueV3 推理
  -> 解析 end-to-end 输出
  -> 保存带检测框的结果图
```

当前版本面向 YOLO26 Detect end-to-end 输出，默认解析 `(1, 300, 6)`，不做 NMS（Non-Maximum Suppression，非极大值抑制）。

## 环境要求

- Windows 11 x64
- Visual Studio 2022，安装 MSVC x64 C++ 工具链
- CMake 3.23 或更高版本
- CUDA Toolkit for Windows
- TensorRT 10.x Windows zip 包
- OpenCV 4.x Windows C++ 库
- 客户机不需要 Python / Ultralytics；只有从 `.pt` 导出 `.onnx` 的开发机需要 Python 3.10 或 3.11 + Ultralytics

注意：

- 不要使用 Linux / Ubuntu / WSL2 命令编译本项目。
- TensorRT `.engine` 通常不跨平台，建议在最终运行的 Win11 机器上由 `.onnx` 生成。
- C++ 程序运行前需要能在 `Path` 中找到 TensorRT、CUDA、OpenCV 的 DLL（Dynamic Link Library，动态链接库）。

## 目录建议

示例目录：

```text
D:\WSL\code\yolo26-trt-runtime
D:\Program\TensorRT-10.15.1.29
D:\Program\opencv413\opencv
.\models
.\datasets
```

CMake 参数中的 Windows 路径建议使用 `/`：

```text
D:/Program/TensorRT-10.15.1.29
D:/Program/opencv413/opencv/build
```

## 准备环境变量

在 PowerShell 当前会话中设置：

```powershell
$env:TENSORRT_ROOT = "D:\Program\TensorRT-10.15.1.29"
$env:CUDA_PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
$env:OpenCV_DIR = "D:\Program\opencv413\opencv\build"

$env:Path = "$env:TENSORRT_ROOT\bin;$env:CUDA_PATH\bin;D:\Program\opencv413\opencv\build\x64\vc16\bin;$env:Path"
```

按你的实际安装目录替换上面的路径。

验证环境：

```powershell
where cl
where cmake
where nvcc
where trtexec
nvidia-smi
```

## 生成 TensorRT 模型文件

推荐分两步生成模型文件：

```text
开发机：models\best.pt -> models\best.onnx
客户机：models\best.onnx -> models\best.engine
```

这样客户机不需要安装 Python、Ultralytics 或 PyTorch（深度学习框架）。

### 开发机导出 ONNX

将训练得到的 YOLO26 `.pt` 文件放到开发机的 `models` 目录，例如：

```text
models\best.pt
```

创建并激活 Python 虚拟环境：

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

安装 Python 依赖：

```powershell
python -m pip install --upgrade pip
python -m pip install -U ultralytics onnx
```

导出静态输入 ONNX（Open Neural Network Exchange，开放神经网络交换格式）：

```powershell
python tools\export_onnx.py `
  --weights .\models\best.pt `
  --imgsz 640 `
  --batch 1
```

脚本显式使用 `end2end=True, nms=False`，对应 YOLO26 默认的端到端、无 NMS 检测输出 `(1, 300, 6)`。

导出完成后，通常会在 `.pt` 同目录生成：

```text
models\best.onnx
```

导出脚本会自动检查 ONNX metadata（元数据）和 output shape。如果需要单独检查：

```powershell
python tools\inspect_onnx.py `
  --onnx .\models\best.onnx `
  --require-yolo26-end2end
```

只有该检查通过后，才继续用 `trtexec` 生成 `.engine`。如果检查显示 `YOLO11`、`end2end=False` 或 `[1, 6, 8400]`，说明当前权重不是 YOLO26 end-to-end Detect 模型。

如果需要动态输入 ONNX，显式增加 `--dynamic`：

```powershell
python tools\export_onnx.py `
  --weights .\models\best.pt `
  --imgsz 640 `
  --batch 1 `
  --dynamic
```

第一版建议先使用静态输入 `1x3x640x640` 跑通 C++ 推理，再处理动态 shape（形状）或 INT8（8-bit integer，8 位整数量化）。

### 客户机生成 engine

将 `models\best.onnx` 放到客户机项目目录。确认当前 PowerShell 会话能找到 TensorRT 和 CUDA：

```powershell
$env:TENSORRT_ROOT = "D:\Program\TensorRT-10.15.1.29"
$env:CUDA_PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
$env:Path = "$env:TENSORRT_ROOT\bin;$env:CUDA_PATH\bin;$env:Path"

where trtexec
```

推荐用脚本生成 FP16（half precision，半精度）静态输入 `.engine`：

```powershell
.\scripts\build_engine_trtexec.ps1 `
  -Onnx .\models\best.onnx `
  -Engine .\models\best.engine `
  -TensorRTRoot "D:\Program\TensorRT-10.15.1.29" `
  -CudaRoot "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6" `
  -Precision fp16
```

如果 ONNX 是动态输入，增加 `-Dynamic` 并保持输入名、batch 和尺寸与导出设置一致：

```powershell
.\scripts\build_engine_trtexec.ps1 `
  -Onnx .\models\best.onnx `
  -Engine .\models\best.engine `
  -TensorRTRoot "D:\Program\TensorRT-10.15.1.29" `
  -CudaRoot "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6" `
  -Precision fp16 `
  -Dynamic `
  -InputName images `
  -Batch 1 `
  -ImgSize 640
```

也可以直接调用 `trtexec`：

```powershell
trtexec `
  --onnx=.\models\best.onnx `
  --saveEngine=.\models\best.engine `
  --fp16 `
  --skipInference
```

生成完成后，继续用 `detect_image.exe --inspect` 检查输入输出 tensor（张量）。

### 可选：直接从 pt 导出 engine

如果某台机器已经具备完整 Python + Ultralytics + TensorRT Python wheel 环境，也可以继续使用旧脚本直接导出 `.engine`：

```powershell
python tools\export_engine.py `
  --weights .\models\best.pt `
  --imgsz 640 `
  --batch 1 `
  --device 0 `
  --half
```

这个方式不作为客户机推荐流程。

## 编译 C++ 程序

推荐使用脚本编译。脚本会设置当前 PowerShell 会话中的依赖路径，并尝试加载 Visual Studio 2022 x64 编译环境：

```powershell
.\scripts\build_windows.ps1
```

如果本机依赖目录不同，通过参数覆盖：

```powershell
.\scripts\build_windows.ps1 `
  -TensorRTRoot "D:\Program\TensorRT-10.15.1.29" `
  -CudaRoot "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6" `
  -OpenCVDir "D:\Program\opencv413\opencv\build"
```

也可以手动执行 CMake：

```powershell
cmake -S . -B build `
  -G "Visual Studio 17 2022" `
  -A x64 `
  -DTENSORRT_ROOT="D:/Program/TensorRT-10.15.1.29" `
  -DOpenCV_DIR="D:/Program/opencv413/opencv/build"

cmake --build build --config Release --parallel
```

编译成功后生成：

```text
build\bin\Release\detect_image.exe
```

## 运行检测

运行前确认当前 PowerShell 会话的 `Path` 包含 TensorRT、CUDA、OpenCV 的 DLL 目录：

```powershell
$env:Path = "D:\Program\TensorRT-10.15.1.29\bin;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin;D:\Program\opencv413\opencv\build\x64\vc16\bin;$env:Path"
```

先检查 engine 的输入输出 tensor（张量）信息：

```powershell
.\build\bin\Release\detect_image.exe `
  --engine .\models\best.engine `
  --inspect
```

期望输出类似：

```text
input tensor:
  name: images
  shape: [1, 3, 640, 640]
  dtype: FP16 or FP32

output tensor:
  name: output0
  shape: [1, 300, 6]
  dtype: FP32 or FP16
```

执行图片推理：

```powershell
.\build\bin\Release\detect_image.exe `
  --engine .\models\best.engine `
  --image .\models\test.jpg `
  --labels .\assets\labels.txt `
  --conf 0.25 `
  --output .\models\result.jpg
```

参数说明：

- `--engine`：TensorRT `.engine` 模型路径。
- `--image`：输入图片路径。
- `--labels`：类别名称文件，可选；每行一个类别名。
- `--conf`：置信度阈值，范围 `[0, 1]`，默认建议 `0.25`。
- `--output`：保存结果图路径。
- `--inspect`：只打印 engine 输入输出信息，不执行图片推理。

运行成功后，程序会打印检测框信息，并保存带检测框的结果图。

## 复制运行时 DLL

如果不想每次都手动设置 `Path`，可以把运行所需 DLL 复制到 `detect_image.exe` 所在目录：

```powershell
.\scripts\copy_runtime_dlls.ps1 `
  -TensorRTRoot "D:\Program\TensorRT-10.15.1.29" `
  -CudaRoot "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6" `
  -OpenCVBin "D:\Program\opencv413\opencv\build\x64\vc16\bin"
```

复制目标目录：

```text
build\bin\Release
```

## 常见问题

### 找不到 `nvinfer_10.dll`

TensorRT `bin` 目录没有加入 `Path`。把下面路径按实际安装目录加入当前 PowerShell 会话：

```powershell
$env:Path = "D:\Program\TensorRT-10.15.1.29\bin;$env:Path"
```

### 找不到 `opencv_world*.dll`

OpenCV `bin` 目录没有加入 `Path`：

```powershell
$env:Path = "D:\Program\opencv413\opencv\build\x64\vc16\bin;$env:Path"
```

### 找不到 `cudart64_*.dll`

CUDA `bin` 目录没有加入 `Path`：

```powershell
$env:Path = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin;$env:Path"
```

### Linux 或 WSL 导出的 engine 在 Win11 加载失败

TensorRT `.engine` 通常不跨平台。请在目标 Win11 客户机上用 `models\best.onnx` 重新生成 `.engine`：

```powershell
.\scripts\build_engine_trtexec.ps1 `
  -Onnx .\models\best.onnx `
  -Engine .\models\best.engine `
  -Precision fp16
```

### output shape 不是 `[1, 300, 6]`

可能原因：

- 导出时不是 end-to-end Detect 输出，常见原始输出是 `[1, 6, 8400]`。
- 当前 `.pt` 实际是 YOLO11 / YOLOv8 等传统模型，不能通过 `end2end=True` 转成 YOLO26。
- 开发机 Ultralytics 版本过旧或导出行为异常，建议升级到当前稳定版本后重新导出。
- 导出的不是 YOLO26 Detect 模型。
- 使用了其他 YOLO 版本或传统输出头。

请先确认开发机导出 ONNX 时使用 `end2end=True, nms=False`，并运行：

```powershell
python tools\inspect_onnx.py `
  --onnx .\models\best.onnx `
  --require-yolo26-end2end
```

如果 ONNX 仍是 `[1, 6, 8400]` 或 metadata 显示 `end2end=False` / `YOLO11`，`trtexec` 生成的 engine 也会保持这个原始输出；需要换用 YOLO26 Detect 权重重新训练或重新导出。

## 相关文档

- `docs/BUILD_WINDOWS.md`：Windows 11 环境和构建说明。
- `docs/VALIDATION_WINDOWS.md`：编译、inspect、推理验收标准。
- `docs/TROUBLESHOOTING_WINDOWS.md`：常见问题排查。
- `docs/IMPLEMENTATION_NOTES.md`：TensorRT Runtime API 和实现要点。
