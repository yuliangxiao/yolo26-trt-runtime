param(
    [string]$Config = "Release",
    [string]$TensorRTRoot = "D:\Program\TensorRT-10.15.1.29",
    [string]$CudaRoot = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6",
    [string]$OpenCVBin = "D:\Program\opencv413\opencv\build\x64\vc16\bin"
)

$TargetDir = "build\bin\$Config"

New-Item -ItemType Directory -Force $TargetDir | Out-Null

Copy-Item "$TensorRTRoot\bin\*.dll" $TargetDir -Force
Copy-Item "$CudaRoot\bin\cudart64_*.dll" $TargetDir -Force -ErrorAction SilentlyContinue
Copy-Item "$OpenCVBin\opencv_world*.dll" $TargetDir -Force -ErrorAction SilentlyContinue

Write-Host "Runtime DLLs copied to $TargetDir"
