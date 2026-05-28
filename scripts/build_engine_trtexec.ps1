param(
    [string]$Onnx = ".\models\best.onnx",
    [string]$Engine = ".\models\best.engine",
    [string]$TensorRTRoot = "D:\Program\TensorRT-10.15.1.29",
    [string]$CudaRoot = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6",
    [ValidateSet("fp16", "fp32")]
    [string]$Precision = "fp16",
    [switch]$Dynamic,
    [string]$InputName = "images",
    [int]$Batch = 1,
    [int]$ImgSize = 640
)

$ErrorActionPreference = "Stop"

function Require-Command {
    param([string]$Name)

    if (-not (Get-Command $Name -ErrorAction SilentlyContinue)) {
        throw "Command not found: $Name. Please check TensorRT bin in PATH."
    }
}

function Invoke-Native {
    param(
        [string]$FilePath,
        [string[]]$Arguments
    )

    & $FilePath @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$FilePath failed with exit code $LASTEXITCODE"
    }
}

$env:TENSORRT_ROOT = $TensorRTRoot
$env:CUDA_PATH = $CudaRoot
$env:Path = "$TensorRTRoot\bin;$CudaRoot\bin;$env:Path"

Require-Command trtexec

if (-not (Test-Path $Onnx)) {
    throw "ONNX file not found: $Onnx"
}

$EngineDir = Split-Path $Engine -Parent
if ($EngineDir) {
    New-Item -ItemType Directory -Force $EngineDir | Out-Null
}

$Arguments = @(
    "--onnx=$Onnx",
    "--saveEngine=$Engine",
    "--skipInference"
)

if ($Precision -eq "fp16") {
    $Arguments += "--fp16"
}

if ($Dynamic) {
    $Shape = "${InputName}:${Batch}x3x${ImgSize}x${ImgSize}"
    $Arguments += @(
        "--minShapes=$Shape",
        "--optShapes=$Shape",
        "--maxShapes=$Shape"
    )
}

Invoke-Native -FilePath trtexec -Arguments $Arguments

Write-Host "Engine generated: $Engine"
