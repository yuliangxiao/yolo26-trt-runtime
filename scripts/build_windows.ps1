param(
    [string]$TensorRTRoot = "D:\Program\TensorRT-10.15.1.29",
    [string]$CudaRoot = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6",
    [string]$OpenCVDir = "D:\Program\opencv413\opencv\build",
    [string]$Config = "Release"
)

$ErrorActionPreference = "Stop"

function Convert-ToCMakePath {
    param([string]$Path)
    return $Path.Replace("\", "/")
}

function Require-Command {
    param([string]$Name)

    if (-not (Get-Command $Name -ErrorAction SilentlyContinue)) {
        throw "Command not found: $Name. Please check your environment."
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

function Get-CMakeVersion {
    $VersionOutput = & cmake --version
    if ($LASTEXITCODE -ne 0) {
        throw "cmake --version failed with exit code $LASTEXITCODE"
    }

    $FirstLine = $VersionOutput | Select-Object -First 1
    if ($FirstLine -match "cmake version\s+([0-9]+)\.([0-9]+)\.([0-9]+)") {
        return [version]"$($Matches[1]).$($Matches[2]).$($Matches[3])"
    }

    throw "Unable to parse CMake version from: $FirstLine"
}

function Enable-VSDevShell {
    if (Get-Command cl -ErrorAction SilentlyContinue) {
        return
    }

    $VsWhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $VsWhere)) {
        throw "Command not found: cl. Visual Studio Installer vswhere.exe was not found. Please install Visual Studio 2022 with Desktop development with C++."
    }

    $VsInstallPath = & $VsWhere `
        -latest `
        -products * `
        -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
        -property installationPath

    if (-not $VsInstallPath) {
        throw "Command not found: cl. Visual Studio 2022 C++ build tools were not found. Please install Desktop development with C++."
    }

    $DevShellModule = Join-Path $VsInstallPath "Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
    if (-not (Test-Path $DevShellModule)) {
        throw "Visual Studio DevShell module was not found: $DevShellModule"
    }

    Import-Module $DevShellModule
    Enter-VsDevShell `
        -VsInstallPath $VsInstallPath `
        -SkipAutomaticLocation `
        -DevCmdArguments "-arch=x64 -host_arch=x64"
}

$OpenCVBin = Join-Path $OpenCVDir "x64\vc16\bin"

$env:TENSORRT_ROOT = $TensorRTRoot
$env:CUDA_PATH = $CudaRoot
$env:OpenCV_DIR = $OpenCVDir
$env:Path = "$TensorRTRoot\bin;$CudaRoot\bin;$OpenCVBin;$env:Path"

Enable-VSDevShell

Require-Command cmake
Require-Command cl
Require-Command nvcc

$RequiredCMakeVersion = [version]"3.23.0"
$CMakeVersion = Get-CMakeVersion
if ($CMakeVersion -lt $RequiredCMakeVersion) {
    throw "CMake $RequiredCMakeVersion or higher is required. You are running $CMakeVersion."
}

$TensorRTCMakePath = Convert-ToCMakePath $TensorRTRoot
$OpenCVCMakePath = Convert-ToCMakePath $OpenCVDir

Invoke-Native -FilePath cmake -Arguments @(
    "-S", ".",
    "-B", "build",
    "-G", "Visual Studio 17 2022",
    "-A", "x64",
    "-DTENSORRT_ROOT=$TensorRTCMakePath",
    "-DOpenCV_DIR=$OpenCVCMakePath"
)

Invoke-Native -FilePath cmake -Arguments @(
    "--build", "build",
    "--config", $Config,
    "--parallel"
)

Write-Host "Build completed: build\bin\$Config\detect_image.exe"
