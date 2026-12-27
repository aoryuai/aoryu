param(
  [ValidateSet('debug','release')]
  [string]$Profile = 'debug'
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$target = Join-Path $root "target\$Profile"

# 1) Rust (aoryu.exe, daemon, etc.) -> target/<profile>
Write-Host "==> Building Aoryu (Rust) [$Profile]..."
if ($Profile -eq 'release') {
  cargo build --manifest-path (Join-Path $root 'Cargo.toml') -p aoryu-cli -p aoryu-daemon --release
} else {
  cargo build --manifest-path (Join-Path $root 'Cargo.toml') -p aoryu-cli -p aoryu-daemon
}

# 2) C++ runtime engine -> same target/<profile> (configured via CMAKE_RUNTIME_OUTPUT_DIRECTORY)
$engineSrc = Join-Path $root 'engine'
$buildDir = Join-Path $root "engine/build-$Profile"
$cmakeBuildType = if ($Profile -eq 'release') { 'Release' } else { 'Debug' }
Write-Host "==> Building Aoryu Runtime Engine (C++) [$Profile]..."
cmake -S $engineSrc -B $buildDir -DCMAKE_BUILD_TYPE=$cmakeBuildType
cmake --build $buildDir --config $cmakeBuildType

Write-Host ""
Write-Host "==> Saida unificada: $target"
Get-ChildItem $target -Filter *.exe | Select-Object Name,Length,LastWriteTime | Format-Table -AutoSize
