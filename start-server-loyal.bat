@echo off
setlocal
set MODEL=D:\AI\Models\Qwen3.5-9B-abliterated-Q4_K_M.gguf
set ADDR=127.0.0.1:9000
set CTX=2048
set DEVICE=cuda
set NGL=999

set ROOT=%~dp0
set ENGINE=%ROOT%engine-rs\target\release\aoryu-engine-rs.exe
if not exist "%ENGINE%" set ENGINE=%ROOT%target\release\aoryu-engine-rs.exe
if not exist "%ENGINE%" (
  echo aoryu-engine-rs.exe nao encontrado. Compile com: cd engine-rs ^&^& cargo build --release -p aoryu-engine-rs
  pause
  exit /b 1
)

echo Iniciando AORYU server...
echo Modelo: %MODEL%
echo Addr:   %ADDR%
echo Device: %DEVICE%  n_gpu_layers=%NGL%  ctx=%CTX%
echo.
"%ENGINE%" serve "%MODEL%" --addr %ADDR% --ctx %CTX% --device %DEVICE% --n-gpu-layers %NGL%
pause



