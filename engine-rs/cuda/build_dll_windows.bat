@echo off
rem Build aoryu_cuda.dll (kernels CUDA completos: TQ1_0/Q2_K/Q3_K + GEMM tiles + Prism + GDN)
rem Requisitos: CUDA Toolkit 12.x instalado (nvcc no PATH) e Visual Studio (cl.exe).
rem Saída: engine-rs\cuda\aoryu_cuda.dll (carregada em runtime pelo engine-rs).
setlocal
cd /d "%~dp0"

if "%CUDA_PATH%"=="" set CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9
if not exist "%CUDA_PATH%\bin\nvcc.exe" (
  echo [ERRO] nvcc nao encontrado em %CUDA_PATH%\bin
  echo Instale o CUDA Toolkit 12.x ou ajuste CUDA_PATH.
  exit /b 1
)

rem Arch da RTX 3060 = sm_86. Para outras GPUs, ajuste -gencode conforme a sua.
set ARCH=compute_86,code=sm_86

echo Compilando aoryu_cuda.cu ...
"%CUDA_PATH%\bin\nvcc.exe" -O3 -std=c++17 --shared -Xcompiler /MD ^
  -gencode arch=%ARCH% ^
  -I"%CUDA_PATH%\include" ^
  aoryu_cuda.cu -o aoryu_cuda.dll ^
  -L"%CUDA_PATH%\lib\x64" -lcudart -lcublas

if errorlevel 1 (
  echo [ERRO] compilacao falhou.
  exit /b 1
)
echo [OK] aoryu_cuda.dll gerada em %CD%\aoryu_cuda.dll
echo Agora reinicie o AORYU (o engine detecta os simbolos novos automaticamente).
pause
