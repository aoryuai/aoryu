param()
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$model = 'D:\AI\Models\Qwen3.5-9B-abliterated-Q4_K_M.gguf'
$addr = '127.0.0.1:9000'
$ctx = '2048'
$device = 'cuda'
$ngl = '999'

Write-Host '=== AORYU - Iniciar Servidor ===' -ForegroundColor Cyan
Write-Host "Modelo atual: $model"
$in = Read-Host 'Modelo (Enter = Qwen3.5-9B-abliterated)'
if ($in.Trim()) { $model = $in.Trim() }
$in = Read-Host 'Porta (Enter = 9000)'
if ($in.Trim()) { $addr = "127.0.0.1:$($in.Trim())" }
$in = Read-Host 'Device cpu/cuda (Enter = cuda)'
if ($in.Trim()) { $device = $in.Trim() }
$in = Read-Host 'n_gpu_layers (Enter = 999)'
if ($in.Trim()) { $ngl = $in.Trim() }

$engine = Join-Path $root 'engine-rs\target\release\aoryu-engine-rs.exe'
if (!(Test-Path $engine)) { $engine = Join-Path $root 'target\release\aoryu-engine-rs.exe' }
if (!(Test-Path $engine)) { throw "aoryu-engine-rs.exe nao encontrado em $engine" }

Write-Host ""
Write-Host "Iniciando: $engine" -ForegroundColor Green
Write-Host "  model=$model addr=$addr ctx=$ctx device=$device n_gpu_layers=$ngl"
& $engine serve $model --addr $addr --ctx $ctx --device $device --n-gpu-layers $ngl



