param(
  [string]$Model = "D:\Aoryu\Models\LM_Studio\gemma-4-E4B-it-Q4_K_M.gguf",
  [string]$Prompt = "Hello",
  [int]$NPredict = 64,
  [int[]]$NGpuLayers = @(0, 8, 16, 999),
  [string]$OutDir = "engine-rs\bench\results"
)

$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
foreach ($n in $NGpuLayers) {
  $out = Join-Path $OutDir "gemma4-cuda-ngl$n-$stamp.json"
  cargo run -p aoryu-cli --release -- `
    bench -m $Model --backend cuda --n-gpu-layers $n -p $Prompt -n $NPredict --warmup 1 --json `
    | Set-Content -Path $out -Encoding UTF8
  Write-Output $out
}
