# Testes do AORYU AI (unitários + integração local, sem chaves reais)
# Uso: .\scripts\test.ps1
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

Write-Host "cargo test --workspace"
cargo test --workspace
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host ""
Write-Host "Smoke test da CLI (binário debug)..."
cargo build --workspace 2>$null
$exe = "target\debug\aoryu.exe"
if (-not (Test-Path $exe)) { $exe = "target\debug\aoryu" }
& $exe init
& $exe status
& $exe providers list | Select-Object -First 10
& $exe agent list
Write-Host ""
Write-Host "Testes concluídos com sucesso." -ForegroundColor Green
