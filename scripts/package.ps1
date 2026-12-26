# Empacota o AORYU para distribuição Windows (pasta + ZIP)
# Uso: .\scripts\package.ps1
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

$target = "x86_64-pc-windows-msvc"
Write-Host "Build release ($target)..."
cargo build --release --workspace --target $target
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$version = (cargo metadata --no-deps --format-version 1 | ConvertFrom-Json).packages[0].version
$outDir = "dist\aoryu-ai-$version-windows-x64"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

Copy-Item "target\$target\release\aoryu.exe" $outDir -Force
Copy-Item "README.md", "LICENSE" $outDir -Force
Copy-Item "configs\default.toml" $outDir -Force
if (Test-Path "docs") { Copy-Item "docs" $outDir -Recurse -Force }

$zip = "dist\aoryu-ai-$version-windows-x64.zip"
if (Test-Path $zip) { Remove-Item $zip -Force }
Compress-Archive -Path "$outDir\*" -DestinationPath $zip -Force

Write-Host ""
Write-Host "Pacote gerado:" -ForegroundColor Green
Write-Host "  $outDir"
Write-Host "  $zip"
