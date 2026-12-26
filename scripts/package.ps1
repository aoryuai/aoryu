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
if (Test-Path "web\dist") { Copy-Item "web\dist" (Join-Path $outDir "web\dist") -Recurse -Force }
Copy-Item "README.md", "LICENSE" $outDir -Force
Copy-Item "configs\default.toml" $outDir -Force
if (Test-Path "docs") { Copy-Item "docs" $outDir -Recurse -Force }

$zip = "dist\aoryu-ai-$version-windows-x64.zip"
if (Test-Path $zip) { Remove-Item $zip -Force }
Compress-Archive -Path "$outDir\*" -DestinationPath $zip -Force

# Instala o exe no AppData para uso persistente na máquina
$installDir = Join-Path $env:APPDATA "aoryu"
if (-not (Test-Path $installDir)) { New-Item -ItemType Directory -Force -Path $installDir | Out-Null }
Copy-Item "target\$target\release\aoryu.exe" (Join-Path $installDir "aoryu.exe") -Force
Write-Host "Exe instalado em: $installDir\aoryu.exe"
if (Test-Path "web\dist") {
    $webTarget = Join-Path $installDir "web\dist"
    if (-not (Test-Path $webTarget)) { New-Item -ItemType Directory -Force -Path $webTarget | Out-Null }
    Copy-Item "web\dist\*" $webTarget -Recurse -Force
    Write-Host "UI web instalada em: $webTarget"
}

Write-Host ""
Write-Host "Pacote gerado:" -ForegroundColor Green
Write-Host "  $outDir"
Write-Host "  $zip"
