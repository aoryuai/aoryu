# Build do AORYU AI para Windows 11 x64
# Uso: .\scripts\build.ps1 [-Release] [-Target x86_64-pc-windows-msvc]
param(
    [switch]$Release,
    [string]$Target = "x86_64-pc-windows-msvc"
)

$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    Write-Host "Cargo não encontrado. Instale o Rust: https://rustup.rs" -ForegroundColor Red
    exit 1
}

$args = @("build", "--workspace", "--target", $Target)
if ($Release) { $args += "--release" }

Write-Host "Compilando AORYU ($Target)..."
cargo @args
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$profile = if ($Release) { "release" } else { "debug" }
$exe = "target\$Target\$profile\aoryu.exe"
Write-Host ""
Write-Host "Build concluído: $exe" -ForegroundColor Green
Write-Host "Próximos passos:"
Write-Host "  $exe init"
Write-Host "  $exe doctor"
Write-Host "  $exe catalog refresh --all"
Write-Host "  $exe accounts add openrouter"
Write-Host "  $exe            # abre a TUI"

# Copy exe to AppData for persistent installation
$appdata = $env:APPDATA
$targetDir = Join-Path $appdata "aoryu"
if (-not (Test-Path $targetDir)) {
    New-Item -ItemType Directory -Force -Path $targetDir | Out-Null
}
Copy-Item $exe (Join-Path $targetDir "aoryu.exe") -Force
Write-Host "Exe instalado em: $targetDir\aoryu.exe"
# UI web propria (React) usada pelo daemon em / — precisa existir ao lado do exe
if (Test-Path "web\dist") {
    $webTarget = Join-Path $targetDir "web\dist"
    if (-not (Test-Path $webTarget)) { New-Item -ItemType Directory -Force -Path $webTarget | Out-Null }
    Copy-Item "web\dist\*" $webTarget -Recurse -Force
    Write-Host "UI web instalada em: $webTarget"
}