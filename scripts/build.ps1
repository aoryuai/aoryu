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
