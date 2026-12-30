# AORYU - instalacao limpa do motor + CLI (estilo Claude/OpenCode)
# Uso (PowerShell):  .\install\install.ps1 [-Prefix DIR] [-FromBin DIR]
param(
  [string]$Prefix = $(if ($env:AORYU_PREFIX) { $env:AORYU_PREFIX } else { "$env:LOCALAPPDATA\Programs\AORYU" }),
  [string]$FromBin = ""
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
if (-not $FromBin) { $FromBin = Join-Path $Root "dist-bin" }
$Bin = Join-Path $Prefix "bin"
New-Item -ItemType Directory -Force -Path $Bin | Out-Null
Write-Host "Instalando em: $Prefix"
foreach ($b in @("aoryu", "aoryu-engine-rs", "aoryu-gui", "aoryu-desktop")) {
  $src = Join-Path $FromBin "$b.exe"
  if (-not (Test-Path $src)) { $src = Join-Path $FromBin $b }
  if (-not (Test-Path $src)) { $src = Join-Path $Root "target\release\$b.exe" }
  if (-not (Test-Path $src)) { $src = Join-Path $Root "target\release\$b" }
  if (Test-Path $src) {
    Copy-Item -Force $src (Join-Path $Bin "$b.exe")
    Write-Host "  [ok] $b.exe"
  } else {
    Write-Host "  [--] $b (nao encontrado; compile com cargo build --release)"
  }
}
# PATH do usuario (sem admin)
$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
if ($userPath -notlike "*$Bin*") {
  [Environment]::SetEnvironmentVariable("Path", "$userPath;$Bin", "User")
  Write-Host "PATH atualizado (reabra o terminal)"
}
$env:Path = "$Bin;$env:Path"
# Primeira execucao: cria %APPDATA%\aoryu completo
& (Join-Path $Bin "aoryu.exe") install
Write-Host ""
Write-Host "Pronto. Rode:  aoryu --version   |   aoryu install --check   |   aoryu"
Write-Host "Modelos: $env:APPDATA\aoryu\models"
