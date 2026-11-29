param(
  [string]$Python = "",
  [int]$Port = 8000,
  [string]$HostAddr = "127.0.0.1"
)

$ErrorActionPreference = "Stop"
if (-not $Python) {
  $candidate = "D:\anaconda\envs\study\python.exe"
  $Python = if (Test-Path $candidate) { $candidate } else { "python" }
}
# Move to 20261127 so `chat_service.app` is importable.
Set-Location (Split-Path $PSScriptRoot -Parent)

Write-Host "Starting chat service on http://${HostAddr}:${Port}" -ForegroundColor Cyan
& $Python -m uvicorn chat_service.app:app --host $HostAddr --port $Port --reload
